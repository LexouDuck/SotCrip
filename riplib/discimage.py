"""
Disc images: the files of a CD/DVD image read through its ISO9660 file system, from
  - a .cue sheet (its BINARY file; a .bin.ecm next to it is used if the .bin is missing)
  - a raw .bin/.img (2352-byte sectors, Mode 1 or Mode 2 Form 1, as PS1 discs are ripped)
  - a 2048-byte .iso (PS1 or PS2)
  - a .bin.ecm / .iso.ecm (decoded first, by ecm.py, to a temporary file)
No external tools needed. Shared by every *rip script (riplib), the same file in each repo.

    disc = discimage.open_image("Game (Disc 1).cue", tmpdir)    # or a .bin / .iso / .ecm
    disc.files()            # {"DIR/NAME.EXT": (lba, size)} of every file, upper case
    disc.find("FILE.BIN")   # (path, lba, size) by path or bare name, or None
    disc.read_file("DIR/FILE.BIN"), disc.extract("FILE.BIN", dest), disc.open_file(...)
    disc.boot_exe()         # (name, bytes) of the executable SYSTEM.CNF boots, or None
    disc.close()            # also deletes the decoded copy of a .ecm
"""
import os
import re
import shutil
import struct
import tempfile

import numpy as np

from . import ecm

SECTOR = 2048
SYNC = b"\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x00"
IMAGE_EXTS = (".cue", ".bin", ".iso", ".img", ".ecm")
EXE_NAME = re.compile(r"S[A-Z]{3}[_-]\d{3}\.\d{2}$", re.I)


class DiscError(ValueError):
    pass


# --------------------------------------------------------------------------- paths

def bin_from_cue(cue):
    """The data file a .cue sheet names (its first BINARY FILE), next to the .cue."""
    with open(cue, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r'\s*FILE\s+"?(.+?)"?\s+BINARY', line, re.I)
            if m:
                return os.path.join(os.path.dirname(cue), m.group(1))
    raise DiscError(f"{cue}: no BINARY FILE entry")


def resolve_image(path):
    """The file to read for a disc image path: a .cue's .bin (or that .bin's .bin.ecm when
    only that is there), else the path itself."""
    if not path.lower().endswith(".cue"):
        return path
    src = bin_from_cue(path)
    if os.path.exists(src):
        return src
    if os.path.exists(src + ".ecm"):
        return src + ".ecm"
    raise DiscError(f"{path} refers to {os.path.basename(src)}, which doesn't exist next to it")


def image_key(path):
    """A key that is the same for every way of naming one disc (its .cue, its .bin...), to
    notice a disc given twice."""
    try:
        path = resolve_image(path)
    except (OSError, DiscError):
        pass
    return os.path.normcase(os.path.realpath(path))


def is_disc_image(path):
    """True if path looks like a disc image (.cue, raw .bin, .iso, .ecm) rather than a file
    taken out of one."""
    if not os.path.isfile(path):
        return False
    low = path.lower()
    if low.endswith((".cue", ".ecm")):
        return True
    with open(path, "rb") as f:
        head = f.read(16)
        if head[:12] == SYNC:
            return True
        if head[:4] == ecm.MAGIC:
            return True
        f.seek(16 * SECTOR)
        return f.read(6)[1:6] == b"CD001"


def decode_ecm(src, tmpdir, log=print):
    """Decode a .ecm file into tmpdir; returns the path of the .bin."""
    dest = os.path.join(tmpdir, re.sub(r"[^\w.-]+", "_", os.path.basename(src)) + ".bin")
    name = os.path.basename(src)

    def progress(done, total):
        print(f"\r  decoding {name}: {100 * done // max(total, 1)}%", end="", flush=True)

    try:
        ecm.decode(src, dest, progress=progress)
    except ecm.ECMError as e:
        if os.path.exists(dest):
            os.remove(dest)
        raise DiscError(str(e))
    print("\r", end="", flush=True)
    log(f"  decoding {name}: done, checksum OK")
    return dest


# --------------------------------------------------------------------------- reading

class DiscFile:
    """A read-only, seekable file object for one file of a disc image."""

    def __init__(self, disc, lba, size, name=""):
        self.disc, self.lba, self.size, self.name = disc, lba, size, name
        self.pos = 0

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = self.disc.read_at(self.lba, self.pos, n)
        self.pos += len(out)
        return out

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class DiscImage:
    """A raw (2352-byte sector) or cooked (2048-byte sector) disc image."""

    def __init__(self, path, label=None):
        self.path = path
        self.label = label or os.path.basename(path)
        self.temp = None                    # decoded copy of a .ecm, deleted by close()
        self.f = open(path, "rb")
        head = self.f.read(16)
        size = os.path.getsize(path)
        if head[:12] == SYNC:
            # Mode 2 Form 1 (PS1) user data starts after the 8-byte subheader, Mode 1's
            # right after the header; some rips are truncated or padded by a few bytes
            self.sector_size, self.data_offset = 2352, 16 if head[15] == 1 else 24
        elif size % SECTOR == 0:
            self.sector_size, self.data_offset = SECTOR, 0
        else:
            self.f.close()
            raise DiscError(f"{path}: unrecognised disc image (supported: .cue, .bin, .iso, .bin.ecm; "
                            f"convert .chd/.pbp to .bin/.cue first)")
        self.sector_count = size // self.sector_size
        self._root = None
        self._files = None

    # -- sectors
    def read_sectors(self, lba, count):
        """count 2048-byte user-data sectors from lba (fewer at the end of the disc)."""
        if count <= 0:
            return b""
        if self.sector_size == SECTOR:
            self.f.seek(lba * SECTOR)
            return self.f.read(count * SECTOR)
        self.f.seek(lba * self.sector_size)
        raw = self.f.read(count * self.sector_size)
        n = len(raw) // self.sector_size
        if n == 0:
            return b""
        arr = np.frombuffer(raw, np.uint8, n * self.sector_size).reshape(n, self.sector_size)
        return arr[:, self.data_offset:self.data_offset + SECTOR].tobytes()

    def read(self, lba, size):
        """size bytes from the start of sector lba."""
        return self.read_sectors(lba, (size + SECTOR - 1) // SECTOR)[:size]

    def read_at(self, lba, offset, size):
        """size bytes at byte offset from the start of sector lba."""
        first = lba + offset // SECTOR
        skip = offset % SECTOR
        return self.read_sectors(first, (skip + size + SECTOR - 1) // SECTOR)[skip:skip + size]

    # -- ISO9660
    def _dir_records(self, lba, size):
        data = self.read(lba, size)
        p = 0
        while p < len(data):
            n = data[p]
            if n == 0:
                p = (p // SECTOR + 1) * SECTOR
                continue
            rec = data[p:p + n]
            p += n
            if len(rec) < 34:
                break
            name = rec[33:33 + rec[32]].decode("ascii", "replace").split(";")[0]
            if name in ("\x00", "\x01", ""):
                continue
            yield name, struct.unpack_from("<I", rec, 2)[0], struct.unpack_from("<I", rec, 10)[0], bool(rec[25] & 2)

    def root(self):
        """(lba, size) of the root directory."""
        if self._root is None:
            pvd = self.read_sectors(16, 1)
            if pvd[1:6] != b"CD001":
                raise DiscError(f"{self.path}: no ISO9660 file system")
            self._root = struct.unpack_from("<I", pvd, 158)[0], struct.unpack_from("<I", pvd, 166)[0]
        return self._root

    def listdir(self, path=""):
        """[(name, lba, size, is_dir)] of the directory 'A/B' ('' = the root)."""
        lba, size = self.root()
        for part in [p for p in re.split(r"[/\\]", path) if p]:
            for name, l, s, d in self._dir_records(lba, size):
                if d and name.upper() == part.upper():
                    lba, size = l, s
                    break
            else:
                raise FileNotFoundError(f"directory {path} not found in {self.label}")
        return list(self._dir_records(lba, size))

    def files(self):
        """{"DIR/NAME.EXT": (lba, size)} of every file on the disc, upper case."""
        if self._files is None:
            out, seen = {}, set()
            stack = [("",) + self.root()]
            while stack:
                prefix, lba, size = stack.pop()
                if lba in seen:
                    continue
                seen.add(lba)
                for name, l, s, is_dir in self._dir_records(lba, size):
                    if is_dir:
                        stack.append((prefix + name.upper() + "/", l, s))
                    else:
                        out[prefix + name.upper()] = (l, s)
            self._files = dict(sorted(out.items()))
        return self._files

    def find(self, name):
        """(path, lba, size) of a file, by its path or by its bare name (the one nearest the
        root if several), case-insensitive; None if it isn't there."""
        files = self.files()
        key = name.replace("\\", "/").strip("/").upper()
        if key in files:
            return (key,) + files[key]
        hits = [p for p in files if p.rsplit("/", 1)[-1] == key]
        if not hits:
            return None
        p = min(hits, key=lambda h: (h.count("/"), h))
        return (p,) + files[p]

    def _need(self, name):
        hit = self.find(name)
        if hit is None:
            raise FileNotFoundError(f"{name} not found in {self.label}")
        return hit

    def read_file(self, name):
        _p, lba, size = self._need(name)
        return self.read(lba, size)

    def open_file(self, name):
        p, lba, size = self._need(name)
        return DiscFile(self, lba, size, p)

    def extract(self, name, dest, progress=None):
        """Copy a file out of the image to dest (in 1 MB pieces); returns dest."""
        _p, lba, size = self._need(name)
        return self.extract_range(lba, size, dest, progress)

    def extract_range(self, lba, size, dest, progress=None):
        with open(dest, "wb") as out:
            done = 0
            while done < size:
                n = min(512 * SECTOR, size - done)
                data = self.read(lba + done // SECTOR, n)
                if not data:
                    break
                out.write(data)
                done += len(data)
                if progress:
                    progress(done, size)
        return dest

    def boot_exe(self):
        """(name, bytes) of the executable SYSTEM.CNF boots (or of the root's S???_nnn.nn
        file), or None."""
        names = []
        cnf = self.find("SYSTEM.CNF")
        if cnf:
            m = re.search(rb"BOOT\d*\s*=\s*cdrom0?:\\?([^;\s]+)", self.read(cnf[1], cnf[2]), re.I)
            if m:
                names.append(m.group(1).decode("ascii", "replace").replace("\\", "/"))
        names += [p for p in self.files() if "/" not in p and EXE_NAME.match(p)]
        for n in names:
            hit = self.find(n)
            if hit:
                return hit[0], self.read(hit[1], hit[2])
        return None

    # -- lifetime
    def close(self):
        if self.f:
            self.f.close()
            self.f = None
        if self.temp:
            shutil.rmtree(self.temp, ignore_errors=True)
            self.temp = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def open_image(path, tmpdir=None, log=print):
    """A DiscImage for a .cue, .bin, .iso or .ecm. A .ecm is decoded into tmpdir (a
    temporary folder of its own if None); the decoded copy goes away with close()."""
    src = resolve_image(path)
    if not os.path.isfile(src):
        raise DiscError(f"{path}: no such file")
    with open(src, "rb") as f:
        is_ecm = f.read(4) == ecm.MAGIC
    temp = None
    if is_ecm:
        if tmpdir:
            os.makedirs(tmpdir, exist_ok=True)
        temp = tempfile.mkdtemp(prefix="riplib_", dir=tmpdir)
        try:
            src = decode_ecm(src, temp, log)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise
    try:
        disc = DiscImage(src, label=os.path.basename(path))
    except BaseException:
        if temp:
            shutil.rmtree(temp, ignore_errors=True)
        raise
    disc.temp = temp
    return disc

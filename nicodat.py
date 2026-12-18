"""
Reader for NICO.DAT, the asset archive of Shadow of the Colossus (PS2).

Layout (all little-endian; sector numbers count 2048-byte sectors from the start of NICO.DAT):

  header        boot record, root record, segment types ("stage", "stagetexseg_def"), maps,
                ADPCM records, direct files, special fs tables. A record is (u32 sector, u32 size).
                Described in sotc-decomp's docs/nicodat.md.
  containers    each record points at one container:
    boot          two xff2 modules + named XFF definitions
    root, stage/*, stagetexseg_def/*
                  a *segment*: u32 n, n x 16-byte rows (kind, ?, definition size, payload size),
                  then the n definitions (u32 name size, u32 xff size, name, xff), then the n payloads.
                  A payload is a *bundle* of named files.
    maps/*        a *map bundle* of named files (the streamed world terrain)
    adpcm/*, direct/*, special/*
                  raw data without names (sound, movies...) or copies of the above

  bundle        u32 count, u32 name size, name; then per file a record header (20 bytes, or 16 in
                the compact form), the file's path (NUL-terminated), padding up to a sector, the data
  map bundle    u32 count, two more words; then per file (u32, u32 path size, u32 padding, u32 size),
                path, padding, data; or the compact form (u32, u32 path size), path, u32 size, data

The European release splits the archive in five parts (NICO.DAT, XAB, XAC, XAD, XAE) that form one
continuous stream; they are found automatically next to NICO.DAT, or on the disc image.

The bundle layouts were worked out by the SOTC-Translate-PS2-PS3 project (tools_ps2/sotc_nico.py),
which rebuilds the whole archive byte for byte from them. This is an independent reader that only
needs to find the files.
"""
import bisect
import os
import struct
from collections import namedtuple

from riplib import discimage

SECTOR = 2048
PART_NAMES = ("nico.dat", "xab", "xac", "xad", "xae")

Record = namedtuple("Record", "name sector size")
# One named file inside the archive. `container` is the record name of the container it was found
# in (e.g. "stage/files/0123"), `offset` its absolute byte offset in the archive stream.
Entry = namedtuple("Entry", "name container offset size kind")


class FormatError(ValueError):
    pass


class Archive:
    """The archive stream (one or several files, read as one): NICO.DAT and its parts, from a
    folder or from the game's disc image (.iso, or .bin/.cue/.ecm; read through
    riplib.discimage)."""

    def __init__(self, path, tmpdir=None, log=print):
        path = os.fspath(path)
        self.disc = None
        if os.path.isfile(path) and discimage.is_disc_image(path):
            self._open_disc(path, tmpdir, log)
            return
        if os.path.isdir(path):
            found = {f.lower().rstrip("."): os.path.join(path, f) for f in os.listdir(path)}
            if "nico.dat" not in found:
                raise FileNotFoundError(f"no NICO.DAT in {path}")
            path = found["nico.dat"]
        folder = os.path.dirname(os.path.abspath(path))
        siblings = {f.lower().rstrip("."): os.path.join(folder, f) for f in os.listdir(folder)}
        self.paths = [path]
        if os.path.basename(path).lower().rstrip(".") == "nico.dat":
            for p in PART_NAMES[1:]:
                if p not in siblings:
                    break
                self.paths.append(siblings[p])
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self._index()
        self.files = [open(p, "rb") for p in self.paths]

    def _open_disc(self, path, tmpdir, log):
        disc = discimage.open_image(path, tmpdir, log)
        files = disc.files()
        by_name = {}
        for p in files:
            by_name.setdefault(p.rsplit("/", 1)[-1].lower().rstrip("."), p)
        if "nico.dat" not in by_name:
            disc.close()
            raise FileNotFoundError(f"no NICO.DAT on {path} - is it Shadow of the Colossus?")
        parts = [by_name["nico.dat"]]
        for p in PART_NAMES[1:]:
            if p not in by_name:
                break
            parts.append(by_name[p])
        self.disc = disc
        self.paths = [f"{os.path.basename(path)}:{p}" for p in parts]
        self.sizes = [files[p][1] for p in parts]
        self._index()
        self.files = [disc.open_file(p) for p in parts]

    def _index(self):
        self.starts = [0]
        for s in self.sizes:
            self.starts.append(self.starts[-1] + s)
        self.size = self.starts[-1]

    def close(self):
        for f in self.files:
            f.close()
        if self.disc is not None:
            self.disc.close()
            self.disc = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def read(self, offset, size):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise FormatError(f"read of {size} bytes at {offset:#x} is past the end of the archive "
                              f"({self.size:#x}); is a part (XAB...XAE) missing?")
        out = bytearray()
        while size:
            i = bisect.bisect_right(self.starts, offset) - 1
            n = min(size, self.starts[i + 1] - offset)
            f = self.files[i]
            f.seek(offset - self.starts[i])
            chunk = f.read(n)
            if len(chunk) != n:
                raise FormatError("short read")
            out += chunk
            offset += n
            size -= n
        return bytes(out)


class _Cursor:
    def __init__(self, data, pos=0):
        self.data, self.pos = data, pos

    def take(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise FormatError("header runs past its end")
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u16(self):
        return struct.unpack("<H", self.take(2))[0]

    def names(self, count):
        raw = self.take(self.u32())
        names = raw.rstrip(b"\0").split(b"\0") if count else []
        if len(names) != count:
            raise FormatError("name table does not match its count")
        return [n.decode("ascii") for n in names]


class Header:
    """The table of contents at the start of NICO.DAT."""

    def __init__(self, data, archive_size, languages):
        c = _Cursor(data)
        self.records = []
        self.languages = languages
        self.maps = {}          # map name -> {(kind, variant): [record names]}
        self.tex_segs = {}      # map name -> [(x, y, seg)]

        def rec(name):
            sector, size = c.u32(), c.u32()
            r = Record(name, sector, size)
            self.records.append(r)
            return r

        rec("boot")
        rec("root")
        ntypes = c.u32()
        if not 1 <= ntypes <= 16:
            raise FormatError("unexpected segment type count")
        self.segment_types = {}
        for tname in c.names(ntypes):
            n = c.u32()
            index = [c.u16() for _ in range(n)]
            nfiles, nloc = c.u32(), c.u32()
            if nfiles > 100000 or nloc > 100000:
                raise FormatError("implausible segment counts")
            for i in range(nfiles):
                rec(f"{tname}/files/{i:04d}")
            for i in range(nloc):
                for lang in range(languages):
                    rec(f"{tname}/localized/{i:03d}/lang{lang + 1}")
            for v in index:
                if v & 0x8000:
                    if (v & 0x7FFF) >= nloc:
                        raise FormatError("segment index out of range")
                elif v >= nfiles:
                    raise FormatError("segment index out of range")
            self.segment_types[tname] = dict(index=index, files=nfiles, localized=nloc)
        nmaps = c.u32()
        if nmaps > 100:
            raise FormatError("implausible map count")
        for _ in range(nmaps):
            mname = c.take(c.u32()).rstrip(b"\0").decode("ascii")
            counts = [c.u32() for _ in range(3)]          # data types 2, 1, 0
            if any(n > 100000 for n in counts):
                raise FormatError("implausible map table size")
            tables = {}
            for kind, n in zip((2, 1, 0), counts):
                for variant in (0, 1):
                    tables[(kind, variant)] = [rec(f"maps/{mname}/{kind}/{variant}/{i:04d}").name
                                               for i in range(n)]
            self.maps[mname] = tables
            nt = c.u32()
            self.tex_segs[mname] = [struct.unpack("<iiI", c.take(12)) for _ in range(nt)]
        for cat in ("adpcm", "direct"):
            n = c.u32()
            if n > 100000:
                raise FormatError("implausible record count")
            for i in range(n):
                rec(f"{cat}/{i:04d}")
        nspecial = c.u32()
        if nspecial > 1000:
            raise FormatError("implausible special table count")
        if nspecial:
            for sname in c.names(nspecial):
                n, size = c.u32(), c.u32()
                if size != 16 * n:
                    raise FormatError("unexpected special table layout")
                for i in range(n):
                    c.take(8)
                    rec(f"special/{sname}/{i:04d}")
        self.size = c.pos
        for r in self.records:
            if r.size and (r.sector * SECTOR < self.size or r.sector * SECTOR + r.size > archive_size):
                raise FormatError(f"{r.name} points outside the archive")


def read_header(archive):
    data = archive.read(0, min(4 << 20, archive.size))
    good = []
    for languages in range(1, 9):
        try:
            good.append(Header(data, archive.size, languages))
        except (FormatError, struct.error, UnicodeDecodeError):
            pass
    if len(good) > 1 and all(g.records == good[0].records for g in good):
        good = good[:1]       # no localized files: the language count does not matter
    if len(good) != 1:
        raise FormatError("this does not look like a Shadow of the Colossus NICO.DAT "
                          "(the header did not parse" + (", ambiguously" if good else "") + ")")
    return good[0]


# ----------------------------------------------------------------------------------------------
# Containers

def _cstr(raw):
    if not raw.endswith(b"\0"):
        raise FormatError("unterminated name")
    return raw[:-1].decode("ascii", "replace")


def _bundle_records(data, pos, count, base, compact):
    """Files of a (segment payload) bundle. Returns [(name, start, size)] or raises."""
    out = []
    for _ in range(count):
        hsize = 16 if compact else 20
        if pos + hsize > len(data):
            raise FormatError("short bundle record")
        _a, _b, path_size, size = struct.unpack_from("<4I", data, pos)
        pad = 0 if compact else struct.unpack_from("<I", data, pos + 16)[0]
        name_end = pos + hsize + path_size
        if not path_size or path_size > 1024 or name_end > len(data):
            raise FormatError("bad bundle record")
        name = _cstr(data[pos + hsize:name_end])
        start = name_end + pad
        if not compact and (base + start) % SECTOR:
            raise FormatError("bundle file not sector aligned")
        if start + size > len(data):
            raise FormatError("bundle file runs past the bundle")
        out.append((name, start, size))
        pos = start + size
    if pos != len(data):
        raise FormatError("bytes left over after the bundle's files")
    return out


def _map_records(data, pos, count, base, compact):
    out = []
    for _ in range(count):
        hsize = 8 if compact else 16
        if pos + hsize > len(data):
            raise FormatError("short map record")
        _a, path_size = struct.unpack_from("<2I", data, pos)
        if not path_size or path_size > 1024:
            raise FormatError("bad map record")
        name_end = pos + hsize + path_size
        if name_end > len(data):
            raise FormatError("bad map record")
        name = _cstr(data[pos + hsize:name_end])
        if compact:
            if name_end + 4 > len(data):
                raise FormatError("short map record")
            size = struct.unpack_from("<I", data, name_end)[0]
            start = name_end + 4
        else:
            pad, size = struct.unpack_from("<2I", data, pos + 8)
            start = name_end + pad
            if (base + start) % SECTOR:
                raise FormatError("map file not sector aligned")
        if start + size > len(data):
            raise FormatError("map file runs past the bundle")
        out.append((name, start, size))
        pos = start + size
    if pos != len(data):
        raise FormatError("bytes left over after the map bundle's files")
    return out


def parse_bundle(data, base=0, map_format=False):
    """[(name, start, size)] of a bundle (segment payload) or a map bundle."""
    if len(data) < 12:
        raise FormatError("short bundle")
    count, name_size = struct.unpack_from("<II", data)
    pos = 12 if map_format else 8 + name_size
    if count > 100000 or pos > len(data):
        raise FormatError("bad bundle header")
    reader = _map_records if map_format else _bundle_records
    results = []
    errors = []
    for compact in (False, True):
        try:
            results.append(reader(data, pos, count, base, compact))
        except (FormatError, struct.error) as e:
            errors.append(str(e))
    if not results:
        raise FormatError("unknown bundle layout (" + "; ".join(errors) + ")")
    if count and len(results) > 1 and results[0] != results[1]:
        raise FormatError("ambiguous bundle layout")
    return results[0]


def parse_segment(data):
    """(definitions [(name, start, size)], payload files [(name, start, size)]) of a segment."""
    if len(data) < 4:
        raise FormatError("short segment")
    count = struct.unpack_from("<I", data)[0]
    table_end = 4 + 16 * count
    if count > 100000 or table_end > len(data):
        raise FormatError("bad segment table")
    rows = [struct.unpack_from("<4I", data, 4 + 16 * i) for i in range(count)]
    defs, files = [], []
    pos = table_end
    payload = table_end + sum(r[2] for r in rows)
    if payload + sum(r[3] for r in rows) != len(data):
        raise FormatError("segment size does not match its table")
    for kind, _unk, def_size, pay_size in rows:
        name_size, xff_size = struct.unpack_from("<II", data, pos)
        name = _cstr(data[pos + 8:pos + 8 + name_size])
        start = pos + 8 + name_size
        if start + xff_size != pos + def_size:
            raise FormatError("definition size does not match the segment table")
        defs.append((f"_definitions/type_{kind:03d}/{name}.xff", start, xff_size))
        pos += def_size
        if pay_size:
            files += [(n, payload + s, z) for n, s, z in
                      parse_bundle(data[payload:payload + pay_size], payload)]
        payload += pay_size
    return defs, files


def _boot_files(data):
    out = []
    pos = 0
    for name in ("csv_root", "sheet_types"):
        size = struct.unpack_from("<I", data, pos)[0]
        out.append((f"_definitions/boot/{name}.xff", pos + 4, size))
        pos += 4 + size
    count = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    for _ in range(count):
        name_size, xff_size = struct.unpack_from("<II", data, pos)
        name = _cstr(data[pos + 8:pos + 8 + name_size])
        out.append((f"_definitions/types/{name}.xff", pos + 8 + name_size, xff_size))
        pos += 8 + name_size + xff_size
    return out


def container_files(record_name, data):
    """Named files [(name, start, size)] inside one container."""
    if record_name == "boot":
        return _boot_files(data)
    if record_name == "root" or record_name.startswith(("stage/", "stagetexseg_def/")):
        defs, files = parse_segment(data)
        return defs + files
    if record_name.startswith("maps/"):
        return parse_bundle(data, 0, map_format=True)
    return []


def scan_xff(data):
    """Fallback when a container's layout is not understood (dormin's approach): find the XFF
    files by their header and take the name stored in front of each one."""
    out = []
    pos = 0
    prev_end = 0
    while True:
        i = min([j for j in (data.find(b"xff2", pos), data.find(b"xff\0", pos)) if j >= 0], default=-1)
        if i < 0 or i + 0x70 > len(data):
            break
        w = struct.unpack_from("<28I", data, i)
        size = w[5]
        if w[1] or w[2] or not 0x70 <= size <= len(data) - i:
            pos = i + 1
            continue
        look = data[max(prev_end, i - 4096):i]
        name = None
        for ext in (b".nmo", b".nto", b".skb", b".anb", b".xff"):
            j = look.rfind(ext + b"\0")
            if j >= 0:
                k = look.rfind(b"\0", 0, j)
                cand = look[k + 1:j + 4]
                if cand and all(32 < c < 127 for c in cand):
                    if name is None or j > name[0]:
                        name = (j, cand.decode("ascii"))
        out.append((name[1] if name else f"_unnamed_{i:08x}.xff", i, size))
        pos = prev_end = i + size
    return out


def kind_of(name):
    ext = os.path.splitext(name)[1].lower().lstrip(".")
    return ext or "?"


class NicoDat:
    """Opens NICO.DAT (and its parts), reads its header and indexes every named file."""

    def __init__(self, path, progress=None):
        self.archive = path if isinstance(path, Archive) else Archive(path)
        self.header = read_header(self.archive)
        self.entries = []
        self.errors = []
        seen = set()
        recs = [r for r in self.header.records if r.size]
        for i, r in enumerate(recs):
            key = (r.sector, r.size)
            if key in seen:          # special fs tables and localized slots reuse records
                continue
            seen.add(key)
            if not (r.name in ("boot", "root") or r.name.startswith(("stage/", "stagetexseg_def/", "maps/"))):
                continue
            base = r.sector * SECTOR
            data = self.archive.read(base, r.size)
            try:
                files = container_files(r.name, data)
            except (FormatError, struct.error, UnicodeDecodeError) as e:
                self.errors.append(f"{r.name}: {e} (scanned for XFF files instead)")
                files = scan_xff(data)
            for name, start, size in files:
                self.entries.append(Entry(name, r.name, base + start, size, kind_of(name)))
            if progress:
                progress(i + 1, len(recs))

    def close(self):
        self.archive.close()

    def read(self, entry):
        return self.archive.read(entry.offset, entry.size)

    def by_kind(self, *kinds):
        return [e for e in self.entries if e.kind in kinds]

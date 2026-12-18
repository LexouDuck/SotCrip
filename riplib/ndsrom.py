"""
Nintendo DS ROMs (.nds): the files of the ROM's NitroFS, read through its file name table
(FNT) and file allocation table (FAT). The counterpart of discimage.py for DS games, with
the same names: open_image(), files(), find(), read_file(), open_file(), extract(), close().
Shared by every *rip script (riplib), the same file in each repo.

    rom = ndsrom.open_image("game.nds")
    rom.files()               # {"dir/name.ext": (offset, size)}, the ROM's own case
    rom.read_file("models/Samus_Model.bin")       # paths are case-insensitive
"""
import os
import struct


class RomError(ValueError):
    pass


def is_rom_image(path):
    """True if path looks like a .nds ROM."""
    if not os.path.isfile(path):
        return False
    if path.lower().endswith((".nds", ".srl")):
        return True
    with open(path, "rb") as f:
        head = f.read(0x160)
    # the Nintendo logo's CRC is always 0xCF56
    return len(head) >= 0x160 and struct.unpack_from("<H", head, 0x15C)[0] == 0xCF56


class _File:
    def __init__(self, f, start, size):
        self.f, self.start, self.size, self.pos = f, start, size, 0

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        self.f.seek(self.start + self.pos)
        out = self.f.read(n)
        self.pos += len(out)
        return out

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class NdsRom:
    def __init__(self, path, label=None):
        self.path = path
        self.label = label or os.path.basename(path)
        self.temp = None
        self.f = open(path, "rb")
        head = self.f.read(0x200)
        if len(head) < 0x200:
            self.f.close()
            raise RomError(f"{path}: too short for a DS ROM")
        self.title = head[0:12].split(b"\0")[0].decode("ascii", "replace")
        self.game_code = head[0x0C:0x10].decode("ascii", "replace")
        fnt_off, fnt_size, fat_off, fat_size = struct.unpack_from("<IIII", head, 0x40)
        self.f.seek(fnt_off)
        fnt = self.f.read(fnt_size)
        self.f.seek(fat_off)
        fat = self.f.read(fat_size)
        self.fat = [struct.unpack_from("<II", fat, i) for i in range(0, len(fat) - 7, 8)]
        self.ids = {}                           # path -> file id
        self._lower = {}

        def walk(dir_id, prefix, depth=0):
            if depth > 32:
                raise RomError(f"{path}: file name table loops")
            sub_off, first_id, _ = struct.unpack_from("<IHH", fnt, (dir_id & 0xFFF) * 8)
            pos, file_id = sub_off, first_id
            while pos < len(fnt):
                t = fnt[pos]
                pos += 1
                if t == 0:
                    break
                name = fnt[pos:pos + (t & 0x7F)].decode("ascii", "replace")
                pos += t & 0x7F
                if t & 0x80:
                    sub_id = struct.unpack_from("<H", fnt, pos)[0]
                    pos += 2
                    walk(sub_id, prefix + name + "/", depth + 1)
                else:
                    self.ids[prefix + name] = file_id
                    file_id += 1

        try:
            walk(0xF000, "")
        except struct.error:
            self.f.close()
            raise RomError(f"{path}: bad file name table - is it a DS ROM?")
        self._lower = {p.lower(): p for p in self.ids}

    def files(self):
        """{path: (offset, size)} of every file in the ROM."""
        out = {}
        for p, i in self.ids.items():
            start, end = self.fat[i] if i < len(self.fat) else (0, 0)
            out[p] = (start, max(0, end - start))
        return out

    def find(self, name):
        """(path, offset, size) by path (case-insensitive), or None."""
        p = self._lower.get(name.replace("\\", "/").strip("/").lower())
        if p is None:
            return None
        start, end = self.fat[self.ids[p]]
        return p, start, max(0, end - start)

    def _need(self, name):
        hit = self.find(name)
        if hit is None:
            raise FileNotFoundError(f"{name} not found in {self.label}")
        return hit

    def read_file(self, name):
        _p, start, size = self._need(name)
        self.f.seek(start)
        return self.f.read(size)

    def read_id(self, file_id):
        start, end = self.fat[file_id]
        self.f.seek(start)
        return self.f.read(end - start)

    def open_file(self, name):
        _p, start, size = self._need(name)
        return _File(self.f, start, size)

    def extract(self, name, dest, progress=None):
        data = self.read_file(name)
        with open(dest, "wb") as f:
            f.write(data)
        if progress:
            progress(len(data), len(data))
        return dest

    def close(self):
        if self.f:
            self.f.close()
            self.f = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def open_image(path, tmpdir=None, log=print):
    """An NdsRom for a .nds file (tmpdir and log are there to match discimage.open_image)."""
    if not os.path.isfile(path):
        raise RomError(f"{path}: no such file")
    return NdsRom(path)

"""
NTO2 textures (the payload of a .nto XFF file).

NTO2 header, offsets from its start (MANAGER.XFF texture code, per the celosia and
SOTC-Translate-PS2-PS3 notes):
  +0x00  "NTO2"
  +0x0C  block word (scroll row pair at runtime)
  +0x14  offset of the pixels         +0x18  offset of the palette (CLUT)
  +0x1C  byte: pixel format (PSM)     0x00 PSMCT32, 0x02 PSMCT16, 0x13 PSMT8, 0x14 PSMT4
  +0x1D  byte: mip level count in the high nibble
  +0x1E  byte: log2(width) in the low nibble, log2(height) in the high nibble
  +0x1F  byte: one bit per mip level, set when that level is stored "swizzled": written to GS memory
         as if it were 32-bit pixels (fast upload) and read back as 8- or 4-bit indices
  +0x20..0x94  texture animation (UV scroll, palette cycling) and sampling (filters, alpha test, LOD)

Palettes are 32-bit RGBA with PS2 alpha (0x80 = opaque); 256-colour palettes are stored in the GS's
CSM1 order (the 2nd and 3rd groups of 8 entries in every 32 are swapped).

The swizzle address formulas are the well-known ones from Sparky's PS2 swizzle code (as used by
dormin), with the 4-bit page pitch corrected for textures that are not square (as found by
SOTC-Translate-PS2-PS3). Implemented here with numpy.
"""
import struct
from functools import lru_cache

import numpy as np

from xff import Xff, XffError

PSM_BPP = {0x00: 32, 0x01: 24, 0x02: 16, 0x0A: 16, 0x13: 8, 0x14: 4}


class NtoError(ValueError):
    pass


@lru_cache(maxsize=256)
def _swizzle8(w, h):
    y, x = np.indices((h, w), dtype=np.int64)
    swap = (((y + 2) >> 2) & 1) * 4
    row = (((y & ~3) >> 1) + (y & 1)) & 7
    a = (y & ~15) * w + (x & ~15) * 2 + row * w * 2 + ((x + swap) & 7) * 4 + ((y >> 1) & 1) + ((x >> 2) & 2)
    return a


@lru_cache(maxsize=256)
def _swizzle4(w, h):
    """Nibble addresses."""
    y, x = np.indices((h, w), dtype=np.int64)
    pages_h = (w + 127) // 128
    pitch = max(w, 128)
    page = (y // 128) * pages_h + x // 128
    loc = (page // pages_h) * 32 * pitch * 2 + (page % pages_h) * 64 * 4
    loc += (((x & 127) & ~31) >> 1) * pitch + ((y & 127) & ~15) * 2
    swap = (((y + 2) >> 2) & 1) * 4
    row = (((y & ~3) >> 1) + (y & 1)) & 7
    loc += row * pitch * 2 + ((x + swap) & 7) * 4 + ((x >> 3) & 3)
    return loc * 2 + ((y >> 1) & 1)


def _valid(addr, count):
    return addr.size == count and int(addr.min()) >= 0 and int(addr.max()) < count \
        and len(np.unique(addr)) == count


def _csm1(n):
    i = np.arange(n)
    if n != 256:
        return i
    return (i & 0xE7) | ((i & 8) << 1) | ((i & 16) >> 1)


def ps2_alpha(a):
    a = a.astype(np.uint16) * 2
    return np.minimum(a, 255).astype(np.uint8)


class Texture:
    """Decoded NTO: rgba (H, W, 4) uint8 of the top mip level, plus header info."""

    def __init__(self, name, rgba, psm, levels, swizzled, raw_header):
        self.name, self.rgba, self.psm, self.levels, self.swizzled = name, rgba, psm, levels, swizzled
        self.header = raw_header

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]

    @property
    def has_alpha(self):
        return bool((self.rgba[..., 3] < 250).any())

    @property
    def alpha_kind(self):
        """"opaque" (a stray 1% of see-through pixels aside); "blend" for textures that are mostly
        semi-transparent (fur shells, glows, eyes, smoke, clouds); otherwise "cutout": solid with
        clean-edged holes or fringes (foliage, hair, a fawn's ears), best drawn with an alpha
        cutoff, as blended surfaces are not depth-sorted by most viewers."""
        a = self.rgba[..., 3]
        clear = float((a < 8).mean())
        mid = float(((a >= 8) & (a < 250)).mean())
        solid = 1.0 - clear - mid
        if clear + mid < 0.01:
            return "opaque"
        if solid < 0.03:                    # nothing fully solid: glows, fur shells, icons
            return "blend"
        if clear > 0.15:                    # solid with see-through areas: leaves, branches
            return "cutout"
        if mid > 0.5 * (mid + solid):
            return "blend"
        return "cutout"

    @property
    def sampling(self):
        """(mag_filter, min_filter, alpha_test, alpha_ref) words from the header."""
        h = self.header
        if len(h) < 0x98:
            return None
        return struct.unpack_from("<4I", h, 0x74)


def decode_nto2(sec, base=0, name=""):
    if sec[base:base + 4] != b"NTO2":
        raise NtoError("no NTO2 signature")
    pix_off, pal_off = struct.unpack_from("<II", sec, base + 0x14)
    psm, mip, dims, swz = sec[base + 0x1C:base + 0x20]
    psm &= 0x3F
    if psm not in PSM_BPP:
        raise NtoError(f"unsupported pixel format {psm:#x}")
    bpp = PSM_BPP[psm]
    w, h = 1 << (dims & 15), 1 << (dims >> 4)
    levels = max(1, mip >> 4)
    count = w * h
    pstart = base + pix_off
    nbytes = count * bpp // 8
    if pstart + nbytes > len(sec):
        raise NtoError("pixels run past the end of the file")
    pix = np.frombuffer(sec, np.uint8, nbytes, pstart)
    swizzled = bool(swz & 1)

    if bpp in (4, 8):
        ncol = 1 << bpp
        pal = np.frombuffer(sec, np.uint8, ncol * 4, base + pal_off).reshape(ncol, 4)
        pal = pal[_csm1(ncol)].copy()
        pal[:, 3] = ps2_alpha(pal[:, 3])
        if bpp == 8:
            idx = pix
            if swizzled:
                a = _swizzle8(w, h)
                if _valid(a, count):
                    idx = pix[a.reshape(-1)]
            idx = idx.reshape(h, w)
        else:
            nib = np.empty(count, np.uint8)
            nib[0::2] = pix & 15
            nib[1::2] = pix >> 4
            if swizzled:
                a = _swizzle4(w, h)
                if _valid(a, count):
                    nib = nib[a.reshape(-1)]
            idx = nib.reshape(h, w)
        rgba = pal[idx]
    elif bpp == 32:
        rgba = pix.reshape(h, w, 4).copy()
        rgba[..., 3] = ps2_alpha(rgba[..., 3])
    elif bpp == 24:
        rgb = pix.reshape(h, w, 3)
        rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2)
    else:   # 16-bit A1B5G5R5
        v = np.frombuffer(sec, "<u2", count, pstart).reshape(h, w).astype(np.uint32)
        rgba = np.stack([(v & 31) << 3, ((v >> 5) & 31) << 3, ((v >> 10) & 31) << 3,
                         np.where(v & 0x8000, 255, 255)], axis=2).astype(np.uint8)
    hdr_end = min(len(sec), base + 0x100)
    return Texture(name, np.ascontiguousarray(rgba), psm, levels, swizzled, bytes(sec[base:hdr_end]))


def decode_nto_file(data, name=""):
    """Decode a whole .nto file (XFF wrapped)."""
    try:
        x = Xff(data)
        sec, entry = x.payload()
    except XffError:
        if data[:4] == b"NTO2":
            return decode_nto2(data, 0, name)
        raise
    if sec[entry:entry + 4] == b"NTO2":
        return decode_nto2(sec, entry, name)
    if sec[:4] == b"NTO2":
        return decode_nto2(sec, 0, name)
    i = data.find(b"NTO2")
    if i < 0:
        raise NtoError("no NTO2 data in this file")
    return decode_nto2(data, i, name)

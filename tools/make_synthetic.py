#!/usr/bin/env python3
"""
Builds a small synthetic NICO.DAT laid out like the real one (header, one stage segment with a
bundle, one map bundle), holding made-up models and textures, to test sotcrip without the game.

    python tools/make_synthetic.py test/NICO.DAT
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import nto  # noqa: E402

SECTOR = 2048


def xff(payload, entry=0):
    """XFF with two sections: an empty one and `payload`."""
    names = b"\0.data\0"
    hdr_size = 0x70
    secname_offs = hdr_size
    sec_table = secname_offs + 8
    secstr = sec_table + 64
    data_off = (secstr + len(names) + 15) & ~15
    size = data_off + len(payload)
    w = [0] * 28
    w[0] = struct.unpack("<I", b"xff2")[0]
    w[5] = size
    w[16] = 2
    w[19] = entry
    w[20:28] = [0, 0, 0, sec_table, 0, 0, secname_offs, secstr]
    out = bytearray(struct.pack("<28I", *w))
    out += struct.pack("<II", 0, 1)
    out += struct.pack("<8I", 0, 0, 0, 0, 0, 0, 0, 0)
    out += struct.pack("<8I", 0, 0, len(payload), 16, 1, 0, 0, data_off)
    out += names
    out += b"\0" * (data_off - len(out))
    out += payload
    return bytes(out)


def make_nto(rgba_index, palette, bpp=8, swizzle=True):
    """rgba_index: (h, w) palette indices; palette (n, 4) RGBA with PS2 alpha."""
    h, w = rgba_index.shape
    count = w * h
    flat = rgba_index.reshape(-1).astype(np.uint8)
    if bpp == 8:
        stored = flat.copy()
        if swizzle:
            a = nto._swizzle8(w, h).reshape(-1)
            stored = np.zeros(count, np.uint8)
            stored[a] = flat
        pix = stored.tobytes()
        n = 256
    else:
        nib = flat.copy()
        if swizzle:
            a = nto._swizzle4(w, h).reshape(-1)
            nib = np.zeros(count, np.uint8)
            nib[a] = flat
        pix = (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tobytes()
        n = 16
    pal = np.zeros((n, 4), np.uint8)
    pal[:len(palette)] = palette
    stored_pal = np.zeros_like(pal)
    stored_pal[nto._csm1(n)] = pal          # inverse of the decoder's gather
    hdr = bytearray(0x100)
    hdr[0:4] = b"NTO2"
    struct.pack_into("<II", hdr, 0x14, 0x100, 0x100 + len(pix))
    hdr[0x1C] = 0x13 if bpp == 8 else 0x14
    hdr[0x1D] = 1 << 4
    hdr[0x1E] = (int(np.log2(w))) | (int(np.log2(h)) << 4)
    hdr[0x1F] = 1 if swizzle else 0
    return xff(bytes(hdr) + pix + stored_pal.tobytes())


def vif(cmd, num=0, imm=0):
    return struct.pack("<HBB", imm, num, cmd)


def strips_block(strips):
    """Vertex block for a list of strips [(pos (n,3), nrm, uv, col)]."""
    out = bytearray(b"\0" * 12)
    for pos, nrm, uv, col in strips:
        n = len(pos)
        out += vif(0x05, 0, 0)                               # STMOD
        tag = n | (1 << 15) | (1 << 46) | (4 << 47) | (3 << 60)
        out += vif(0x6C, 1, 0) + struct.pack("<QQ", tag, 0x512)
        out += vif(0x68, n, 1) + np.asarray(pos, "<f4").tobytes()
        nq = np.zeros((n, 4), "<i2")
        nq[:, :3] = np.round(np.asarray(nrm) * 4096)
        out += vif(0x6D, n, 2) + nq.tobytes()
        uvq = np.round(np.asarray(uv) * 4096).astype("<i2").tobytes()
        uvq += b"\0" * (-len(uvq) % 4)
        out += vif(0x65, n, 3) + uvq
        out += vif(0x6E, n, 4) + np.asarray(col, np.uint8).tobytes()
        out += vif(0x17)                                     # MSCNT
    while len(out) % 16:
        out += b"\0"
    return bytes(out)


def make_nmo(texname, strips, surfname="mat0"):
    """One texture, one surface, one draw packet."""
    sec = bytearray(0x100)                                   # NMO header at 0
    sec[0:4] = b"NMO\0"
    strings = bytearray()

    def s(txt):
        o = 0x100 + len(strings)
        strings.extend(txt.encode() + b"\0")
        return o

    t_name = s(texname)
    s_name = s(surfname)
    while len(strings) % 16:
        strings.append(0)
    sec += strings
    tex_off = len(sec)
    tex = bytearray(32)
    tex[0:4] = b"TEX\0"
    struct.pack_into("<I", tex, 4, t_name)
    struct.pack_into("<HH", tex, 28, 64, 64)
    sec += tex
    srf_off = len(sec)
    srf = bytearray(288)
    srf[0:4] = b"SRF\0"
    ntri = sum(len(p) - 2 for p, *_ in strips)
    struct.pack_into("<3I", srf, 4, ntri, len(strips), s_name)
    struct.pack_into("<i", srf, 0x2C, 0)
    sec += srf
    block = strips_block(strips)
    pk_off = len(sec)
    blk_off = pk_off + 32
    sec += struct.pack("<IIIiIIII", len(block), 0, 0, -1, blk_off, ntri, len(strips), 0)
    sec += block
    struct.pack_into("<II", sec, 0x18, 0, 1)
    struct.pack_into("<II", sec, 0x40, tex_off, 1)
    struct.pack_into("<II", sec, 0x50, srf_off, 1)
    struct.pack_into("<II", sec, 0x60, pk_off, 1)
    return xff(bytes(sec), 0)


def cube_strips(size=1.0, centre=(0, 0, 0)):
    c = np.array(centre, float)
    strips = []
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    for n, u, v in faces:
        n, u, v = map(np.array, (n, u, v))
        pts = [c + size * (n + su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (-1, 1), (1, 1))]
        uv = [(0, 1), (1, 1), (0, 0), (1, 0)]
        strips.append((np.array(pts), np.tile(n, (4, 1)), np.array(uv), np.full((4, 4), 0x80)))
    return strips


def bundle(files, base):
    """Non-compact bundle: u32 count, u32 name size, name, then per file 20-byte record."""
    name = b"bundle\0\0"
    out = bytearray(struct.pack("<II", len(files), len(name)) + name)
    for fname, data in files:
        path = fname.encode() + b"\0"
        rec_end = len(out) + 20 + len(path)
        pad = -(base + rec_end) % SECTOR
        out += struct.pack("<5I", 0, 0, len(path), len(data), pad) + path + b"\0" * pad + data
    return bytes(out)


def map_bundle(files):
    out = bytearray(struct.pack("<III", len(files), 0, 0))
    for fname, data in files:
        path = fname.encode() + b"\0"
        rec_end = len(out) + 16 + len(path)
        pad = -rec_end % SECTOR
        out += struct.pack("<4I", 0, len(path), pad, len(data)) + path + b"\0" * pad + data
    return bytes(out)


def segment(defs, payloads):
    """defs: [(kind, name, xff bytes)], payloads: [[(fname, data)] or None] (same length)."""
    table_size = 4 + 16 * len(defs)
    dblobs = []
    for kind, name, x in defs:
        nm = name.encode() + b"\0"
        dblobs.append(struct.pack("<II", len(nm), len(x)) + nm + x)
    pos = table_size + sum(len(d) for d in dblobs)
    pblobs = []
    for p in payloads:
        b = bundle(p, pos) if p else b""
        pblobs.append(b)
        pos += len(b)
    out = bytearray(struct.pack("<I", len(defs)))
    for (kind, _, _), d, p in zip(defs, dblobs, pblobs):
        out += struct.pack("<4I", kind, 0, len(d), len(p))
    out += b"".join(dblobs) + b"".join(pblobs)
    return bytes(out)


def build(path):
    rng = np.random.default_rng(1)
    idx = (np.add.outer(np.arange(64) // 8, np.arange(64) // 8) % 2) * 1 + (np.arange(64)[None, :] // 32) * 2
    pal = np.array([[200, 60, 40, 0x80], [240, 220, 180, 0x80], [40, 90, 200, 0x80], [250, 250, 250, 0x40]])
    tex8 = make_nto(idx.astype(np.uint8), pal, 8, True)
    idx4 = (np.add.outer(np.arange(128) // 16, np.arange(128) // 16) % 4).astype(np.uint8)
    pal4 = np.array([[30, 140, 60, 0x80], [90, 200, 90, 0x80], [120, 90, 50, 0x80], [200, 190, 160, 0x80]])
    tex4 = make_nto(idx4, pal4, 4, True)
    box = make_nmo("test_box_tex", cube_strips(1.0), "box_surface")
    chunks = []
    for i, (gx, gz) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        strips = cube_strips(0.5, (gx * 1.0, 0, gz * 1.0))
        chunks.append((f"zz_zz_m0{gx + 1}_p0{gz + 1}_lyr0.nmo", make_nmo("ground_tex", strips, "ground")))

    # containers
    seg = segment([(1, "TEX_TEST_BOX", xff(b"defn" + b"\0" * 28))],
                  [[("test_box.nmo", box), ("nto/test_box_tex.nto", tex8)]])
    texseg = segment([(1, "STAGETEX", xff(b"defn" + b"\0" * 28))], [[("nto/ground_tex.nto", tex4)]])
    mp = map_bundle(chunks)
    root = segment([(1, "ROOT", xff(b"root" + b"\0" * 28))], [None])

    containers = [("root", root), ("stage", seg), ("stagetexseg_def", texseg), ("map", mp)]
    # header
    def header(recs):
        h = bytearray()
        h += struct.pack("<II", *recs["boot"]) + struct.pack("<II", *recs["root"])
        names = b"stage\0stagetexseg_def\0"
        h += struct.pack("<II", 2, len(names)) + names
        h += struct.pack("<I", 1) + struct.pack("<H", 0) + struct.pack("<II", 1, 0) + struct.pack("<II", *recs["stage"])
        h += struct.pack("<I", 1) + struct.pack("<H", 0) + struct.pack("<II", 1, 0) + struct.pack("<II", *recs["stagetexseg_def"])
        mname = b"test\0\0\0\0"
        h += struct.pack("<I", 1) + struct.pack("<I", len(mname)) + mname + struct.pack("<3I", 0, 0, 1)
        h += struct.pack("<II", *recs["map"]) + struct.pack("<II", 0, 0)
        h += struct.pack("<I", 0)                  # tex segs
        h += struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<I", 0)  # adpcm, direct, special
        return bytes(h)

    recs = {"boot": (0, 0)}
    for name, _ in containers:
        recs[name] = (0, 0)
    hsize = len(header(recs))
    pos = (hsize + SECTOR - 1) // SECTOR
    blobs = []
    for name, data in containers:
        recs[name] = (pos, len(data))
        blobs.append((pos, data))
        pos += (len(data) + SECTOR - 1) // SECTOR
    out = bytearray(header(recs))
    for sector, data in blobs:
        out += b"\0" * (sector * SECTOR - len(out))
        out += data
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)
    print(f"wrote {path} ({len(out)} bytes)")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "test/NICO.DAT")

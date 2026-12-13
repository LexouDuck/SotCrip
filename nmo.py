"""
NMO models (the payload of a .nmo XFF file): characters, colossi, props and map terrain chunks.

Offsets are from the start of the XFF's data section (pointers in it are stored unrelocated).
Worked out from dormin (nmo.ml, reeng/nmo.py) and the celosia port's notes on the model header
(docs/display_map.md "Model header", "Surface", "Draw packet"):

  NMO header (at the XFF entry offset)
    +0x00  "NMO\\0"
    +0x18  flags (bit 0: has LOD models)     +0x1C  LOD count
    +0x20  bounds (4 floats)
    +0x30  per-LOD part tables (0x30-byte nodes)
    +0x40  TEX records (32 bytes each), +0x44 count
    +0x50  SRF records (surfaces/materials, 288 bytes each), +0x54 count
    +0x60  draw packets (32 bytes each), +0x64 count
    +0x70  ? (offset, count)

  TEX   "TEX\\0", +0x04 name offset (the .nto file's name), +0x1C width, +0x1E height
  SRF   "SRF\\0", +0x04 triangles, +0x08 strips, +0x0C name offset, +0x18 flags (bit 29: never
        drawn), +0x1C texture mode, +0x2C texture index, +0x3C second texture index,
        +0x60 GS register packet (A+D pairs: TEX0, ALPHA, TEST...)
  draw packet  [0] size of the vertex block, [1] LOD, [2] surface, [3] part, [4] vertex block
        offset, [5] triangles, [6] strips

  vertex block: VIF codes (from +12, after the DMA tag); each batch of vertices is a run of
  UNPACKs closed by MSCNT:
    V4-32 at addr 0    GIF tag (NLOOP = vertex count, PRIM)
    V3-32 at addr 1    positions               V3-32 at addr 2    normals (float)
    V4-16 at addr 2    normals (x 1/4096)      V2-16              texture coords (x 1/4096)
    V4-16 at addr 3    two pairs of texture coords, on two-texture surfaces (SRF texture mode
                       2): the first for the texture, the second for the overlay texture
                       (cracks, scratches...), drawn in a second pass with clamped UVs
    V4-16 at addr 2    the same two pairs, in map terrain, which has no normals (told apart
                       from normals by their length)
    V4-8               vertex colours (0x80 = 1.0)
    V4-32 at addr > 0  skinning: 3 floats "bone index + weight" and the number of bones
  dormin draws each batch as one triangle strip.
"""
import struct
from collections import Counter

import numpy as np

from xff import Xff, XffError


class NmoError(ValueError):
    pass


def _cstr(sec, off):
    if not 0 <= off < len(sec):
        return ""
    end = sec.find(b"\0", off)
    if end < 0:
        end = len(sec)
    return sec[off:end].decode("ascii", "replace")


class Batch:
    __slots__ = ("pos", "nrm", "uv", "uv2", "col", "skin", "prim", "nloop")

    def __init__(self):
        self.pos = self.nrm = self.uv = self.uv2 = self.col = self.skin = None
        self.prim = None
        self.nloop = None


class Surface:
    def __init__(self, index, rec, sec):
        self.index = index
        self.raw = rec
        self.tricount, self.stripcount, nameoff = struct.unpack_from("<3I", rec, 4)
        self.name = _cstr(sec, nameoff)
        self.flags, self.texmode = struct.unpack_from("<II", rec, 0x18)
        self.tex = struct.unpack_from("<i", rec, 0x2C)[0]
        self.tex2 = struct.unpack_from("<i", rec, 0x3C)[0]
        self.gs = {}
        for i in range(0x60, min(len(rec), 0xC0), 16):
            value, reg = struct.unpack_from("<QQ", rec, i)
            reg &= 0xFF
            if reg in (0x06, 0x07, 0x08, 0x09, 0x14, 0x42, 0x43, 0x47, 0x48) and reg not in self.gs:
                self.gs[reg] = value

    @property
    def hidden(self):
        return bool(self.flags & (1 << 29))

    @property
    def blend(self):
        """None (normal), "add" or "sub": how the surface is blended onto what is behind it.

        Every surface has alpha blending on, with the GS's usual (Cs - Cd) * As + Cd (ALPHA = 0x44),
        so whether it actually shows through depends on its texture's alpha (see
        nto.Texture.alpha_kind). Only the additive / subtractive setups are special."""
        alpha = self.gs.get(0x42, self.gs.get(0x43))
        if alpha is None:
            return None
        a, b, d = alpha & 3, (alpha >> 2) & 3, (alpha >> 6) & 3
        if (a, b, d) == (0, 2, 1):
            return "add"
        if (a, b, d) in ((2, 0, 1), (1, 0, 1)):
            return "sub"
        return None

    @property
    def alpha_test(self):
        test = self.gs.get(0x47, self.gs.get(0x48))
        return bool(test and test & 1)


class Model:
    def __init__(self, name):
        self.name = name
        self.textures = []     # [(name, w, h)]
        self.surfaces = []
        self.meshes = []       # [dict(surface, lod, part, pos, nrm, uv, col, skin, tris)]
        self.flags = 0
        self.lod_count = 0
        self.bounds = None
        self.stats = Counter()
        self.warnings = []

    def lods(self):
        return sorted({m["lod"] for m in self.meshes})


# VIF ------------------------------------------------------------------------------------------

_VN_VL_BITS = {0: 32, 1: 16, 2: 8, 3: 5}


def _unpack_size(cmd, num):
    vn, vl = (cmd >> 2) & 3, cmd & 3
    if vl == 3:
        return num * 2                     # V4-5: 16 bits per element
    bits = num * (vn + 1) * _VN_VL_BITS[vl]
    return ((bits + 31) // 32) * 4


def parse_vertex_block(sec, off, size, stats):
    """Batches of one draw packet's vertex block."""
    batches = []
    cur = Batch()
    end = off + size
    if end > len(sec):
        raise NmoError("vertex block runs past the section")
    pos = off + 12

    def close():
        nonlocal cur
        if cur.pos is not None:
            batches.append(cur)
        cur = Batch()

    while pos + 4 <= end:
        imm, num, cmd = struct.unpack_from("<HBB", sec, pos)
        pos += 4
        c = cmd & 0x7F
        if c >= 0x60:                      # UNPACK
            n = num or 256
            nbytes = _unpack_size(c, n)
            if pos + nbytes > end:
                raise NmoError(f"UNPACK {c:#x} runs past the vertex block")
            addr = imm & 0x3FF
            usn = bool(imm & 0x4000)
            vn, vl = (c >> 2) & 3, c & 3
            key = (c & 0x6F, addr)
            if key == (0x6C, 0):           # V4-32 at 0: GIF tag(s)
                t = np.frombuffer(sec, "<u8", 2 * n, pos)
                tag = int(t[0])
                cur.nloop = tag & 0x7FFF
                if (tag >> 46) & 1:
                    cur.prim = (tag >> 47) & 0x7FF
                stats["giftag"] += 1
            elif (vn, vl) == (2, 0) and addr == 1:          # V3-32 positions
                if cur.pos is not None:
                    close()
                cur.pos = np.frombuffer(sec, "<f4", 3 * n, pos).reshape(n, 3).astype(np.float64)
            elif (vn, vl) == (2, 0) and addr == 2:          # V3-32 normals
                cur.nrm = np.frombuffer(sec, "<f4", 3 * n, pos).reshape(n, 3).astype(np.float64)
            elif (vn, vl) == (3, 1) and addr == 3:          # V4-16 two texture coords
                v = np.frombuffer(sec, "<u2" if usn else "<i2", 4 * n, pos).reshape(n, 4)
                cur.uv = v[:, :2].astype(np.float64) / 4096.0
                cur.uv2 = v[:, 2:].astype(np.float64) / 4096.0
            elif (vn, vl) == (3, 1) and addr == 2:          # V4-16: normals, or two UV pairs
                v = np.frombuffer(sec, "<u2" if usn else "<i2", 4 * n, pos).reshape(n, 4)
                v = v.astype(np.float64) / 4096.0
                if is_normals(v[:, :3], n):
                    cur.nrm = v[:, :3]
                    stats["nrm16"] += 1
                else:                       # map terrain: no normals, UVs in their place
                    cur.uv, cur.uv2 = v[:, :2], v[:, 2:]
                    stats["uv2_at_2"] += 1
            elif (vn, vl) == (1, 1):                        # V2-16 texture coords
                v = np.frombuffer(sec, "<u2" if usn else "<i2", 2 * n, pos).reshape(n, 2)
                cur.uv = v.astype(np.float64) / 4096.0
            elif (vn, vl) == (3, 2):                        # V4-8 colours
                cur.col = np.frombuffer(sec, np.uint8, 4 * n, pos).reshape(n, 4).copy()
            elif (vn, vl) == (3, 0) and addr != 0:          # V4-32 skinning
                f = np.frombuffer(sec, "<f4", 4 * n, pos).reshape(n, 4)
                cnt = np.frombuffer(sec, "<i4", 4 * n, pos).reshape(n, 4)[:, 3]
                cur.skin = (f[:, :3].astype(np.float64), cnt.copy())
            else:
                stats[f"unpack_{c:02x}@{addr}"] += 1
            pos += nbytes
            continue
        if c == 0x00:                      # NOP
            continue
        if c in (0x01, 0x02, 0x03, 0x04, 0x06, 0x07, 0x10, 0x11, 0x13):
            continue
        if c == 0x05:                      # STMOD
            continue
        if c in (0x14, 0x15, 0x17):        # MSCAL, MSCALF, MSCNT: the batch is kicked
            close()
            continue
        if c == 0x20:                      # STMASK
            pos += 4
            continue
        if c in (0x30, 0x31):              # STROW, STCOL
            pos += 16
            continue
        if c == 0x4A:                      # MPG
            pos += (num or 256) * 8
            continue
        if c in (0x50, 0x51):              # DIRECT, DIRECTHL
            pos += (imm or 65536) * 16
            continue
        stats[f"vif_{c:02x}"] += 1
        raise NmoError(f"unknown VIF code {cmd:#04x} at {pos - 4:#x}")
    close()
    return batches


def is_normals(v, n):
    """Map chunks put other vectors (lengths up to ~8: wind sway, caustics...) where characters
    keep their normals; only unit vectors are taken as normals."""
    if v is None or len(v) != n:
        return False
    length = np.linalg.norm(v, axis=1)
    return bool(((length > 0.8) & (length < 1.2)).mean() > 0.9)


# triangles ------------------------------------------------------------------------------------

def strip_triangles(n, base=0):
    """Triangle strip of n vertices -> (n-2, 3) indices with alternating winding."""
    if n < 3:
        return np.zeros((0, 3), np.int64)
    i = np.arange(n - 2)
    a = np.where(i % 2 == 0, i, i + 1)
    b = np.where(i % 2 == 0, i + 1, i)
    return np.stack([a, b, i + 2], axis=1) + base


def fan_triangles(n, base=0):
    if n < 3:
        return np.zeros((0, 3), np.int64)
    i = np.arange(1, n - 1)
    return np.stack([np.zeros_like(i), i, i + 1], axis=1) + base


def list_triangles(n, base=0):
    m = n // 3
    return np.arange(3 * m).reshape(m, 3) + base


def drop_degenerate(tris, pos):
    if not len(tris):
        return tris
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    same = (a == b) | (b == c) | (a == c)
    pa, pb, pc = pos[a], pos[b], pos[c]
    area = np.linalg.norm(np.cross(pb - pa, pc - pa), axis=1)
    scale = max(1e-12, float(np.abs(pos).max()) if len(pos) else 1.0)
    return tris[~same & (area > 1e-10 * scale * scale)]


def orient_by_normals(tris, pos, nrm):
    """Flip triangles whose face normal points away from their vertex normals."""
    if nrm is None or not len(tris):
        return tris
    pa, pb, pc = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(pb - pa, pc - pa)
    vn = nrm[tris[:, 0]] + nrm[tris[:, 1]] + nrm[tris[:, 2]]
    flip = np.einsum("ij,ij->i", fn, vn) < 0
    out = tris.copy()
    out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def orient_meshes(meshes, inward=False):
    """Make the winding of triangles without vertex normals consistent, and pick their facing.

    The game draws everything double-sided, and every strip starts with an arbitrary winding, so
    the triangles of normal-less geometry (most map terrain, the sky) face up or down at random.
    Triangles that have vertex normals are already oriented by them; from there, and across shared
    edges (vertices welded by position), each neighbour gets the winding that agrees with it. A
    group of connected triangles that touches no normals is turned to face outwards when it is
    closed, and upwards (+Y) when it is an open sheet such as terrain; `inward` reverses that, for
    sky domes seen from inside. Sets mesh["oriented"] to True where vertex normals decided."""
    todo = [mh for mh in meshes if len(mh["tris"])]
    for mh in todo:
        mh["oriented"] = mh["nrm"] is not None
    if all(mh["oriented"] for mh in todo):
        return
    offs = np.cumsum([0] + [len(mh["pos"]) for mh in todo])
    P = np.vstack([mh["pos"] for mh in todo])
    T = np.vstack([mh["tris"] + o for mh, o in zip(todo, offs)])
    fixed = np.concatenate([np.full(len(mh["tris"]), mh["oriented"]) for mh in todo])
    scale = max(1e-6, float(np.ptp(P, axis=0).max()))
    _, W = np.unique(np.round(P / (scale * 1e-5)).astype(np.int64), axis=0, return_inverse=True)
    W = W.reshape(-1)[T]
    nt = len(T)
    # directed edges -> neighbours through each undirected edge
    u = W[:, [0, 1, 2]].reshape(-1)
    v = W[:, [1, 2, 0]].reshape(-1)
    tri = np.repeat(np.arange(nt), 3)
    fwd = u < v
    key = np.where(fwd, u, v) * (int(W.max()) + 1) + np.where(fwd, v, u)
    order = np.argsort(key, kind="stable")
    key, tri, fwd = key[order], tri[order], fwd[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    adj = [[] for _ in range(nt)]
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        a, fa = int(tri[s]), bool(fwd[s])
        for j in range(s + 1, e):
            b, fb = int(tri[j]), bool(fwd[j])
            if a != b:
                adj[a].append((b, fa == fb))
                adj[b].append((a, fa == fb))
    flip = np.full(nt, -1, np.int8)
    flip[fixed] = 0

    def spread(seeds):
        comp = list(seeds)
        stack = list(seeds)
        while stack:
            a = stack.pop()
            for b, same in adj[a]:
                if flip[b] < 0:
                    flip[b] = flip[a] ^ same
                    stack.append(b)
                    comp.append(b)
        return comp

    spread(np.flatnonzero(fixed).tolist())
    boundary = np.zeros(nt, bool)
    single = ends - starts == 1
    boundary[tri[starts[single]]] = True
    for t0 in range(nt):
        if flip[t0] >= 0:
            continue
        flip[t0] = 0
        comp = np.array(spread([t0]))
        t = T[comp].copy()
        f = flip[comp] == 1
        t[f, 1], t[f, 2] = T[comp][f, 2], T[comp][f, 1]
        pa, pb, pc = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
        n = np.cross(pb - pa, pc - pa)
        area = np.linalg.norm(n, axis=1).sum()
        if area <= 0:
            continue
        closed = boundary[comp].mean() < 0.05
        if closed:
            c = (pa + pb + pc) / 3
            score = np.einsum("ij,ij->", c - c.mean(axis=0), n)
        else:
            score = n[:, 1].sum()
            if abs(score) < 0.2 * area:       # a wall rather than a floor: face out
                c = (pa + pb + pc) / 3
                score = np.einsum("ij,ij->", c - P.mean(axis=0), n)
        if (score < 0) != inward:
            flip[comp] ^= 1
    i0 = 0
    for mh in todo:
        cnt = len(mh["tris"])
        i0 += cnt
        if mh["oriented"]:
            continue
        f = flip[i0 - cnt:i0] == 1
        t = mh["tris"].copy()
        t[f, 1], t[f, 2] = mh["tris"][f, 2], mh["tris"][f, 1]
        mh["tris"] = t


# model ----------------------------------------------------------------------------------------

def parse_nmo(data, name=""):
    try:
        x = Xff(data)
    except XffError as e:
        raise NmoError(str(e))
    sec, entry = x.payload()
    if sec[entry:entry + 4] != b"NMO\0":
        raise NmoError("no NMO signature at the XFF entry point")
    h = sec[entry:]
    m = Model(name)
    m.flags, m.lod_count = struct.unpack_from("<II", h, 0x18)
    m.bounds = struct.unpack_from("<4f", h, 0x20)
    tables = [struct.unpack_from("<II", h, 0x30 + 16 * i) for i in range(5)]
    (tex_off, ntex), (srf_off, nsrf), (pk_off, npk) = tables[1], tables[2], tables[3]
    if ntex > 4096 or nsrf > 4096 or npk > 100000:
        raise NmoError("implausible NMO table sizes")

    for i in range(ntex):
        o = tex_off + 32 * i
        if sec[o:o + 4] != b"TEX\0":
            raise NmoError(f"TEX record {i} has no signature")
        nameoff = struct.unpack_from("<I", sec, o + 4)[0]
        w, hh = struct.unpack_from("<HH", sec, o + 28)
        m.textures.append((_cstr(sec, nameoff), w, hh))
    for i in range(nsrf):
        o = srf_off + 288 * i
        if sec[o:o + 4] != b"SRF\0":
            raise NmoError(f"SRF record {i} has no signature")
        m.surfaces.append(Surface(i, sec[o:o + 288], sec))

    for i in range(npk):
        o = pk_off + 32 * i
        size, lod, surf, part, voff, tri, strip, _x = struct.unpack_from("<IIIiIIII", sec, o)
        if surf >= max(1, nsrf):
            m.warnings.append(f"packet {i}: surface {surf} out of range")
            continue
        try:
            batches = parse_vertex_block(sec, voff, size, m.stats)
        except (NmoError, struct.error, ValueError) as e:
            m.warnings.append(f"packet {i}: {e}")
            continue
        m.stats["packets"] += 1
        m.stats["batches"] += len(batches)
        m.stats["strips_declared"] += strip
        m.stats["tris_declared"] += tri
        P, N, U, U2, C, S, T = [], [], [], [], [], [], []
        base = 0
        strip_tris = 0
        for b in batches:
            n = len(b.pos)
            P.append(b.pos)
            N.append(b.nrm if is_normals(b.nrm, n) else np.full((n, 3), np.nan))
            U.append(b.uv if b.uv is not None and len(b.uv) == n else np.zeros((n, 2)))
            U2.append(b.uv2 if b.uv2 is not None and len(b.uv2) == n else None)
            C.append(b.col if b.col is not None and len(b.col) == n else np.full((n, 4), 0x80, np.uint8))
            if b.skin is not None and len(b.skin[0]) == n:
                S.append(b.skin)
            prim = (b.prim or 4) & 7
            if prim == 3:
                t = list_triangles(n, base)
            elif prim == 5:
                t = fan_triangles(n, base)
            else:
                t = strip_triangles(n, base)
                strip_tris += max(0, n - 2)
            T.append(t)
            base += n
        if not P:
            continue
        pos = np.vstack(P)
        nrm = np.vstack(N)
        has_nrm = not np.isnan(nrm).any()
        tris = np.vstack(T) if T else np.zeros((0, 3), np.int64)
        m.stats["tris_strip_total"] += strip_tris
        tris = drop_degenerate(tris, pos)
        if has_nrm:
            tris = orient_by_normals(tris, pos, nrm)
        skin = None
        if len(S) == len(batches):
            skin = (np.vstack([s[0] for s in S]), np.concatenate([s[1] for s in S]))
        m.meshes.append(dict(surface=surf, lod=lod, part=part, pos=pos,
                             nrm=nrm if has_nrm else None, uv=np.vstack(U),
                             uv2=np.vstack(U2) if all(u is not None for u in U2) else None,
                             col=np.vstack(C), skin=skin, tris=tris, packet=i))
    inward = name.lower().startswith("sky")
    for lod in {mh["lod"] for mh in m.meshes}:
        orient_meshes([mh for mh in m.meshes if mh["lod"] == lod], inward)
    if npk and not m.meshes:
        raise NmoError("no geometry could be read: " + "; ".join(m.warnings[:3]))
    return m

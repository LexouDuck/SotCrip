"""
ANB animations (the payload of a .anb XFF file): per-bone rotation tracks for a skeleton.

As dormin's anb.ml reads them, offsets from the start of the XFF data section:
  header (at the XFF entry offset)
    +0x00  version: 9, 10, 11 or 12 (dormin knew 12)
    +0x04  frame count (low 16 bits); flags in the high 16 bits, the lowest 4 bits of which say
           how the root track is stored
    +0x08  offset of one byte per bone: how its track is packed
    +0x0C  root track: where the skeleton's root is (the model's origin is at its feet); per
           the decompiled MANAGER.XFF (func_00031DB8, behind GetMotionRootIntFrame):
             kind 0  one position (3 floats)
             kind 2  three (base, scale) float pairs and a pointer to 3 s16 per frame:
                     position = value * scale / 32767 + base
             else    a position (3 floats) per frame
           These pointers are often 0 in the file: their relocation points them at the start of
           the data section, so 0 is a valid offset (true of every clip of the sample).
    +0x10  offset of one u32 per bone: where its track's header is
    +0x14  bone count
    +0x18  count and offset of 16-byte records (flags, translation, rotation and scale offsets),
           apparently the skeleton's helper points (OptBones); not read
  track packing (per bone)
    0          one constant quaternion (i, j, k, s floats)
    3, 4, 5, 6 a u32 per frame: three 9-bit components (signed, / 256, then x scale + bias from 3
               float pairs in the track header) and the sign of the fourth (i, j, k, s
               respectively), which is rebuilt as sqrt(1 - others^2); frames at header +0x20
    12         three s16 per frame (/ 32768, x scale + bias), the fourth (s) rebuilt, its sign in
               bit 0 of the first; frames at header +0x18
    13         one s16 angle per frame (/ 32768 x scale + bias) about a fixed axis (x, y, z at
               header +8); frames at header +0x14

The quaternions are in the skeleton's (inverted) convention; `Clip.rotations` holds them converted,
as (x, y, z, w), like skb.Bone.rot.
"""
import struct

import numpy as np

from xff import Xff, XffError


class AnbError(ValueError):
    pass


class Clip:
    def __init__(self, name, rotations, kinds, root=None):
        self.name = name
        self.rotations = rotations      # (frames, bones, 4) local rotations
        self.kinds = kinds              # packing per bone
        self.root = root                # (frames, 3) positions of the root bone(s), or None

    @property
    def frames(self):
        return self.rotations.shape[0]

    @property
    def bones(self):
        return self.rotations.shape[1]


def _f32(sec, off, n):
    if off < 0 or off + 4 * n > len(sec):
        raise AnbError("track header runs past the end of the file")
    return np.array(struct.unpack_from(f"<{n}f", sec, off))


def _rebuild(a, b, c):
    m = 1.0 - (a * a + b * b + c * c)
    return np.sqrt(np.clip(m, 0.0, None))


def _track(kind, sec, off, frames):
    if kind == 0:
        q = _f32(sec, off, 4)
        return np.tile(q, (frames, 1))
    if kind in (3, 4, 5, 6):
        fl = _f32(sec, off, 8)
        data = struct.unpack_from("<I", sec, off + 32)[0]
        if data + 4 * frames > len(sec):
            raise AnbError("frames run past the end of the file")
        w = np.frombuffer(sec, "<u4", frames, data).astype(np.int64)

        def comp(shift, n):
            v = (w >> shift) & 511
            v = v - ((v & 256) << 1)
            return v / 256.0 * fl[2 * n + 1] + fl[2 * n]

        if kind == 3:
            j, k, s = comp(18, 0), comp(9, 1), comp(0, 2)
            i = _rebuild(j, k, s) * np.where((w >> 31) & 1, -1.0, 1.0)
        elif kind == 4:
            i, k, s = comp(23, 0), comp(9, 1), comp(0, 2)
            j = _rebuild(i, k, s) * np.where((w >> 22) & 1, -1.0, 1.0)
        elif kind == 5:
            i, j, s = comp(23, 0), comp(14, 1), comp(0, 2)
            k = _rebuild(i, j, s) * np.where((w >> 13) & 1, -1.0, 1.0)
        else:
            i, j, k = comp(23, 0), comp(14, 1), comp(5, 2)
            s = _rebuild(i, j, k) * np.where((w >> 4) & 1, -1.0, 1.0)
        return np.stack([i, j, k, s], axis=1)
    if kind == 12:
        fl = _f32(sec, off, 6)
        data = struct.unpack_from("<I", sec, off + 24)[0]
        if data + 6 * frames > len(sec):
            raise AnbError("frames run past the end of the file")
        v = np.frombuffer(sec, "<i2", 3 * frames, data).reshape(frames, 3).astype(np.float64)
        sign = np.where(v[:, 0].astype(np.int64) & 1, -1.0, 1.0)
        i, j, k = (v[:, n] / 32768.0 * fl[2 * n + 1] + fl[2 * n] for n in range(3))
        return np.stack([i, j, k, _rebuild(i, j, k) * sign], axis=1)
    if kind == 13:
        bias, scale, x, y, z = _f32(sec, off, 5)
        data = struct.unpack_from("<I", sec, off + 20)[0]
        if data + 2 * frames > len(sec):
            raise AnbError("frames run past the end of the file")
        phi = np.frombuffer(sec, "<i2", frames, data) / 32768.0 * scale + bias
        axis = np.array([x, y, z])
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            raise AnbError("zero rotation axis")
        axis = axis / norm
        h = phi / 2.0
        return np.concatenate([np.sin(h)[:, None] * axis, np.cos(h)[:, None]], axis=1)
    raise AnbError(f"unknown track packing {kind}")


def _root_track(sec, off, kind, frames):
    if kind == 0:
        return np.tile(_f32(sec, off, 3), (frames, 1))
    if kind == 2:
        fl = _f32(sec, off, 6)
        keys = struct.unpack_from("<I", sec, off + 24)[0]
        if keys + 6 * frames > len(sec):
            raise AnbError("root keys run past the end of the file")
        v = np.frombuffer(sec, "<i2", 3 * frames, keys).reshape(frames, 3).astype(np.float64)
        return v * fl[1::2] / 32767.0 + fl[0::2]
    return np.frombuffer(sec, "<f4", 3 * frames, off).reshape(frames, 3).astype(np.float64) \
        if off + 12 * frames <= len(sec) else _f32(sec, off, 3 * frames)


def parse_anb(data, name=""):
    try:
        sec, entry = Xff(data).payload()
    except XffError as e:
        raise AnbError(str(e))
    if entry + 24 > len(sec) or struct.unpack_from("<I", sec, entry)[0] not in (9, 10, 11, 12):
        raise AnbError("no ANB signature")
    frames, flags = struct.unpack_from("<HH", sec, entry + 4)
    kinds_off, root_off = struct.unpack_from("<II", sec, entry + 8)
    tracks_off, bones = struct.unpack_from("<II", sec, entry + 16)
    if not frames or not 0 < bones < 1024 or kinds_off + bones > len(sec) or tracks_off + 4 * bones > len(sec):
        raise AnbError("bad ANB header")
    kinds = list(sec[kinds_off:kinds_off + bones])
    offs = struct.unpack_from(f"<{bones}I", sec, tracks_off)
    rot = np.empty((frames, bones, 4))
    for b, (kind, off) in enumerate(zip(kinds, offs)):
        rot[:, b] = _track(kind, sec, off, frames)
    norm = np.linalg.norm(rot, axis=2, keepdims=True)
    rot = np.where(norm > 1e-9, rot / np.where(norm > 1e-9, norm, 1.0), [0.0, 0.0, 0.0, 1.0])
    rot *= [-1.0, -1.0, -1.0, 1.0]          # to the usual convention, as in skb
    try:
        root = _root_track(sec, root_off, flags & 0xF, frames)
    except (AnbError, struct.error):
        root = None
    return Clip(name, rot, kinds, root)

"""
SKB skeletons (the payload of a .skb XFF file).

  header (at the XFF entry offset)
    +0x00  1 (signature)          +0x04  bone count        +0x08  bone records offset
    +0x0C  bone names offset      +0x14  3 floats, 1.0     +0x20  "OptBone" count
    +0x24  OptBone records offset +0x28  OptBone names offset
  bone record (64 bytes; the layout dormin's skb.ml reads)
    +0x00  name offset (from the names table), -1, -1
    +0x0C  0
    +0x10  translation from the parent (x, y, z), 1.0
    +0x20  rotation quaternion (i, j, k, s)
    +0x30  first child, next sibling, parent (-1: none)
  OptBones are extra helper points (IK targets, weapon and camera anchors) in records of the same
  size; they take no part in skinning, and where they attach is not worked out (their parent
  field is always 0), so they are read but not exported.

Rotations are stored as the inverse of the usual (dormin's Qtr.apply rotates by the conjugate):
`Bone.rot` holds them converted to the usual convention, as (x, y, z, w), and the bind pose is
parent * local, as in dormin's skin.c.
"""
import struct

import numpy as np

from xff import Xff, XffError


class SkbError(ValueError):
    pass


def qmul(a, b):
    """Hamilton product of (x, y, z, w) quaternions (arrays of shape (..., 4))."""
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qrot(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4)."""
    q = np.asarray(q, float)
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qnormalize(q):
    q = np.asarray(q, float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.where(n > 1e-12, n, 1.0), np.array([0.0, 0.0, 0.0, 1.0]))


def qmatrix(q, t):
    """4x4 matrix of rotation q (x, y, z, w) then translation t."""
    x, y, z, w = q
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = t
    return m


def bone_order(parents):
    """Bone indices with every parent before its children (parents may come later in the file,
    as in dormin_A.skb). Raises SkbError on a loop or an out-of-range parent."""
    n = len(parents)
    order, state = [], [0] * n

    def visit(i):
        if state[i] == 2:
            return
        if state[i] == 1:
            raise SkbError("the bone hierarchy has a loop")
        state[i] = 1
        p = parents[i]
        if p >= n or p < -1:
            raise SkbError("a bone's parent is out of range")
        if p >= 0:
            visit(p)
        state[i] = 2
        order.append(i)

    for i in range(n):
        visit(i)
    return order


class Bone:
    __slots__ = ("index", "name", "parent", "pos", "rot", "helper")

    def __init__(self, index, name, parent, pos, rot, helper=False):
        self.index, self.name, self.parent, self.pos, self.rot, self.helper = \
            index, name, parent, pos, rot, helper


class Skeleton:
    def __init__(self, name, bones, helpers):
        self.name = name
        self.bones = bones          # skinning bones, in file order (a parent can come later)
        self.helpers = helpers      # OptBones
        self._world()

    def _world(self):
        n = len(self.bones)
        self.order = bone_order([b.parent for b in self.bones])
        self.world_pos = np.zeros((n, 3))
        self.world_rot = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
        for i in self.order:
            b = self.bones[i]
            if b.parent >= 0:
                pq, pp = self.world_rot[b.parent], self.world_pos[b.parent]
                self.world_pos[i] = pp + qrot(pq, b.pos)
                self.world_rot[i] = qnormalize(qmul(pq, b.rot))
            else:
                self.world_pos[i] = b.pos
                self.world_rot[i] = b.rot

    def pose(self, local_rots):
        """World (pos, rot) of every bone for local rotations (n, 4) (translations stay)."""
        n = len(self.bones)
        pos = np.zeros((n, 3))
        rot = np.zeros((n, 4))
        for i in self.order:
            b = self.bones[i]
            if b.parent >= 0:
                pos[i] = pos[b.parent] + qrot(rot[b.parent], b.pos)
                rot[i] = qmul(rot[b.parent], local_rots[i])
            else:
                pos[i] = b.pos
                rot[i] = local_rots[i]
        return pos, rot


def _bones(sec, off, count, names, helper, first_index=0):
    out = []
    for i in range(count):
        o = off + 64 * i
        if o + 64 > len(sec):
            raise SkbError("bone records run past the end of the file")
        name_off = struct.unpack_from("<I", sec, o)[0]
        p = names + name_off
        end = sec.find(b"\0", p)
        name = sec[p:end].decode("ascii", "replace") if 0 <= p < len(sec) and end >= 0 else f"bone{i}"
        pos = np.array(struct.unpack_from("<3f", sec, o + 0x10))
        q = np.array(struct.unpack_from("<4f", sec, o + 0x20))
        rot = qnormalize(q * [-1.0, -1.0, -1.0, 1.0])
        parent = struct.unpack_from("<i", sec, o + 0x38)[0]
        out.append(Bone(first_index + i, name or f"bone{i}", parent, pos, rot, helper))
    return out


def parse_skb(data, name=""):
    try:
        sec, entry = Xff(data).payload()
    except XffError as e:
        raise SkbError(str(e))
    if entry + 0x2C > len(sec) or struct.unpack_from("<I", sec, entry)[0] != 1:
        raise SkbError("no SKB signature")
    count, boff, noff = struct.unpack_from("<3I", sec, entry + 4)
    hcount, hoff, hnoff = struct.unpack_from("<3I", sec, entry + 0x20)
    if count > 1023 or hcount > 1023:
        raise SkbError("implausible bone count")
    bones = _bones(sec, boff, count, noff, False)
    helpers = _bones(sec, hoff, hcount, hnoff, True) if hcount and hoff else []
    return Skeleton(name, bones, helpers)

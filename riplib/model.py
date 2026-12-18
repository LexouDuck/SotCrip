"""
The model every *rip script builds before writing files: a small scene graph modelled on
glTF 2.0 (nodes, meshes, skins, materials, animations), in output space: Y up, metres,
right-handed, models facing +Z. riplib/export.py writes it as .gltf, .glb, .dae, .obj (and,
through Blender, .blend), so the conversion code is the same for every game.

    m = Model("Squall", source="Final Fantasy VIII (PS1)", generator="ff8rip")
    img = Image("Squall_tex00", rgba)                        # (H, W, 4) uint8
    mat = m.add_material(Material("mat00", texture=Texture(img)))
    skin = m.add_skeleton(names, parents, t, r)             # joints under m.root
    m.add_mesh(Mesh("body", [Primitive(mat, pos, tris, nrm=nrm, uv=uv, joint=bones)]), skin=skin)
    m.animations.append(Animation("idle", [Channel(node, "rotation", times, quats)], fps=15))

Conventions: quaternions are (x, y, z, w); UVs have v running down (glTF); vertex colours
are 0..1 floats and multiply the texture (as on the PS1/PS2/DS: 0.5 = half as bright);
times are in seconds. Nothing here knows about a particular game.
"""
import hashlib
import math

import numpy as np

WRAPS = ("repeat", "clamp", "mirror")
FILTERS = ("nearest", "linear")
ALPHA_MODES = ("OPAQUE", "MASK", "BLEND")
NODE_PATHS = ("translation", "rotation", "scale", "weights")
MATERIAL_PATHS = ("uv_offset", "uv_scale", "uv_rotation", "color")


# --------------------------------------------------------------------------- maths

def quat_to_matrix(q):
    """(x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(m):
    """3x3 rotation matrix -> (x, y, z, w)."""
    m = np.asarray(m, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def trs_matrix(t=None, r=None, s=None):
    """4x4 matrix of a translation, rotation (x, y, z, w) and scale."""
    m = np.eye(4)
    if r is not None:
        m[:3, :3] = quat_to_matrix(r)
    if s is not None:
        m[:3, :3] = m[:3, :3] * np.asarray(s, float)[None, :]
    if t is not None:
        m[:3, 3] = t
    return m


def continuous_quats(q):
    """(K, 4) quaternions with each key on the same side as the one before it, so
    interpolation takes the short way round."""
    q = np.array(q, float)
    for k in range(1, len(q)):
        if np.dot(q[k], q[k - 1]) < 0:
            q[k] = -q[k]
    return q


def smooth_normals(pos, tris, keys=None):
    """Area-weighted vertex normals. keys (N,) groups vertices that share a normal (same
    place, different UVs)."""
    pos = np.asarray(pos, float)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    acc = np.zeros_like(pos)
    for k in range(3):
        np.add.at(acc, tris[:, k], fn)
    if keys is not None:
        _u, inv = np.unique(np.asarray(keys), return_inverse=True)
        g = np.zeros((inv.max() + 1 if len(inv) else 0, 3))
        np.add.at(g, inv, acc)
        acc = g[inv]
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.where(ln > 1e-12, acc / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0])).astype(np.float32)


def face_normals(pos, tris):
    """Per-corner flat normals: (T*3, 3) for the corners of tris in order."""
    pos = np.asarray(pos, float)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
    return np.repeat(n, 3, axis=0)


# --------------------------------------------------------------------------- pictures

class Image:
    """A picture written as <name>.png next to the model files (never embedded unless the
    writer is asked to)."""

    def __init__(self, name, rgba, file=None):
        self.name = name
        self.rgba = np.ascontiguousarray(rgba, np.uint8)
        if self.rgba.ndim != 3 or self.rgba.shape[2] != 4:
            raise ValueError(f"image {name}: expected (H, W, 4) RGBA, got {self.rgba.shape}")
        self.file = file or name + ".png"
        self._digest = None

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]

    @property
    def has_alpha(self):
        return bool((self.rgba[..., 3] < 255).any())

    def digest(self):
        if self._digest is None:
            self._digest = hashlib.sha1(self.rgba.tobytes() + str(self.rgba.shape).encode()).hexdigest()
        return self._digest


class Texture:
    """A picture as a material uses it: UV set, wrapping, filtering, and an optional UV
    transform (offset, scale, rotation in radians; KHR_texture_transform), at rest."""

    def __init__(self, image, texcoord=0, wrap=("repeat", "repeat"), filter="nearest",
                 offset=None, scale=None, rotation=None):
        self.image, self.texcoord, self.filter = image, texcoord, filter
        self.wrap = (wrap, wrap) if isinstance(wrap, str) else tuple(wrap)
        self.offset, self.scale, self.rotation = offset, scale, rotation
        assert self.wrap[0] in WRAPS and self.wrap[1] in WRAPS and filter in FILTERS

    @property
    def has_transform(self):
        return self.offset is not None or self.scale is not None or self.rotation is not None

    def transform_uv(self, uv):
        """UVs with the rest transform applied (for formats without texture transforms)."""
        uv = np.asarray(uv, float)
        if not self.has_transform:
            return uv
        s = np.asarray(self.scale if self.scale is not None else (1.0, 1.0), float)
        o = np.asarray(self.offset if self.offset is not None else (0.0, 0.0), float)
        r = float(self.rotation or 0.0)
        c, n = math.cos(r), math.sin(r)
        u, v = uv[:, 0] * s[0], uv[:, 1] * s[1]
        return np.stack([c * u + n * v + o[0], -n * u + c * v + o[1]], axis=1)


class Material:
    """name: written as is. color: base colour factor (RGBA, multiplies the texture and the
    vertex colours). unlit: shown as it is, with no lighting (KHR_materials_unlit; the PS1 and
    DS games draw their models that way). blend: the console's blend mode when not plain
    alpha ("half", "add", "sub", "quarter"...), kept in the material's extras since no format
    has it. overlay: a second texture layered over the first by its alpha (in extras, for the
    .blend step). variants: {variant index: Texture or None} for recolours (Model.variants)."""

    def __init__(self, name, texture=None, color=(1.0, 1.0, 1.0, 1.0), alpha_mode="OPAQUE",
                 alpha_cutoff=0.5, double_sided=False, unlit=True, blend=None, overlay=None,
                 variants=None, extras=None):
        self.name, self.texture = name, texture
        self.color = tuple(float(c) for c in color) + ((1.0,) if len(color) == 3 else ())
        self.alpha_mode, self.alpha_cutoff = alpha_mode, alpha_cutoff
        self.double_sided, self.unlit, self.blend = double_sided, unlit, blend
        self.overlay = overlay
        self.variants = variants or {}
        self.extras = extras or {}
        assert alpha_mode in ALPHA_MODES

    def texture_for(self, variant=None):
        if variant is not None and variant in self.variants:
            return self.variants[variant]
        return self.texture


# --------------------------------------------------------------------------- geometry

class Primitive:
    """Triangles of one material. pos (N, 3); tris (T, 3) indices into pos; nrm (N, 3);
    uv / uv1 (N, 2) for texcoord 0 / 1; col / col1 (N, 3 or 4) vertex colours (COLOR_0 /
    COLOR_1); skinning either joint (N,): one joint per vertex, weight 1, or joints + weights
    (N, 4); targets: [(N, 3)] morph target position offsets; groups (T,): per-triangle index
    into Mesh.group_names, for formats that split objects (OBJ)."""

    def __init__(self, material, pos, tris, nrm=None, uv=None, uv1=None, col=None, col1=None,
                 joint=None, joints=None, weights=None, targets=None, groups=None):
        self.material = material
        self.pos = np.asarray(pos, np.float32).reshape(-1, 3)
        self.tris = np.asarray(tris, np.int64).reshape(-1, 3)
        self.nrm = None if nrm is None else np.asarray(nrm, np.float32).reshape(-1, 3)
        self.uv = None if uv is None else np.asarray(uv, np.float32).reshape(-1, 2)
        self.uv1 = None if uv1 is None else np.asarray(uv1, np.float32).reshape(-1, 2)
        self.col = None if col is None else np.asarray(col, np.float32)
        self.col1 = None if col1 is None else np.asarray(col1, np.float32)
        if joint is not None:
            joints = np.zeros((len(self.pos), 4), np.int64)
            joints[:, 0] = np.asarray(joint).reshape(-1)
            weights = np.zeros((len(self.pos), 4), np.float32)
            weights[:, 0] = 1.0
        self.joints = None if joints is None else np.asarray(joints, np.int64).reshape(-1, 4)
        self.weights = None if weights is None else np.asarray(weights, np.float32).reshape(-1, 4)
        self.targets = [np.asarray(t, np.float32).reshape(-1, 3) for t in (targets or [])]
        self.groups = None if groups is None else np.asarray(groups, np.int64).reshape(-1)

    @property
    def skinned(self):
        return self.joints is not None


class Mesh:
    def __init__(self, name, prims=None, weights=None, group_names=None):
        self.name = name
        self.prims = [p for p in (prims or [])]
        self.weights = weights                  # default morph target weights
        self.group_names = group_names

    @property
    def triangles(self):
        return sum(len(p.tris) for p in self.prims)


class Node:
    """t (3), r (4: x, y, z, w), s (3): the node's rest transform from its parent."""

    def __init__(self, name, parent=-1, t=None, r=None, s=None, mesh=None, skin=None, extras=None):
        self.name, self.parent = name, parent
        self.t = np.zeros(3) if t is None else np.asarray(t, float)
        self.r = np.array([0.0, 0.0, 0.0, 1.0]) if r is None else np.asarray(r, float)
        self.s = np.ones(3) if s is None else np.asarray(s, float)
        self.mesh, self.skin = mesh, skin
        self.extras = extras or {}

    def matrix(self):
        return trs_matrix(self.t, self.r, self.s)


class Skin:
    """joints: node indices. inverse_bind: (J, 4, 4), or None to use the inverse of the
    joints' rest world matrices (the mesh is given in the rest pose)."""

    def __init__(self, name, joints, inverse_bind=None, skeleton=None):
        self.name, self.joints, self.skeleton = name, list(joints), skeleton
        self.inverse_bind = None if inverse_bind is None else np.asarray(inverse_bind, float)


# --------------------------------------------------------------------------- animation

class Channel:
    """One animated value. target: a node index (paths translation, rotation, scale,
    weights) or a Material (paths uv_offset, uv_scale, uv_rotation of its texture, color).
    times (K,) in seconds; values (K, n); interpolation LINEAR or STEP."""

    def __init__(self, target, path, times, values, interpolation="LINEAR"):
        self.target, self.path = target, path
        self.times = np.asarray(times, np.float32).reshape(-1)
        v = np.asarray(values, np.float32)
        self.values = v.reshape(len(self.times), -1) if v.size else v.reshape(0, 1)
        self.interpolation = interpolation
        assert path in (MATERIAL_PATHS if isinstance(target, Material) else NODE_PATHS), path
        assert interpolation in ("LINEAR", "STEP")

    @property
    def on_material(self):
        return isinstance(self.target, Material)


class Animation:
    """A clip. The keys' times say when things happen; fps/frames (written in the extras) say
    that they are frames of the game, played at fps (None: the times are the game's own, in
    seconds; set_fps leaves them alone)."""

    def __init__(self, name, channels=None, fps=None, frames=None, extras=None):
        self.name = name
        self.channels = list(channels or [])
        self.fps, self.frames = fps, frames
        self.extras = extras or {}

    @property
    def duration(self):
        return max((float(c.times[-1]) for c in self.channels if len(c.times)), default=0.0)

    @property
    def is_texture_animation(self):
        """Only animates materials (scrolling textures, flipbooks, colour changes)."""
        return bool(self.channels) and all(c.on_material for c in self.channels)

    def set_fps(self, fps):
        """Play at fps frames per second: the keys' times are scaled by self.fps / fps. Does
        nothing to a clip without fps (its timing isn't in frames)."""
        if not fps or not self.fps or fps == self.fps:
            return
        k = float(self.fps) / float(fps)
        for c in self.channels:
            c.times = (c.times * k).astype(np.float32)      # not in place: channels may share arrays
        self.fps = int(fps) if float(fps).is_integer() else float(fps)


# --------------------------------------------------------------------------- model

class Model:
    """name: the file name base (<name>.gltf...). source: the game, for comments.
    generator: the ripper's name. variants: names of recolours (Material.variants), or
    None. extras: written in the glTF's asset.extras."""

    def __init__(self, name, source="", generator="riplib", extras=None):
        self.name, self.source, self.generator = name, source, generator
        self.nodes = []
        self.materials = []
        self.animations = []
        self.variants = None
        self.extras = extras or {}
        self.root = self.add_node(name)

    # -- building
    def set_fps(self, fps):
        """--fps: play the animations timed in frames (those with an fps) at fps frames per
        second. Those timed in seconds (fps None: millisecond timers...) keep their timing."""
        for a in self.animations:
            a.set_fps(fps)

    def remove_animations(self):
        """--no-anims: no node animations (skeletons, morphs, objects): only what clips do to
        materials (texture animations) stays."""
        for a in self.animations:
            a.channels = [c for c in a.channels if c.on_material]
        self.animations = [a for a in self.animations if a.channels]

    def remove_texture_animations(self):
        """--no-tex-anims: what clips do to materials (scrolling UVs, flipbooks, colour
        changes) goes; the clips left with nothing go too."""
        for a in self.animations:
            a.channels = [c for c in a.channels if not c.on_material]
        self.animations = [a for a in self.animations if a.channels]

    def remove_bones(self):
        """--no-bones: skinned meshes become plain meshes, frozen in the rest pose, and the
        joints go with the animation channels that move them (a joint stays, as a plain
        node, where a mesh or another node hangs from it)."""
        world = self.world_matrices()
        joints = set()
        for i, n in enumerate(self.nodes):
            if n.skin is None:
                continue
            skin = n.skin
            joints.update(skin.joints)
            if n.mesh is not None:
                mats = np.array([world[j] for j in skin.joints]) @ self.inverse_bind(skin)    # (J, 4, 4)
                back = np.linalg.inv(world[i])          # into the (now applying) node's space
                for p in n.mesh.prims:
                    if not p.skinned:
                        continue
                    w = p.weights / np.maximum(p.weights.sum(1, keepdims=True), 1e-9)
                    m = back @ np.einsum("nk,nkab->nab", w, mats[np.clip(p.joints, 0, len(mats) - 1)])
                    lin = m[:, :3, :3]
                    p.pos = (np.einsum("nab,nb->na", lin, p.pos) + m[:, :3, 3]).astype(np.float32)
                    if p.nrm is not None:
                        nrm = np.einsum("nab,nb->na", np.linalg.inv(lin).transpose(0, 2, 1), p.nrm)
                        p.nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)).astype(np.float32)
                    p.targets = [np.einsum("nab,nb->na", lin, t).astype(np.float32) for t in p.targets]
                    p.joints = p.weights = None
            n.skin = None
        for a in self.animations:
            a.channels = [c for c in a.channels if c.on_material or c.target not in joints]
        self.animations = [a for a in self.animations if a.channels]
        # drop the joints from which nothing but joints hang
        keep = [True] * len(self.nodes)
        for i in sorted(range(len(self.nodes)), key=lambda i: -self.depth(i)):
            if i in joints and self.nodes[i].mesh is None and not any(keep[c] for c in self.children(i)):
                keep[i] = False
        self.keep_nodes(keep)

    def keep_nodes(self, keep):
        """Remove the nodes with keep[i] False (none of their children may stay), renumbering
        the others everywhere."""
        new = {}
        for i, k in enumerate(keep):
            if k:
                new[i] = len(new)
        if len(new) == len(self.nodes):
            return
        self.nodes = [n for i, n in enumerate(self.nodes) if keep[i]]
        for n in self.nodes:
            n.parent = new[n.parent] if n.parent >= 0 else -1
        for s in self.skins():
            s.joints = [new[j] for j in s.joints]
            s.skeleton = new.get(s.skeleton) if s.skeleton is not None else None
        for a in self.animations:
            for c in a.channels:
                if not c.on_material:
                    c.target = new[c.target]
        self.root = new.get(self.root, 0)

    def depth(self, i):
        d = 0
        while self.nodes[i].parent >= 0 and d <= len(self.nodes):
            i, d = self.nodes[i].parent, d + 1
        return d

    def add_node(self, name, parent=None, **kw):
        """A node under `parent` (default: the root node; -1: the scene root)."""
        if parent is None:
            parent = self.root if self.nodes else -1
        self.nodes.append(Node(name, parent, **kw))
        return len(self.nodes) - 1

    def add_material(self, mat):
        self.materials.append(mat)
        return mat

    def add_skeleton(self, names, parents, t, r=None, s=None, name=None, inverse_bind=None):
        """Joint nodes (parents: index into names, -1 for a root, any order) under the root
        node; returns their Skin."""
        n = len(names)
        first = len(self.nodes)
        for j in range(n):
            self.nodes.append(Node(names[j], -1, t=t[j], r=None if r is None else r[j],
                                   s=None if s is None else s[j]))
        for j in range(n):
            p = parents[j]
            self.nodes[first + j].parent = first + p if p is not None and 0 <= p < n and p != j else self.root
        return Skin(name or f"{self.name}_skin", range(first, first + n), inverse_bind, self.root)

    def add_mesh(self, mesh, parent=None, skin=None, **kw):
        """A node holding mesh. Skinned meshes go at the scene root (their node's transform
        doesn't apply to them)."""
        if skin is not None and parent is None:
            parent = -1
        return self.add_node(mesh.name, parent, mesh=mesh, skin=skin, **kw)

    # -- reading
    def children(self, i):
        return [k for k, n in enumerate(self.nodes) if n.parent == i]

    def scene_roots(self):
        return [k for k, n in enumerate(self.nodes) if n.parent < 0]

    def world_matrices(self, local=None):
        """4x4 world matrix of every node, from the rest pose (or from local, a list of
        local matrices)."""
        out = [None] * len(self.nodes)

        def get(i, depth=0):
            if out[i] is None:
                if depth > len(self.nodes):
                    raise ValueError(f"{self.name}: node hierarchy loops")
                m = local[i] if local is not None else self.nodes[i].matrix()
                p = self.nodes[i].parent
                out[i] = m if p < 0 else get(p, depth + 1) @ m
            return out[i]

        for i in range(len(self.nodes)):
            get(i)
        return out

    def skins(self):
        out = []
        for n in self.nodes:
            if n.skin is not None and all(n.skin is not s for s in out):
                out.append(n.skin)
        return out

    def inverse_bind(self, skin):
        if skin.inverse_bind is not None:
            return skin.inverse_bind
        world = self.world_matrices()
        return np.array([np.linalg.inv(world[j]) for j in skin.joints])

    def mesh_nodes(self):
        return [i for i, n in enumerate(self.nodes) if n.mesh is not None and n.mesh.prims]

    def prims(self):
        return [p for i in self.mesh_nodes() for p in self.nodes[i].mesh.prims]

    def used_materials(self):
        out = []
        for p in self.prims():
            if all(p.material is not m for m in out):
                out.append(p.material)
        return out

    def images(self, variant=None, all_variants=False):
        """The distinct images the used materials show (overlays included)."""
        out, seen = [], set()
        variants = [None] + list(range(len(self.variants or []))) if all_variants else [variant]
        for m in self.used_materials():
            for v in variants:
                for tex in (m.texture_for(v), m.overlay):
                    if tex is not None and tex.image.file not in seen:
                        seen.add(tex.image.file)
                        out.append(tex.image)
        return out

    def stats(self):
        """Numbers for the log line and manifest: polygons (triangles), vertices,
        textures, bones, animations (skeletal / node ones), texture animations."""
        joints = set()
        for s in self.skins():
            joints.update(s.joints)
        return dict(polygons=sum(len(p.tris) for p in self.prims()),
                    vertices=sum(len(p.pos) for p in self.prims()),
                    textures=len(self.images(all_variants=True)),
                    materials=len(self.used_materials()),
                    bones=len(joints),
                    animations=sum(1 for a in self.animations if a.channels and not a.is_texture_animation),
                    tex_anims=sum(1 for a in self.animations if a.is_texture_animation)
                    + sum(1 for a in self.animations if not a.is_texture_animation
                          and any(c.on_material for c in a.channels)))

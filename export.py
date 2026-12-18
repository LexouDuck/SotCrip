"""
One ripped model (Ripped) as a riplib.model.Model (to_model), which riplib.export writes:
  <name>.gltf + <name>.bin   glTF 2.0, unlit materials, vertex colours
  <name>.dae                 COLLADA 1.4.1
  <name>.obj + <name>.mtl    Wavefront OBJ (vertex colours as 'v x y z r g b')
  <texture>.png              the textures, shared by all three (kept as separate files, as The
                             Models Resource wants)

A model is a Ripped: name, materials {key: dict(name, texture: Texture or None, blend, cutout,
two_sided)} and objects [(object name, [prim])], a prim being dict(material, pos (n,3), nrm (n,3),
uv (n,2), col (n,4) floats 0..1 or None, tris (m,3)), plus, for a rigged model, joints (n,4) and
weights (n,4). A rigged model also has an Armature; the mesh is given in its rest pose.
"""
import os
import re

import numpy as np

from riplib import export as rexport
from riplib import model as rm

GENERATOR = "sotcrip"
BLEND_ALPHA = {"alpha": 1.0, "add": 0.5, "sub": 0.5}


def safe_name(s):
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._")
    return s or "unnamed"


def _qmat3(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Armature:
    """Bones: names, parents (-1 for a root; in any order), and the rest pose as local translation
    (n,3) and rotation quaternions (n,4, x y z w) from the parent."""

    def __init__(self, names, parents, local_pos, local_rot):
        self.names = list(names)
        self.parents = list(parents)
        self.local_pos = np.asarray(local_pos, float)
        self.local_rot = np.asarray(local_rot, float)
        n = len(self.names)
        self.order = []
        done = [False] * n
        while len(self.order) < n:          # parents first (the hierarchy is checked loop-free)
            progress = False
            for i in range(n):
                p = self.parents[i]
                if not done[i] and (p < 0 or done[p]):
                    done[i] = progress = True
                    self.order.append(i)
            if not progress:
                raise ValueError("bone hierarchy has a loop")
        self.world = np.zeros((n, 4, 4))
        for i in self.order:
            p = self.parents[i]
            self.world[i] = self.world[p] @ self.local_matrix(i) if p >= 0 else self.local_matrix(i)
        self.inverse_bind = np.linalg.inv(self.world)

    def local_matrix(self, i):
        m = np.eye(4)
        m[:3, :3] = _qmat3(self.local_rot[i])
        m[:3, 3] = self.local_pos[i]
        return m


FPS = 30            # the game's animation rate


class Animation:
    """One clip: frame times (k,) in seconds, local bone rotations (k, n, 4) and the local
    translations (k, 3) of the bones it moves, {bone index: track} (the others keep the rest
    pose's); fps: the frame rate the times count in (None: they are in seconds)."""

    def __init__(self, name, times, rotations, translations=None, fps=None):
        self.name, self.times, self.rotations = name, times, rotations
        self.translations = translations or {}
        self.fps = fps


class Ripped:
    def __init__(self, name, materials, objects, comment="", armature=None, animations=()):
        self.name, self.materials, self.objects, self.comment = name, materials, objects, comment
        self.armature = armature
        self.animations = list(animations)

    def textures(self):
        """{png file name: Texture} used by the materials."""
        out = {}
        for m in self.materials.values():
            if m["texture"] is not None:
                out[m["png"]] = m["texture"]
            if m.get("overlay") is not None:
                out[m["overlay_png"]] = m["overlay"]
        return out

    def counts(self):
        v = sum(len(p["pos"]) for _, ps in self.objects for p in ps)
        t = sum(len(p["tris"]) for _, ps in self.objects for p in ps)
        return v, t


def _sorted_keys(model):
    return sorted(model.materials, key=lambda k: model.materials[k]["name"])


def to_model(model):
    """The riplib.model.Model of a Ripped, which riplib.export writes. What glTF cannot
    express goes in each material's extras ("sotcrip": lit, blend, cutout, two_sided; and the
    overlay texture riplib records), for the .blend step (blend.py) and anyone curious."""
    out = rm.Model(model.name, source="Shadow of the Colossus (PS2)", generator=GENERATOR,
                   extras=dict(source=model.comment) if model.comment else None)
    used = {p["material"] for _o, prims in model.objects for p in prims if len(p["tris"])}
    images, mats = {}, {}

    def texture(png, tex, texcoord=0, wrap="repeat"):
        if png not in images:
            images[png] = rm.Image(png[:-4], tex.rgba, file=png)
        return rm.Texture(images[png], texcoord=texcoord, wrap=wrap, filter="linear")

    for k in _sorted_keys(model):
        if k not in used:
            continue
        m = model.materials[k]
        lit = m.get("lit", False)
        tex = texture(m["png"], m["texture"]) if m["texture"] is not None else None
        overlay = texture(m["overlay_png"], m["overlay"], 1, "clamp") if m.get("overlay") is not None else None
        color = (1.0, 1.0, 1.0, 1.0) if tex is not None else (0.8, 0.8, 0.8, 1.0)
        mode = "OPAQUE"
        if m["blend"]:
            mode = "BLEND"
            color = color[:3] + (BLEND_ALPHA.get(m["blend"], 1.0),)
        elif m["cutout"]:
            mode = "MASK"
        mats[k] = out.add_material(rm.Material(
            m["name"], tex, color=color, alpha_mode=mode, double_sided=bool(m["two_sided"]), unlit=not lit,
            overlay=overlay, extras=dict(sotcrip=dict(lit=lit, blend=m["blend"] or "", cutout=bool(m["cutout"]),
                                                      two_sided=bool(m["two_sided"])))))
    arm = model.armature
    skin = None
    if arm is not None:
        q = arm.local_rot / np.linalg.norm(arm.local_rot, axis=1, keepdims=True)
        skin = out.add_skeleton(arm.names, arm.parents, arm.local_pos, q, inverse_bind=arm.inverse_bind)
    for oname, prims in model.objects:
        rp = []
        for p in prims:
            if not len(p["tris"]):
                continue
            textured = model.materials[p["material"]]["texture"] is not None
            rp.append(rm.Primitive(mats[p["material"]], p["pos"], p["tris"], nrm=p["nrm"], col=p["col"],
                                   uv=p["uv"] if textured else None,
                                   uv1=p.get("uv2") if textured else None,
                                   joints=p.get("joints") if arm is not None else None,
                                   weights=p.get("weights") if arm is not None else None))
        if rp:
            out.add_mesh(rm.Mesh(oname, rp), skin=skin)
    for anim in model.animations if arm is not None else ():
        chans = []
        for i in range(len(arm.names)):
            q = np.asarray(anim.rotations[:, i], np.float64)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            chans.append(rm.Channel(skin.joints[i], "rotation", anim.times, q))
            if i in anim.translations:
                chans.append(rm.Channel(skin.joints[i], "translation", anim.times, anim.translations[i]))
        out.animations.append(rm.Animation(anim.name, chans, fps=anim.fps,
                                           frames=len(anim.times) if anim.fps else None))
    return out


def write_all(folder, model, embed_textures=False, formats=("gltf",), blend=None, adjust=None):
    """Write a Ripped in each format through riplib (blend: a riplib.blend.BlendJobs, for
    the blend format, with blend.py as its hook; adjust(riplib model): applies the command
    line's options, riplib.cli.adjust); returns the riplib model written."""
    out = to_model(model)
    if adjust:
        adjust(out)
    rates = [a.fps for a in out.animations if a.fps]
    rexport.write_model(folder, out, formats, embed_textures=embed_textures, blend=blend,
                        hook=os.path.join(os.path.dirname(os.path.abspath(__file__)), "blend.py"),
                        fps=max(rates) if rates else FPS)
    return out

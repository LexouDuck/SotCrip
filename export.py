"""
Writers for one ripped model (adapted from CvSotNrip's export.py):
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
import io
import json
import os
import re
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

UNLIT = "KHR_materials_unlit"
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


class Animation:
    """One clip: frame times (k,) in seconds, local bone rotations (k, n, 4) and the local
    translations (k, 3) of the bones it moves, {bone index: track} (the others keep the rest
    pose's)."""

    def __init__(self, name, times, rotations, translations=None):
        self.name, self.times, self.rotations = name, times, rotations
        self.translations = translations or {}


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


def png_bytes(rgba):
    b = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(b, "PNG")
    return b.getvalue()


def write_textures(folder, model):
    for fn, tex in model.textures().items():
        path = os.path.join(folder, fn)
        img = Image.fromarray(tex.rgba, "RGBA")
        if not tex.has_alpha:
            img = img.convert("RGB")
        img.save(path)


def _sorted_keys(model):
    return sorted(model.materials, key=lambda k: model.materials[k]["name"])


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw))
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self.view(arr.tobytes(), target), componentType=ctype,
                 count=int(arr.shape[0]), type=typ)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in flat.min(axis=0)]
            a["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


def _gltf_doc(model, embed_textures=False):
    buf = _Buf()
    mat_index, materials, images, textures, img_of = {}, [], [], [], {}
    for k in _sorted_keys(model):
        m = model.materials[k]
        lit = m.get("lit", False)
        mat = dict(name=m["name"], pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0))
        if not lit:
            mat["extensions"] = {UNLIT: {}}

        def texture_index(png, tex):
            if png not in img_of:
                if embed_textures:
                    images.append(dict(name=png[:-4], mimeType="image/png",
                                       bufferView=buf.view(png_bytes(tex.rgba))))
                else:
                    images.append(dict(name=png[:-4], uri=png))
                textures.append(dict(sampler=0, source=len(images) - 1))
                img_of[png] = len(textures) - 1
            return img_of[png]

        # what glTF cannot express, for sotcrip's Blender step (and anyone curious)
        extras = dict(lit=lit, blend=m["blend"] or "", cutout=bool(m["cutout"]), two_sided=bool(m["two_sided"]))
        if m["texture"] is not None:
            mat["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=texture_index(m["png"], m["texture"]))
        if m.get("overlay") is not None:
            extras.update(overlay_texture=texture_index(m["overlay_png"], m["overlay"]), overlay_texcoord=1,
                          overlay_image=m["overlay_png"])
        mat["extras"] = dict(sotcrip=extras)
        if m["texture"] is None:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [0.8, 0.8, 0.8, 1.0]
        if m["blend"]:
            mat["alphaMode"] = "BLEND"
            if BLEND_ALPHA.get(m["blend"], 1.0) != 1.0:
                f = mat["pbrMetallicRoughness"].setdefault("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
                f[3] = BLEND_ALPHA[m["blend"]]
        elif m["cutout"]:
            mat.update(alphaMode="MASK", alphaCutoff=0.5)
        if m["two_sided"]:
            mat["doubleSided"] = True
        materials.append(mat)
        mat_index[k] = len(materials) - 1

    nodes = [dict(name=model.name, children=[])]
    scene_nodes = [0]
    meshes = []
    arm = model.armature
    skins = []
    joint_node = []
    if arm is not None:
        for i, bname in enumerate(arm.names):
            q = arm.local_rot[i] / np.linalg.norm(arm.local_rot[i])
            nodes.append(dict(name=bname, translation=[float(v) for v in arm.local_pos[i]],
                              rotation=[float(v) for v in q]))
            joint_node.append(len(nodes) - 1)
        for i, p in enumerate(arm.parents):
            parent = nodes[joint_node[p]] if p >= 0 else nodes[0]
            parent.setdefault("children", []).append(joint_node[i])
        ibm = np.ascontiguousarray(arm.inverse_bind.transpose(0, 2, 1)).astype(np.float32)
        skins.append(dict(name=f"{model.name}_skin", joints=joint_node, skeleton=0,
                          inverseBindMatrices=buf.accessor(ibm.reshape(len(arm.names), 16), 5126, "MAT4")))
    for oname, prims in model.objects:
        gprims = []
        for p in prims:
            if not len(p["tris"]):
                continue
            attrs = dict(POSITION=buf.accessor(p["pos"].astype(np.float32), 5126, "VEC3", 34962, True))
            if p["nrm"] is not None:
                attrs["NORMAL"] = buf.accessor(p["nrm"].astype(np.float32), 5126, "VEC3", 34962)
            if p["col"] is not None:
                attrs["COLOR_0"] = buf.accessor(p["col"].astype(np.float32), 5126, "VEC4", 34962)
            if model.materials[p["material"]]["texture"] is not None:
                attrs["TEXCOORD_0"] = buf.accessor(p["uv"].astype(np.float32), 5126, "VEC2", 34962)
                if p.get("uv2") is not None:
                    attrs["TEXCOORD_1"] = buf.accessor(p["uv2"].astype(np.float32), 5126, "VEC2", 34962)
            if arm is not None:
                attrs["JOINTS_0"] = buf.accessor(p["joints"].astype(np.uint16), 5123, "VEC4", 34962)
                attrs["WEIGHTS_0"] = buf.accessor(p["weights"].astype(np.float32), 5126, "VEC4", 34962)
            gprims.append(dict(attributes=attrs, material=mat_index[p["material"]],
                               indices=buf.accessor(p["tris"].astype(np.uint32).reshape(-1), 5125,
                                                    "SCALAR", 34963)))
        if not gprims:
            continue
        meshes.append(dict(name=oname, primitives=gprims))
        nodes.append(dict(name=oname, mesh=len(meshes) - 1))
        if arm is not None:
            nodes[-1]["skin"] = 0
            scene_nodes.append(len(nodes) - 1)      # skinned meshes sit at the scene root
        else:
            nodes[0]["children"].append(len(nodes) - 1)
    animations = []
    for anim in model.animations if arm is not None else ():
        times = buf.accessor(np.asarray(anim.times, np.float32), 5126, "SCALAR", None, True)
        start = None
        samplers, channels = [], []
        for i in range(len(arm.names)):
            q = np.asarray(anim.rotations[:, i], np.float64)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            for k in range(1, len(q)):                  # shortest path between keys
                if np.dot(q[k], q[k - 1]) < 0:
                    q[k] = -q[k]
            if len(q) > 1 and np.abs(q - q[0]).max() < 1e-6:
                q = q[:1]                               # still bone: one key is enough
            if len(q) == 1 and len(anim.times) > 1:
                if start is None:
                    start = buf.accessor(np.asarray(anim.times[:1], np.float32), 5126, "SCALAR", None, True)
                inp = start
            else:
                inp = times
            samplers.append(dict(input=inp, interpolation="LINEAR",
                                 output=buf.accessor(q.astype(np.float32), 5126, "VEC4")))
            channels.append(dict(sampler=len(samplers) - 1, target=dict(node=joint_node[i], path="rotation")))
            if i in anim.translations:
                t = np.asarray(anim.translations[i], np.float64)
                if len(t) > 1 and np.abs(t - t[0]).max() < 1e-6:
                    t = t[:1]
                    if start is None:
                        start = buf.accessor(np.asarray(anim.times[:1], np.float32), 5126, "SCALAR", None, True)
                samplers.append(dict(input=start if len(t) == 1 and len(anim.times) > 1 else times,
                                     interpolation="LINEAR",
                                     output=buf.accessor(t.astype(np.float32), 5126, "VEC3")))
                channels.append(dict(sampler=len(samplers) - 1,
                                     target=dict(node=joint_node[i], path="translation")))
        animations.append(dict(name=anim.name, samplers=samplers, channels=channels))
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf = dict(asset=dict(version="2.0", generator=GENERATOR), scene=0,
                scenes=[dict(name=model.name, nodes=scene_nodes)], nodes=nodes, meshes=meshes,
                materials=materials, bufferViews=buf.views, accessors=buf.accessors,
                buffers=[dict(byteLength=len(buf.data))])
    if any(UNLIT in m.get("extensions", {}) for m in materials):
        gltf["extensionsUsed"] = [UNLIT]
    if skins:
        gltf["skins"] = skins
    if animations:
        gltf["animations"] = animations
    if images:
        gltf.update(images=images, textures=textures,
                    samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
    if model.comment:
        gltf["asset"]["extras"] = dict(source=model.comment)
    return gltf, bytes(buf.data)


def write_gltf(folder, model, embed_textures=False):
    gltf, data = _gltf_doc(model, embed_textures)
    gltf["buffers"][0]["uri"] = f"{model.name}.bin"
    with open(os.path.join(folder, f"{model.name}.gltf"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(gltf, f, indent=1)
    with open(os.path.join(folder, f"{model.name}.bin"), "wb") as f:
        f.write(data)


def write_glb(path, model):
    gltf, data = _gltf_doc(model, True)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(data), 0x004E4942))
        f.write(data)


def write_obj(folder, model):
    name = model.name
    L = [f"# {name} - ripped from Shadow of the Colossus (PS2) with sotcrip"]
    if model.comment:
        L.append(f"# {model.comment}")
    L.append(f"mtllib {name}.mtl")
    base = 1
    for oname, prims in model.objects:
        prims = [p for p in prims if len(p["tris"])]
        if not prims:
            continue
        L.append(f"o {oname}")
        for p in prims:
            if p["col"] is not None:
                for q, c in zip(p["pos"], p["col"]):
                    L.append(f"v {q[0]:.6g} {q[1]:.6g} {q[2]:.6g} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
            else:
                L += [f"v {q[0]:.6g} {q[1]:.6g} {q[2]:.6g}" for q in p["pos"]]
            L += [f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}" for uv in p["uv"]]
            has_n = p["nrm"] is not None
            if has_n:
                L += [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in p["nrm"]]
            L.append(f"usemtl {model.materials[p['material']]['name']}")
            for t in p["tris"]:
                a, b, c = (int(i) + base for i in t)
                L.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" if has_n else f"f {a}/{a} {b}/{b} {c}/{c}")
            base += len(p["pos"])
    M = [f"# {name}"]
    for k in _sorted_keys(model):
        m = model.materials[k]
        M += ["", f"newmtl {m['name']}", "Ka 1.000 1.000 1.000",
              "Kd 1.000 1.000 1.000" if m["texture"] is not None else "Kd 0.800 0.800 0.800",
              "Ks 0.000 0.000 0.000", f"d {BLEND_ALPHA.get(m['blend'], 1.0)}", "illum 1"]
        if m["texture"] is not None:
            M.append(f"map_Kd {m['png']}")
            if (m["cutout"] or m["blend"]) and m["texture"].has_alpha:
                M.append(f"map_d {m['png']}")
    with open(os.path.join(folder, f"{name}.obj"), "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(folder, f"{name}.mtl"), "w", newline="\n") as f:
        f.write("\n".join(M) + "\n")


def _fl(a):
    return " ".join(f"{float(x):.6g}" for x in np.asarray(a).reshape(-1))


def write_dae(folder, model):
    name = model.name
    keys = _sorted_keys(model)
    mid = {k: f"m_{safe_name(model.materials[k]['name'])}" for k in keys}
    X = ['<?xml version="1.0" encoding="utf-8"?>',
         '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
         f'<asset><contributor><authoring_tool>{GENERATOR}</authoring_tool>'
         + (f"<source_data>{escape(model.comment)}</source_data>" if model.comment else "")
         + '</contributor><created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
         '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>', "<library_images>"]
    imgs = {}
    for k in keys:
        m = model.materials[k]
        if m["texture"] is not None and m["png"] not in imgs:
            imgs[m["png"]] = f"img_{safe_name(m['png'][:-4])}"
            X.append(f'<image id="{imgs[m["png"]]}" name="{escape(m["png"][:-4])}">'
                     f'<init_from>{escape(m["png"])}</init_from></image>')
    X.append("</library_images><library_effects>")
    for k in keys:
        m = model.materials[k]
        X.append(f'<effect id="{mid[k]}_fx"><profile_COMMON>')
        if m["texture"] is not None:
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{imgs[m["png"]]}</init_from></surface></newparam>'
                     '<newparam sid="samp"><sampler2D><source>surf</source><wrap_s>WRAP</wrap_s><wrap_t>WRAP</wrap_t>'
                     '<minfilter>LINEAR_MIPMAP_LINEAR</minfilter><magfilter>LINEAR</magfilter></sampler2D></newparam>')
            diffuse = '<texture texture="samp" texcoord="UVMap"/>'
        else:
            diffuse = "<color>0.8 0.8 0.8 1</color>"
        tr = ""
        if m["blend"] or (m["cutout"] and m["texture"] is not None and m["texture"].has_alpha):
            tr = ('<transparent opaque="A_ONE">' + ('<texture texture="samp" texcoord="UVMap"/>'
                  if m["texture"] is not None else "<color>1 1 1 1</color>") + "</transparent>"
                  f"<transparency><float>{BLEND_ALPHA.get(m['blend'], 1.0)}</float></transparency>")
        ds = ('<extra><technique profile="GOOGLEEARTH"><double_sided>1</double_sided></technique></extra>'
              if m["two_sided"] else "")
        X.append(f'<technique sid="common"><lambert><diffuse>{diffuse}</diffuse>{tr}</lambert></technique>'
                 f"</profile_COMMON>{ds}</effect>")
    X.append("</library_effects><library_materials>")
    for k in keys:
        X.append(f'<material id="{mid[k]}" name="{escape(model.materials[k]["name"])}">'
                 f'<instance_effect url="#{mid[k]}_fx"/></material>')
    X.append("</library_materials><library_geometries>")
    nodes = []
    skins = []
    arm = model.armature
    jid = [f"j{i}_{safe_name(n)}" for i, n in enumerate(arm.names)] if arm is not None else []
    for oi, (oname, prims) in enumerate(model.objects):
        prims = [p for p in prims if len(p["tris"])]
        if not prims:
            continue
        gid = f"g{oi}_{safe_name(oname)}"
        pos = np.vstack([p["pos"] for p in prims])
        has_n = all(p["nrm"] is not None for p in prims)
        has_c = any(p["col"] is not None for p in prims)
        uv = np.vstack([p["uv"] for p in prims]).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        srcs = [("pos", pos, "XYZ"), ("uv", uv, "ST")]
        has_uv2 = all(p.get("uv2") is not None for p in prims)
        if has_uv2:
            uv2 = np.vstack([p["uv2"] for p in prims]).copy()
            uv2[:, 1] = 1.0 - uv2[:, 1]
            srcs.append(("uv2", uv2, "ST"))
        if has_n:
            srcs.append(("nrm", np.vstack([p["nrm"] for p in prims]), "XYZ"))
        if has_c:
            col = np.vstack([p["col"] if p["col"] is not None else np.ones((len(p["pos"]), 4))
                             for p in prims])
            srcs.append(("col", col, "RGBA"))
        X.append(f'<geometry id="{gid}" name="{escape(oname)}"><mesh>')
        for sid, arr, params in srcs:
            X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_fl(arr)}</float_array>'
                     f'<technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" stride="{len(params)}">'
                     + "".join(f'<param name="{c}" type="float"/>' for c in params) + "</accessor></technique_common></source>")
        X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
        base = 0
        for p in prims:
            ins = (f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
                   + (f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>' if has_n else "")
                   + f'<input semantic="TEXCOORD" source="#{gid}_uv" offset="0" set="0"/>'
                   + (f'<input semantic="TEXCOORD" source="#{gid}_uv2" offset="0" set="1"/>' if has_uv2 else "")
                   + (f'<input semantic="COLOR" source="#{gid}_col" offset="0" set="0"/>' if has_c else ""))
            X.append(f'<triangles material="{mid[p["material"]]}" count="{len(p["tris"])}">{ins}'
                     f'<p>{" ".join(str(int(i) + base) for i in p["tris"].reshape(-1))}</p></triangles>')
            base += len(p["pos"])
        X.append("</mesh></geometry>")
        used = sorted({p["material"] for p in prims}, key=lambda k: model.materials[k]["name"])
        bind = ("<bind_material><technique_common>"
                + "".join(f'<instance_material symbol="{mid[k]}" target="#{mid[k]}">'
                          '<bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>'
                          "</instance_material>" for k in used)
                + "</technique_common></bind_material>")
        if model.armature is not None:
            skins.append((gid, np.vstack([p["joints"] for p in prims]), np.vstack([p["weights"] for p in prims])))
            roots = "".join(f"<skeleton>#{jid[i]}</skeleton>" for i, p in enumerate(model.armature.parents) if p < 0)
            nodes.append(f'<node id="{gid}_node" name="{escape(oname)}" type="NODE">'
                         f'<instance_controller url="#{gid}_skin">{roots}{bind}</instance_controller></node>')
        else:
            nodes.append(f'<node id="{gid}_node" name="{escape(oname)}" type="NODE">'
                         f'<instance_geometry url="#{gid}">{bind}</instance_geometry></node>')
    X.append("</library_geometries>")
    if skins:
        X.append("<library_controllers>")
        nj = len(arm.names)
        ibm = arm.inverse_bind.reshape(nj, 16)            # COLLADA matrices are row-major
        for gid, joints, weights in skins:
            wl, vcount, v = [], [], []
            for jr, wr in zip(joints, weights):
                k = 0
                for j, w in zip(jr, wr):
                    if w > 0:
                        v += [int(j), len(wl)]
                        wl.append(float(w))
                        k += 1
                vcount.append(k)
            X.append(f'<controller id="{gid}_skin"><skin source="#{gid}">'
                     '<bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>'
                     f'<source id="{gid}_joints"><Name_array id="{gid}_joints_a" count="{nj}">{" ".join(jid)}</Name_array>'
                     f'<technique_common><accessor source="#{gid}_joints_a" count="{nj}" stride="1">'
                     '<param name="JOINT" type="name"/></accessor></technique_common></source>'
                     f'<source id="{gid}_ibm"><float_array id="{gid}_ibm_a" count="{16 * nj}">{_fl(ibm)}</float_array>'
                     f'<technique_common><accessor source="#{gid}_ibm_a" count="{nj}" stride="16">'
                     '<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                     f'<source id="{gid}_w"><float_array id="{gid}_w_a" count="{len(wl)}">{_fl(wl)}</float_array>'
                     f'<technique_common><accessor source="#{gid}_w_a" count="{len(wl)}" stride="1">'
                     '<param name="WEIGHT" type="float"/></accessor></technique_common></source>'
                     f'<joints><input semantic="JOINT" source="#{gid}_joints"/>'
                     f'<input semantic="INV_BIND_MATRIX" source="#{gid}_ibm"/></joints>'
                     f'<vertex_weights count="{len(vcount)}"><input semantic="JOINT" source="#{gid}_joints" offset="0"/>'
                     f'<input semantic="WEIGHT" source="#{gid}_w" offset="1"/>'
                     f'<vcount>{" ".join(map(str, vcount))}</vcount><v>{" ".join(map(str, v))}</v>'
                     "</vertex_weights></skin></controller>")
        X.append("</library_controllers>")
        children = [[] for _ in range(len(arm.names) + 1)]
        for i, p in enumerate(arm.parents):
            children[p if p >= 0 else -1].append(i)

        def joint_xml(i):
            return (f'<node id="{jid[i]}" name="{escape(arm.names[i])}" sid="{jid[i]}" type="JOINT">'
                    f'<matrix sid="transform">{_fl(arm.local_matrix(i))}</matrix>'
                    + "".join(joint_xml(c) for c in children[i]) + "</node>")
        nodes = [joint_xml(i) for i in children[-1]] + nodes
    X.append(f'<library_visual_scenes><visual_scene id="scene" name="{escape(name)}">'
             f'<node id="root" name="{escape(name)}" type="NODE">' + "".join(nodes) + "</node>"
             '</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene>')
    X.append("</COLLADA>")
    with open(os.path.join(folder, f"{name}.dae"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")


FORMATS = ("gltf", "dae", "obj")


def write_all(folder, model, embed_textures=False, formats=FORMATS):
    os.makedirs(folder, exist_ok=True)
    write_textures(folder, model)
    if "gltf" in formats:
        write_gltf(folder, model, embed_textures)
    if "dae" in formats:
        write_dae(folder, model)
    if "obj" in formats:
        write_obj(folder, model)

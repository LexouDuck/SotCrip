"""
Writers for a riplib.model.Model, the same in every *rip script:

  <name>.gltf + <name>.bin   glTF 2.0 (write_gltf)
  <name>.glb                 binary glTF (write_glb)
  <name>.dae                 COLLADA 1.4.1 (write_dae): every clip one after the other on one
                             timeline, each also an <animation_clip>
  <name>.obj + <name>.mtl    Wavefront OBJ in the rest pose (write_obj)
  <image>.png                the textures (write_textures), shared by all of them and never
                             embedded unless asked (The Models Resource wants them apart)

write_model() writes the textures and a list of formats at once (.blend files through
riplib.blend, which runs Blender once at the end). Texture animations
(material channels: scrolling UVs, flipbooks, colour changes) go into the glTF only with
tex_anims=True (--gltf-tex-anims), through KHR_texture_transform + KHR_animation_pointer,
which few programs read (Blender's importer does, so the .blend files have them); COLLADA
and OBJ have no way to hold them.
"""
import io
import json
import os
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage

from .model import continuous_quats, trs_matrix

FORMATS = ("gltf", "glb", "dae", "obj", "blend")
UNLIT = "KHR_materials_unlit"
TEXTURE_TRANSFORM = "KHR_texture_transform"
ANIMATION_POINTER = "KHR_animation_pointer"
GL_WRAP = {"repeat": 10497, "clamp": 33071, "mirror": 33648}
DAE_WRAP = {"repeat": "WRAP", "clamp": "CLAMP", "mirror": "MIRROR"}
_UVSET = ("UVMap", "UVMap1")
POINTERS = {"uv_offset": ("offset", "VEC2"), "uv_scale": ("scale", "VEC2"),
            "uv_rotation": ("rotation", "SCALAR"), "color": (None, "VEC4")}


# --------------------------------------------------------------------------- PNG

def png_bytes(rgba):
    """PNG of an (H, W, 4) uint8 picture: indexed colour (with a transparency table) when it
    has 256 colours or fewer, as most console textures do, which is smaller and quicker to
    write; RGB when fully opaque; RGBA otherwise."""
    rgba = np.ascontiguousarray(rgba, np.uint8)
    b = io.BytesIO()
    flat = rgba.view(np.uint32).reshape(rgba.shape[:2])
    cols, idx = np.unique(flat, return_inverse=True)
    opaque = bool((rgba[..., 3] == 255).all())
    if len(cols) <= 256:
        pal = cols.view(np.uint8).reshape(-1, 4)
        im = PILImage.fromarray(idx.reshape(flat.shape).astype(np.uint8), "P")
        im.putpalette(pal[:, :3].tobytes())
        extra = {} if opaque else {"transparency": pal[:, 3].tobytes()}
        im.save(b, "PNG", **extra)
    elif opaque:
        PILImage.fromarray(rgba[..., :3], "RGB").save(b, "PNG")
    else:
        PILImage.fromarray(rgba, "RGBA").save(b, "PNG")
    return b.getvalue()


def write_png(path, rgba):
    with open(path, "wb") as f:
        f.write(png_bytes(rgba))


def write_textures(folder, model, all_variants=True):
    """Every picture the model uses, as <image.file> in folder; returns the file names."""
    os.makedirs(folder, exist_ok=True)
    out = []
    for img in model.images(all_variants=all_variants):
        write_png(os.path.join(folder, img.file), img.rgba)
        out.append(img.file)
    return out


# --------------------------------------------------------------------------- helpers

def _material_animated(model, tex_anims):
    """{id(material): set of paths} animated by material channels (if tex_anims)."""
    out = {}
    if tex_anims:
        for a in model.animations:
            for c in a.channels:
                if c.on_material:
                    out.setdefault(id(c.target), set()).add(c.path)
    return out


def _compact(times, values):
    """A channel whose value never changes keeps its first and last key only."""
    if len(times) > 2 and np.allclose(values, values[:1], atol=1e-7, rtol=0):
        return times[[0, -1]], values[[0, -1]]
    return times, values


def _is_identity(v, ident):
    return v is None or np.allclose(v, ident, atol=1e-9, rtol=0)


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []
        self._inputs = {}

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
        if minmax and arr.shape[0]:
            flat = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in flat.min(axis=0)]
            a["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1

    def floats(self, arr, typ, target=None, minmax=False):
        return self.accessor(np.asarray(arr, np.float32), 5126, typ, target, minmax)

    def times(self, t):
        """Animation input accessors, shared between channels with the same key times."""
        t = np.asarray(t, np.float32)
        key = t.tobytes()
        if key not in self._inputs:
            self._inputs[key] = self.floats(t, "SCALAR", None, True)
        return self._inputs[key]


# --------------------------------------------------------------------------- glTF

def gltf_document(model, embed_textures=False, tex_anims=False, variant=None):
    """(glTF JSON dict, binary buffer bytes); the caller sets buffers[0]'s uri (or not, for
    a .glb). Images are referenced as their PNG files unless embed_textures."""
    buf = _Buf()
    animated = _material_animated(model, tex_anims)
    used_ext = set()

    # ---- materials and textures
    images, textures, samplers, materials = [], [], [], []
    image_index, sampler_index, mat_index = {}, {}, {}

    def texture_index(tex):
        img = tex.image
        if img.file not in image_index:
            if embed_textures:
                images.append(dict(name=img.name, mimeType="image/png", bufferView=buf.view(png_bytes(img.rgba))))
            else:
                images.append(dict(name=img.name, uri=img.file))
            image_index[img.file] = len(images) - 1
        key = (tex.filter, GL_WRAP[tex.wrap[0]], GL_WRAP[tex.wrap[1]])
        if key not in sampler_index:
            mag, mn = (9728, 9728) if tex.filter == "nearest" else (9729, 9987)
            samplers.append(dict(magFilter=mag, minFilter=mn, wrapS=key[1], wrapT=key[2]))
            sampler_index[key] = len(samplers) - 1
        textures.append(dict(sampler=sampler_index[key], source=image_index[img.file]))
        return len(textures) - 1

    for m in model.used_materials():
        paths = animated.get(id(m), set())
        pbr = dict(metallicFactor=0.0, roughnessFactor=1.0)
        if not _is_identity(m.color, (1, 1, 1, 1)) or "color" in paths:
            pbr["baseColorFactor"] = [float(c) for c in m.color]
        mat = dict(name=m.name, pbrMetallicRoughness=pbr)
        tex = m.texture_for(variant)
        if tex is not None:
            info = dict(index=texture_index(tex))
            if tex.texcoord:
                info["texCoord"] = tex.texcoord
            uv_paths = paths & {"uv_offset", "uv_scale", "uv_rotation"}
            if tex.has_transform or uv_paths:
                tt = {}
                if tex.offset is not None or "uv_offset" in uv_paths:
                    tt["offset"] = [float(x) for x in (tex.offset if tex.offset is not None else (0.0, 0.0))]
                if tex.rotation is not None or "uv_rotation" in uv_paths:
                    tt["rotation"] = float(tex.rotation or 0.0)
                if tex.scale is not None or "uv_scale" in uv_paths:
                    tt["scale"] = [float(x) for x in (tex.scale if tex.scale is not None else (1.0, 1.0))]
                info["extensions"] = {TEXTURE_TRANSFORM: tt}
                used_ext.add(TEXTURE_TRANSFORM)
            pbr["baseColorTexture"] = info
        if m.alpha_mode != "OPAQUE":
            mat["alphaMode"] = m.alpha_mode
            if m.alpha_mode == "MASK":
                mat["alphaCutoff"] = float(m.alpha_cutoff)
        if m.double_sided:
            mat["doubleSided"] = True
        if m.unlit:
            mat["extensions"] = {UNLIT: {}}
            used_ext.add(UNLIT)
        extras = dict(m.extras)
        if m.blend:
            extras["blend"] = m.blend
        if m.overlay is not None:
            extras.update(overlay_texture=texture_index(m.overlay), overlay_texcoord=m.overlay.texcoord,
                          overlay_image=m.overlay.image.file)
        if extras:
            mat["extras"] = extras
        materials.append(mat)
        mat_index[id(m)] = len(materials) - 1

    # ---- meshes
    meshes, mesh_index = [], {}
    for ni in model.mesh_nodes():
        node = model.nodes[ni]
        mesh = node.mesh
        if id(mesh) in mesh_index:
            continue
        skinned = node.skin is not None
        gprims = []
        for p in mesh.prims:
            if not len(p.tris):
                continue
            attrs = dict(POSITION=buf.floats(p.pos, "VEC3", 34962, True))
            if p.nrm is not None:
                attrs["NORMAL"] = buf.floats(p.nrm, "VEC3", 34962)
            textured = p.material.texture is not None or any(p.material.variants.values())
            if p.uv is not None and (textured or p.material.overlay is not None):
                attrs["TEXCOORD_0"] = buf.floats(p.uv, "VEC2", 34962)
            if p.uv1 is not None:
                attrs["TEXCOORD_1"] = buf.floats(p.uv1, "VEC2", 34962)
            for key, col in (("COLOR_0", p.col), ("COLOR_1", p.col1)):
                if col is not None and not (key == "COLOR_0" and np.all(col == 1.0)):
                    attrs[key] = buf.floats(col, "VEC4" if col.shape[1] == 4 else "VEC3", 34962)
            if skinned and p.joints is not None:
                big = int(p.joints.max(initial=0)) > 255
                attrs["JOINTS_0"] = buf.accessor(p.joints.astype(np.uint16 if big else np.uint8),
                                                 5123 if big else 5121, "VEC4", 34962)
                attrs["WEIGHTS_0"] = buf.floats(p.weights, "VEC4", 34962)
            idx = p.tris.reshape(-1)
            small = int(idx.max(initial=0)) < 65535
            gp = dict(attributes=attrs, material=mat_index[id(p.material)], mode=4,
                      indices=buf.accessor(idx.astype(np.uint16 if small else np.uint32),
                                           5123 if small else 5125, "SCALAR", 34963))
            if p.targets:
                gp["targets"] = [dict(POSITION=buf.floats(t, "VEC3", 34962, True)) for t in p.targets]
            gprims.append(gp)
        if not gprims:
            continue
        gm = dict(name=mesh.name, primitives=gprims)
        if mesh.weights is not None:
            gm["weights"] = [float(w) for w in mesh.weights]
        meshes.append(gm)
        mesh_index[id(mesh)] = len(meshes) - 1

    # ---- nodes and skins
    skins, skin_index = [], {}
    for s in model.skins():
        ibm = np.array([m.T for m in model.inverse_bind(s)], np.float32)     # column-major
        gs = dict(name=s.name, joints=list(s.joints),
                  inverseBindMatrices=buf.floats(ibm.reshape(-1, 16), "MAT4"))
        if s.skeleton is not None:
            gs["skeleton"] = s.skeleton
        skins.append(gs)
        skin_index[id(s)] = len(skins) - 1
    nodes = []
    for i, n in enumerate(model.nodes):
        gn = dict(name=n.name)
        if not _is_identity(n.t, (0, 0, 0)):
            gn["translation"] = [float(x) for x in n.t]
        if not _is_identity(n.r, (0, 0, 0, 1)):
            gn["rotation"] = [float(x) for x in n.r]
        if not _is_identity(n.s, (1, 1, 1)):
            gn["scale"] = [float(x) for x in n.s]
        kids = model.children(i)
        if kids:
            gn["children"] = kids
        if n.mesh is not None and id(n.mesh) in mesh_index:
            gn["mesh"] = mesh_index[id(n.mesh)]
            if n.skin is not None:
                gn["skin"] = skin_index[id(n.skin)]
        if n.extras:
            gn["extras"] = dict(n.extras)
        nodes.append(gn)

    # ---- animations
    animations = []
    for a in model.animations:
        samplers_, channels = [], []
        for c in a.channels:
            if not len(c.times):
                continue
            if c.on_material:
                if not tex_anims or id(c.target) not in mat_index:
                    continue
                prop, typ = POINTERS[c.path]
                mi = mat_index[id(c.target)]
                if c.path == "color":
                    ptr = f"/materials/{mi}/pbrMetallicRoughness/baseColorFactor"
                else:
                    if c.target.texture_for(variant) is None:
                        continue
                    ptr = f"/materials/{mi}/pbrMetallicRoughness/baseColorTexture/extensions/{TEXTURE_TRANSFORM}/{prop}"
                target = dict(path="pointer", extensions={ANIMATION_POINTER: dict(pointer=ptr)})
                used_ext.add(ANIMATION_POINTER)
                vals = c.values.reshape(len(c.times), -1)
            else:
                target = dict(node=int(c.target), path=c.path)
                vals = c.values
                typ = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3", "weights": "SCALAR"}[c.path]
                if c.path == "rotation":
                    vals = continuous_quats(vals)
            times, vals = c.times, vals
            if c.path != "weights":
                times, vals = _compact(times, vals)
            out = buf.floats(vals.reshape(-1) if typ == "SCALAR" else vals, typ)
            samplers_.append(dict(input=buf.times(times), output=out, interpolation=c.interpolation))
            channels.append(dict(sampler=len(samplers_) - 1, target=target))
        if not channels:
            continue
        ga = dict(name=a.name, samplers=samplers_, channels=channels)
        extras = dict(a.extras)
        if a.fps is not None:
            extras["fps"] = a.fps
        if a.frames is not None:
            extras["frames"] = a.frames
        if a.is_texture_animation:
            extras["texture_animation"] = True
        if extras:
            ga["extras"] = extras
        animations.append(ga)

    while len(buf.data) % 4:
        buf.data.append(0)
    doc = dict(asset=dict(version="2.0", generator=model.generator), scene=0,
               scenes=[dict(name=model.name, nodes=model.scene_roots())], nodes=nodes)
    if meshes:
        doc["meshes"] = meshes
    if materials:
        doc["materials"] = materials
    if skins:
        doc["skins"] = skins
    if animations:
        doc["animations"] = animations
    if images:
        doc.update(images=images, textures=textures, samplers=samplers)
    doc.update(accessors=buf.accessors, bufferViews=buf.views, buffers=[dict(byteLength=len(buf.data))])
    if used_ext:
        doc["extensionsUsed"] = sorted(used_ext)
    if model.extras:
        doc["asset"]["extras"] = model.extras
    return doc, bytes(buf.data)


def write_gltf(folder, model, tex_anims=False, variant=None, name=None, bin_name=None, indent=None,
               embed_textures=False):
    """<name>.gltf + <bin_name or name>.bin (several variants' .gltf can share one .bin: the
    buffer doesn't depend on the variant, unless embed_textures puts the PNGs in it). Returns
    the .gltf path."""
    name = name or model.name
    doc, data = gltf_document(model, embed_textures, tex_anims, variant)
    bin_name = bin_name or name + ".bin"
    doc["buffers"][0]["uri"] = bin_name
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, bin_name), "wb") as f:
        f.write(data)
    path = os.path.join(folder, name + ".gltf")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=indent, separators=None if indent else (",", ":"))
    return path


def glb_bytes(model, embed_textures=False, tex_anims=False, variant=None):
    doc, data = gltf_document(model, embed_textures, tex_anims, variant)
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    data += b"\0" * (-len(data) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(data))
            + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def write_glb(folder, model, embed_textures=False, tex_anims=False, variant=None, name=None):
    """<name>.glb; the textures are referenced as the PNGs next to it unless embed_textures.
    Returns the path."""
    path = os.path.join(folder, (name or model.name) + ".glb")
    os.makedirs(folder, exist_ok=True)
    with open(path, "wb") as f:
        f.write(glb_bytes(model, embed_textures, tex_anims, variant))
    return path


# --------------------------------------------------------------------------- OBJ

def _baked_prims(model):
    """[(node index, mesh, [(prim, pos, nrm, tris)])] in the rest pose, world space. Skinned
    meshes are already given in the bind pose; nodes scaled to nothing (shown only by an
    animation) are left out."""
    world = model.world_matrices()
    out = []
    for ni in model.mesh_nodes():
        node = model.nodes[ni]
        m = np.eye(4) if node.skin is not None else world[ni]
        lin = m[:3, :3]
        det = np.linalg.det(lin)
        if abs(det) < 1e-12:
            continue
        nm = np.linalg.inv(lin).T
        items = []
        for p in node.mesh.prims:
            if not len(p.tris):
                continue
            pos = p.pos @ lin.T + m[:3, 3]
            nrm = None
            if p.nrm is not None:
                nrm = p.nrm @ nm.T
                nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            tris = p.tris[:, ::-1] if det < 0 else p.tris
            items.append((p, pos, nrm, tris))
        out.append((ni, node.mesh, items))
    return out


def _mirrored(folder, tex, cache):
    """For OBJ (no mirrored-repeat wrapping): the picture with its mirror image appended along
    each mirrored axis, and the UV scale that goes with it."""
    ms, mt = tex.wrap[0] == "mirror", tex.wrap[1] == "mirror"
    if not (ms or mt):
        return tex.image.file, (1.0, 1.0)
    key = (tex.image.file, ms, mt)
    if key not in cache:
        im = tex.image.rgba
        if ms:
            im = np.concatenate([im, im[:, ::-1]], 1)
        if mt:
            im = np.concatenate([im, im[::-1]], 0)
        fn = tex.image.file[:-4] + "_mirror" + ("S" if ms else "") + ("T" if mt else "") + ".png"
        write_png(os.path.join(folder, fn), im)
        cache[key] = fn
    return cache[key], (0.5 if ms else 1.0, 0.5 if mt else 1.0)


def write_obj(folder, model, variant=None, name=None, comment=None):
    """<name>.obj + <name>.mtl: every mesh in the rest pose, one object per mesh (or per
    group, see Primitive.groups), vertex colours as 'v x y z r g b'. Returns the path."""
    name = name or model.name
    head = f"# {name}" + (f" - ripped from {model.source}" if model.source else "") + f" with {model.generator}"
    L = [head] + [f"# {c}" for c in (comment or "").splitlines()] + [f"mtllib {name}.mtl"]
    mirror_cache, used = {}, []
    nv = nt = nn = 1                    # next v, vt, vn numbers
    for _ni, mesh, items in _baked_prims(model):
        runs = []               # (group name, prim, pos, nrm, uv, col, tris)
        for p, pos, nrm, tris in items:
            if p.groups is not None and mesh.group_names:
                for g in sorted(set(p.groups.tolist())):
                    runs.append((mesh.group_names[g], p, pos, nrm, tris[p.groups == g]))
            else:
                runs.append((mesh.name, p, pos, nrm, tris))
        runs.sort(key=lambda r: [r[0]] if mesh.group_names else [])
        current = None
        for gname, p, pos, nrm, tris in runs:
            if gname != current:
                L.append(f"o {gname}")
                current = gname
            tex = p.material.texture_for(variant)
            uv = p.uv
            if uv is not None and tex is not None:
                uv = tex.transform_uv(uv)
                _fn, (us, vs) = _mirrored(folder, tex, mirror_cache)
                uv = uv * [us, vs]
            # only the vertices these triangles use, renumbered (v, vt and vn count apart)
            keep = np.unique(tris)
            local = np.zeros(len(pos), np.int64)
            local[keep] = np.arange(len(keep))
            col = p.col
            for i in keep:
                v = pos[i]
                if col is not None:
                    c = col[i]
                    L.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                else:
                    L.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            if uv is not None:
                L += [f"vt {uv[i][0]:.6f} {1.0 - uv[i][1]:.6f}" for i in keep]
            if nrm is not None:
                L += [f"vn {nrm[i][0]:.5f} {nrm[i][1]:.5f} {nrm[i][2]:.5f}" for i in keep]
            L.append(f"usemtl {p.material.name}")
            if all(p.material is not u for u in used):
                used.append(p.material)
            for t in local[tris]:
                corners = []
                for x in t:
                    x = int(x)
                    c = str(x + nv)
                    if uv is not None:
                        c += f"/{x + nt}"
                    if nrm is not None:
                        c += f"/{x + nn}" if uv is not None else f"//{x + nn}"
                    corners.append(c)
                L.append("f " + " ".join(corners))
            nv += len(keep)
            nt += len(keep) if uv is not None else 0
            nn += len(keep) if nrm is not None else 0
    M = [head]
    for m in used:
        r, g, b, alpha = m.color
        M += ["", f"newmtl {m.name}", "Ka 1.000 1.000 1.000", f"Kd {r:.3f} {g:.3f} {b:.3f}",
              "Ks 0.000 0.000 0.000", f"d {alpha:.3f}", "illum 0" if m.unlit else "illum 1"]
        tex = m.texture_for(variant)
        if tex is not None:
            fn, _scale = _mirrored(folder, tex, mirror_cache)
            clamp = "-clamp on " if tex.wrap == ("clamp", "clamp") else ""
            M.append(f"map_Kd {clamp}{fn}")
            if m.alpha_mode != "OPAQUE":
                M.append(f"map_d {clamp}{fn}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".obj")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(folder, name + ".mtl"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(M) + "\n")
    return path


# --------------------------------------------------------------------------- COLLADA

def _fl(a, fmt="%.6g"):
    return " ".join(fmt % float(x) for x in np.asarray(a, float).reshape(-1))


def _mat(m):
    return _fl(np.asarray(m).reshape(4, 4))          # COLLADA matrices are row-major


def _sample(c, t):
    """Value of channel c at time t."""
    times, vals = c.times, c.values
    if t <= times[0] or len(times) == 1:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    k = int(np.searchsorted(times, t, side="right")) - 1
    if c.interpolation == "STEP" or times[k + 1] <= times[k]:
        return vals[k]
    f = (t - times[k]) / (times[k + 1] - times[k])
    a, b = vals[k], vals[k + 1]
    if c.path == "rotation":
        if np.dot(a, b) < 0:
            b = -b
        q = a * (1 - f) + b * f
        return q / max(np.linalg.norm(q), 1e-12)
    return a * (1 - f) + b * f


def _dae_timeline(model):
    """The node (skeletal) animations one after the other: [(animation, start time, end
    time, {node: [(path, channel)]})], and the animated nodes."""
    clips, nodes, start = [], set(), 0.0
    for a in model.animations:
        by_node = {}
        for c in a.channels:
            if not c.on_material and c.path != "weights" and len(c.times):
                by_node.setdefault(int(c.target), []).append(c)
        if not by_node:
            continue
        end = start + a.duration
        clips.append((a, start, end, by_node))
        nodes.update(by_node)
        gap = 1.0 / (a.fps or 30)
        start = end + gap                       # one frame between clips
    return clips, sorted(nodes)


def _dae_animations(model, ids):
    clips, animated = _dae_timeline(model)
    if not clips:
        return []
    X = ["<library_animations>"]
    for ni in animated:
        node = model.nodes[ni]
        times, mats, interp = [], [], []
        for a, start, _end, by_node in clips:
            chans = by_node.get(ni, [])
            keys = sorted({float(t) for c in chans for t in c.times} | {0.0})
            step = bool(chans) and all(c.interpolation == "STEP" for c in chans)
            for t in keys:
                trs = dict(translation=node.t, rotation=node.r, scale=node.s)
                for c in chans:
                    trs[c.path] = _sample(c, t)
                times.append(start + t)
                mats.append(trs_matrix(trs["translation"], trs["rotation"], trs["scale"]))
                interp.append("STEP" if step else "LINEAR")
        n = len(times)
        aid = ids[ni] + "_anim"
        X.append(f'<animation id="{aid}">'
                 f'<source id="{aid}_in"><float_array id="{aid}_in_a" count="{n}">{_fl(times)}</float_array>'
                 f'<technique_common><accessor source="#{aid}_in_a" count="{n}" stride="1">'
                 f'<param name="TIME" type="float"/></accessor></technique_common></source>'
                 f'<source id="{aid}_out"><float_array id="{aid}_out_a" count="{16 * n}">'
                 + " ".join(_mat(m) for m in mats) +
                 f'</float_array><technique_common><accessor source="#{aid}_out_a" count="{n}" stride="16">'
                 f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                 f'<source id="{aid}_interp"><Name_array id="{aid}_interp_a" count="{n}">{" ".join(interp)}'
                 f'</Name_array><technique_common><accessor source="#{aid}_interp_a" count="{n}" stride="1">'
                 f'<param name="INTERPOLATION" type="name"/></accessor></technique_common></source>'
                 f'<sampler id="{aid}_s"><input semantic="INPUT" source="#{aid}_in"/>'
                 f'<input semantic="OUTPUT" source="#{aid}_out"/>'
                 f'<input semantic="INTERPOLATION" source="#{aid}_interp"/></sampler>'
                 f'<channel source="#{aid}_s" target="{ids[ni]}/transform"/></animation>')
    X.append("</library_animations><library_animation_clips>")
    for i, (a, start, end, by_node) in enumerate(clips):
        X.append(f'<animation_clip id="{ids[model.root]}_clip{i:03d}" name="{escape(a.name)}" '
                 f'start="{start:.6g}" end="{end:.6g}">'
                 + "".join(f'<instance_animation url="#{ids[ni]}_anim"/>' for ni in animated) + "</animation_clip>")
    X.append("</library_animation_clips>")
    return X


def _xml_id(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s) or "_"


def write_dae(folder, model, anims=True, variant=None, name=None):
    """<name>.dae: the node tree (joints as JOINT nodes), meshes, skins and, with anims, the
    node animations one after the other on one timeline. Returns the path."""
    name = name or model.name
    base = _xml_id(name)
    X = ['<?xml version="1.0" encoding="utf-8"?>',
         '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
         f'<asset><contributor><authoring_tool>{escape(model.generator)}</authoring_tool></contributor>'
         '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
         '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>']
    mats = model.used_materials()
    mid = {}
    for i, m in enumerate(mats):
        mid[id(m)] = f"{base}_m{i:02d}_{_xml_id(m.name)}"
    # images / effects / materials
    imgs = {}
    for m in mats:
        tex = m.texture_for(variant)
        if tex is not None and tex.image.file not in imgs:
            imgs[tex.image.file] = f"{base}_img{len(imgs):02d}"
    if imgs:
        X.append("<library_images>" + "".join(
            f'<image id="{iid}" name="{escape(fn[:-4])}"><init_from>{escape(fn)}</init_from></image>'
            for fn, iid in imgs.items()) + "</library_images>")
    X.append("<library_effects>")
    for m in mats:
        tex = m.texture_for(variant)
        X.append(f'<effect id="{mid[id(m)]}_fx"><profile_COMMON>')
        r, g, b, alpha = m.color
        if tex is not None:
            filt = "NEAREST" if tex.filter == "nearest" else "LINEAR"
            mfilt = "NEAREST" if tex.filter == "nearest" else "LINEAR_MIPMAP_LINEAR"
            wrap = "".join(f"<wrap_{ax}>{DAE_WRAP[w]}</wrap_{ax}>" for ax, w in zip("st", tex.wrap))
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{imgs[tex.image.file]}</init_from></surface>'
                     f'</newparam><newparam sid="samp"><sampler2D><source>surf</source>{wrap}'
                     f'<minfilter>{mfilt}</minfilter><magfilter>{filt}</magfilter></sampler2D></newparam>')
            diffuse = f'<texture texture="samp" texcoord="{_UVSET[tex.texcoord]}"/>'
        else:
            diffuse = f"<color>{r:.6g} {g:.6g} {b:.6g} 1</color>"
        # Blender's importer turns COLLADA's unlit <constant> into a black material: lambert
        X.append(f'<technique sid="common"><lambert><diffuse>{diffuse}</diffuse>')
        if m.alpha_mode != "OPAQUE" and tex is not None:
            X.append(f'<transparent opaque="A_ONE"><texture texture="samp" texcoord="{_UVSET[tex.texcoord]}"/></transparent>')
        if alpha < 1.0 or (m.alpha_mode != "OPAQUE" and tex is not None):
            X.append(f"<transparency><float>{alpha:.3f}</float></transparency>")
        X.append("</lambert></technique>")
        if m.double_sided:
            X.append('<extra><technique profile="GOOGLEEARTH"><double_sided>1</double_sided></technique>'
                     '<technique profile="MAX3D"><double_sided>1</double_sided></technique></extra>')
        X.append("</profile_COMMON></effect>")
    X.append("</library_effects><library_materials>")
    for m in mats:
        X.append(f'<material id="{mid[id(m)]}" name="{escape(m.name)}"><instance_effect url="#{mid[id(m)]}_fx"/></material>')
    X.append("</library_materials><library_geometries>")

    # geometry: one per mesh node, sources shared by its primitives
    ids = [f"{base}_n{i:03d}_{_xml_id(n.name)}" for i, n in enumerate(model.nodes)]
    sids = [_xml_id(n.name) for n in model.nodes]
    geoms, uvsets = {}, {}
    for ni in model.mesh_nodes():
        mesh = model.nodes[ni].mesh
        prims = [p for p in mesh.prims if len(p.tris)]
        if not prims:
            continue
        gid = f"{ids[ni]}_geom"
        geoms[ni] = (gid, prims)

        def stack(attr, width, fill):
            return np.vstack([getattr(p, attr)[:, :width] if getattr(p, attr) is not None
                              else np.full((len(p.pos), width), fill, np.float32) for p in prims])

        srcs = [("pos", stack("pos", 3, 0.0), "XYZ")]
        if any(p.nrm is not None for p in prims):
            srcs.append(("nrm", stack("nrm", 3, 0.0), "XYZ"))
        for k, attr in ((0, "uv"), (1, "uv1")):
            if any(getattr(p, attr) is not None for p in prims):
                uv = stack(attr, 2, 0.0).astype(np.float64)
                if k == 0:
                    tx = [p.material.texture_for(variant) for p in prims]
                    rows = np.cumsum([0] + [len(p.pos) for p in prims])
                    for j, t in enumerate(tx):
                        if t is not None and t.texcoord == 0 and t.has_transform:
                            uv[rows[j]:rows[j + 1]] = t.transform_uv(uv[rows[j]:rows[j + 1]])
                uv[:, 1] = 1.0 - uv[:, 1]
                srcs.append((f"uv{k}", uv, "ST"))
        if any(p.col is not None for p in prims):
            width = max(p.col.shape[1] for p in prims if p.col is not None)
            srcs.append(("col", stack("col", width, 1.0), "RGBA"[:width]))
        X.append(f'<geometry id="{gid}" name="{escape(mesh.name)}"><mesh>')
        for sid, arr, params in srcs:
            X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_fl(arr)}'
                     f'</float_array><technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" '
                     f'stride="{len(params)}">' + "".join(f'<param name="{c}" type="float"/>' for c in params)
                     + "</accessor></technique_common></source>")
        X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
        names = [s for s, _a, _p in srcs]
        uvsets[ni] = [k for k in (0, 1) if f"uv{k}" in names]
        vb = 0
        for p in prims:
            inputs = f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
            if "nrm" in names:
                inputs += f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>'
            for k in (0, 1):
                if f"uv{k}" in names:
                    inputs += f'<input semantic="TEXCOORD" source="#{gid}_uv{k}" offset="0" set="{k}"/>'
            if "col" in names:
                inputs += f'<input semantic="COLOR" source="#{gid}_col" offset="0" set="0"/>'
            X.append(f'<triangles material="{mid[id(p.material)]}" count="{len(p.tris)}">{inputs}'
                     f'<p>{" ".join(str(int(i) + vb) for i in p.tris.reshape(-1))}</p></triangles>')
            vb += len(p.pos)
        X.append("</mesh></geometry>")
    X.append("</library_geometries>")

    # skins
    skinned = [ni for ni in geoms if model.nodes[ni].skin is not None]
    if skinned:
        X.append("<library_controllers>")
        for ni in skinned:
            gid, prims = geoms[ni]
            skin = model.nodes[ni].skin
            cid = f"{ids[ni]}_skin"
            nb = len(skin.joints)
            ibm = model.inverse_bind(skin)
            joints = np.vstack([p.joints if p.joints is not None else np.zeros((len(p.pos), 4), np.int64)
                                for p in prims])
            weights = np.vstack([p.weights if p.weights is not None else np.eye(1, 4, dtype=np.float32).repeat(len(p.pos), 0)
                                 for p in prims])
            wvals, vcount, v = [], [], []
            wkey = {}
            for jrow, wrow in zip(joints, weights):
                n = 0
                for j, w in zip(jrow, wrow):
                    if w > 0:
                        k = round(float(w), 6)
                        if k not in wkey:
                            wkey[k] = len(wvals)
                            wvals.append(k)
                        v.append(f"{int(j)} {wkey[k]}")
                        n += 1
                vcount.append(str(n))
            X.append(f'<controller id="{cid}"><skin source="#{gid}">'
                     f'<bind_shape_matrix>{_mat(np.eye(4))}</bind_shape_matrix>'
                     f'<source id="{cid}_j"><Name_array id="{cid}_j_a" count="{nb}">'
                     + " ".join(sids[j] for j in skin.joints) +
                     f'</Name_array><technique_common><accessor source="#{cid}_j_a" count="{nb}" stride="1">'
                     f'<param name="JOINT" type="name"/></accessor></technique_common></source>'
                     f'<source id="{cid}_ibm"><float_array id="{cid}_ibm_a" count="{16 * nb}">'
                     + " ".join(_mat(m) for m in ibm) +
                     f'</float_array><technique_common><accessor source="#{cid}_ibm_a" count="{nb}" stride="16">'
                     f'<param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                     f'<source id="{cid}_w"><float_array id="{cid}_w_a" count="{len(wvals)}">{_fl(wvals)}</float_array>'
                     f'<technique_common><accessor source="#{cid}_w_a" count="{len(wvals)}" stride="1">'
                     f'<param name="WEIGHT" type="float"/></accessor></technique_common></source>'
                     f'<joints><input semantic="JOINT" source="#{cid}_j"/>'
                     f'<input semantic="INV_BIND_MATRIX" source="#{cid}_ibm"/></joints>'
                     f'<vertex_weights count="{len(joints)}"><input semantic="JOINT" source="#{cid}_j" offset="0"/>'
                     f'<input semantic="WEIGHT" source="#{cid}_w" offset="1"/>'
                     f'<vcount>{" ".join(vcount)}</vcount><v>{" ".join(v)}</v></vertex_weights>'
                     f'</skin></controller>')
        X.append("</library_controllers>")

    if anims:
        X += _dae_animations(model, ids)

    # scene
    joint_nodes = {j for s in model.skins() for j in s.joints}

    def bind_xml(ni, prims):
        sets = "".join(f'<bind_vertex_input semantic="{_UVSET[k]}" input_semantic="TEXCOORD" input_set="{k}"/>'
                       for k in (0, 1) if k in uvsets.get(ni, ()))
        used, out = [], []
        for p in prims:
            if all(p.material is not u for u in used):
                used.append(p.material)
        for m in used:
            out.append(f'<instance_material symbol="{mid[id(m)]}" target="#{mid[id(m)]}">{sets}</instance_material>'
                       if sets else
                       f'<instance_material symbol="{mid[id(m)]}" target="#{mid[id(m)]}"/>')
        return "<bind_material><technique_common>" + "".join(out) + "</technique_common></bind_material>"

    def emit(i):
        n = model.nodes[i]
        kind = "JOINT" if i in joint_nodes else "NODE"
        sid = f' sid="{sids[i]}"' if kind == "JOINT" else ""
        out = [f'<node id="{ids[i]}" name="{escape(n.name)}"{sid} type="{kind}">'
               f'<matrix sid="transform">{_mat(n.matrix())}</matrix>']
        if i in geoms:
            gid, prims = geoms[i]
            if n.skin is not None:
                roots = [j for j in n.skin.joints if model.nodes[j].parent not in n.skin.joints]
                out.append(f'<instance_controller url="#{ids[i]}_skin">'
                           + "".join(f"<skeleton>#{ids[r]}</skeleton>" for r in roots)
                           + bind_xml(i, prims) + "</instance_controller>")
            else:
                out.append(f'<instance_geometry url="#{gid}">' + bind_xml(i, prims) + "</instance_geometry>")
        for k in model.children(i):
            out += emit(k)
        out.append("</node>")
        return out

    X.append(f'<library_visual_scenes><visual_scene id="{base}_scene" name="{escape(name)}">')
    for r in model.scene_roots():
        X += emit(r)
    X.append(f'</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#{base}_scene"/></scene>')
    X.append("</COLLADA>")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".dae")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
    return path


# --------------------------------------------------------------------------- all at once

def write_model(folder, model, formats=("gltf",), tex_anims=False, embed_textures=False,
                dae_anims=True, variant=None, name=None, comment=None, blend=None, hook=None,
                blend_tex_anims=True, **job):
    """The textures and every format asked for. tex_anims: texture animations in the .gltf /
    .glb (--gltf-tex-anims); blend_tex_anims: in the .blend (Blender imports them). 'blend'
    needs blend, a riplib.blend.BlendJobs, which makes the .blend files at the end of the run
    (from the .gltf if it holds what the .blend needs, else from a glTF written for it); hook
    and job go with the model's job. Returns the paths written."""
    os.makedirs(folder, exist_ok=True)
    out = []
    if not embed_textures or set(formats) & {"dae", "obj", "blend"}:
        out += [os.path.join(folder, f) for f in write_textures(folder, model)]
    gltf = None
    for fmt in formats:
        if fmt == "gltf":
            gltf = write_gltf(folder, model, tex_anims, variant, name, embed_textures=embed_textures)
            out.append(gltf)
        elif fmt == "glb":
            out.append(write_glb(folder, model, embed_textures, tex_anims, variant, name))
        elif fmt == "dae":
            out.append(write_dae(folder, model, dae_anims, variant, name))
        elif fmt == "obj":
            out.append(write_obj(folder, model, variant, name, comment))
        elif fmt == "blend":
            if blend is None:
                raise ValueError("write_model: the blend format needs a riplib.blend.BlendJobs")
            same = tex_anims == blend_tex_anims or not any(c.on_material for a in model.animations for c in a.channels)
            j = blend.add(folder, model, gltf if not embed_textures and same else None, name, blend_tex_anims,
                          variant, hook, **job)
            out.append(j["blend"])
    return out

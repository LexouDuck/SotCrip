"""
.blend output: imports each model's .gltf into Blender and saves it as a .blend next to it, with
materials rebuilt as Blender shader nodes for what glTF cannot express (read from each glTF
material's extras.sotcrip):

  - the overlay texture of two-texture surfaces (cracks, scratches, terrain detail), on the
    second UV map with clamped edges, layered over the base texture by its alpha
  - the vertex colours, multiplied in (the baked lighting of terrain)
  - lit (Principled BSDF) or unlit (emission) shading
  - additive surfaces (glows, caustics) as emission added over what is behind
  - cutout (alpha clip) and blended transparency, and back-face culling for one-sided surfaces

The skeleton and every animation come along from the glTF (one action per clip). Textures stay
as the PNG files next to the .blend, linked with relative paths.

Run by `sotcrip.py rip ... --blend` (in the same Python if Blender's `bpy` module is installed,
otherwise with the `blender` program), or on its own, over every .gltf in a folder:

    blender --background --factory-startup --python blend.py -- sotc_models
"""
import os
import sys


def _input(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    raise KeyError(names)


def _material_users(bpy):
    users = {}
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for slot in ob.material_slots:
            if slot.material is not None:
                users.setdefault(slot.material.name, []).append(ob)
    return users


def _image(bpy, folder, png):
    path = os.path.join(folder, png)
    for img in bpy.data.images:
        if img.filepath and os.path.normcase(bpy.path.abspath(img.filepath)) == os.path.normcase(path):
            return img
    return bpy.data.images.load(path, check_existing=True)


def rebuild_material(bpy, mat, folder, users):
    info = mat.get("sotcrip")
    if info is None:
        return
    info = info.to_dict() if hasattr(info, "to_dict") else dict(info)
    for k in ("overlay_texture", "overlay_texcoord", "overlay_image"):      # recorded by riplib
        if k in mat:
            info[k] = mat[k]
    nt = mat.node_tree
    old_base = None
    for n in nt.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and old_base is None:
            old_base = n.image
    meshes = [ob.data for ob in users.get(mat.name, [])]
    uv_names = meshes[0].uv_layers.keys() if meshes else []
    col_names = meshes[0].color_attributes.keys() if meshes else []

    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    x = -900

    color = alpha = None
    if old_base is not None:
        base = nt.nodes.new("ShaderNodeTexImage")
        base.image = old_base
        base.location = (x + 300, 200)
        base.label = "texture"
        if uv_names:
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.uv_map = uv_names[0]
            uv.location = (x, 200)
            nt.links.new(uv.outputs["UV"], base.inputs["Vector"])
        color, alpha = base.outputs["Color"], base.outputs["Alpha"]

    overlay_png = info.get("overlay_image")
    if overlay_png and color is not None and len(uv_names) > 1:
        ov = nt.nodes.new("ShaderNodeTexImage")
        ov.image = _image(bpy, folder, overlay_png)
        ov.extension = "CLIP"               # the game clamps the overlay's UVs
        ov.location = (x + 300, -150)
        ov.label = "overlay"
        uv2 = nt.nodes.new("ShaderNodeUVMap")
        uv2.uv_map = uv_names[1]
        uv2.location = (x, -150)
        nt.links.new(uv2.outputs["UV"], ov.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MIX"
        mix.location = (x + 600, 100)
        mix.label = "overlay over texture"
        nt.links.new(ov.outputs["Alpha"], mix.inputs[0])
        nt.links.new(color, mix.inputs[6])
        nt.links.new(ov.outputs["Color"], mix.inputs[7])
        color = mix.outputs[2]

    if col_names:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = col_names[0]
        vc.location = (x + 600, -250)
        if color is not None:
            mul = nt.nodes.new("ShaderNodeMix")
            mul.data_type = "RGBA"
            mul.blend_type = "MULTIPLY"
            mul.location = (x + 850, 0)
            mul.label = "vertex colours"
            mul.inputs[0].default_value = 1.0
            nt.links.new(color, mul.inputs[6])
            nt.links.new(vc.outputs["Color"], mul.inputs[7])
            color = mul.outputs[2]
        else:
            color = vc.outputs["Color"]

    blend, cutout, lit = info.get("blend", ""), bool(info.get("cutout")), bool(info.get("lit"))
    if blend == "add":
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.location = (300, 100)
        if color is not None:
            nt.links.new(color, emit.inputs["Color"])
        transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
        transparent.location = (300, -100)
        add = nt.nodes.new("ShaderNodeAddShader")
        add.location = (600, 0)
        nt.links.new(emit.outputs[0], add.inputs[0])
        nt.links.new(transparent.outputs[0], add.inputs[1])
        if alpha is not None:
            nt.links.new(alpha, emit.inputs["Strength"])
        nt.links.new(add.outputs[0], out.inputs["Surface"])
        _render_method(mat, "BLENDED")
    else:
        if lit:
            shader = nt.nodes.new("ShaderNodeBsdfPrincipled")
            if color is not None:
                nt.links.new(color, _input(shader, "Base Color"))
            _input(shader, "Roughness").default_value = 0.85
            try:
                _input(shader, "Specular IOR Level", "Specular").default_value = 0.2
            except KeyError:
                pass
            if alpha is not None and (blend or cutout):
                a = alpha
                if cutout:
                    step = nt.nodes.new("ShaderNodeMath")
                    step.operation = "GREATER_THAN"
                    step.inputs[1].default_value = 0.5
                    step.location = (100, -300)
                    nt.links.new(alpha, step.inputs[0])
                    a = step.outputs[0]
                nt.links.new(a, _input(shader, "Alpha"))
            surface = shader.outputs[0]
        else:
            emit = nt.nodes.new("ShaderNodeEmission")
            if color is not None:
                nt.links.new(color, emit.inputs["Color"])
            surface = emit.outputs[0]
            if alpha is not None and (blend or cutout):
                transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
                transparent.location = (300, -200)
                mix = nt.nodes.new("ShaderNodeMixShader")
                mix.location = (600, 0)
                a = alpha
                if cutout:
                    step = nt.nodes.new("ShaderNodeMath")
                    step.operation = "GREATER_THAN"
                    step.inputs[1].default_value = 0.5
                    nt.links.new(alpha, step.inputs[0])
                    a = step.outputs[0]
                nt.links.new(a, mix.inputs[0])
                nt.links.new(transparent.outputs[0], mix.inputs[1])
                nt.links.new(surface, mix.inputs[2])
                surface = mix.outputs[0]
        shader_node = surface.node
        shader_node.location = (300, 0)
        nt.links.new(surface, out.inputs["Surface"])
        _render_method(mat, "BLENDED" if blend else "DITHERED")
    mat.use_backface_culling = not info.get("two_sided", False)


def _render_method(mat, method):
    if hasattr(mat, "use_transparency_overlap"):
        mat.use_transparency_overlap = False          # no unsorted back layers showing through
    if hasattr(mat, "surface_render_method"):        # Blender 4.2+
        mat.surface_render_method = method
    elif hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND" if method == "BLENDED" else "HASHED"


def convert(bpy, gltf_path, blend_path=None):
    blend_path = blend_path or os.path.splitext(gltf_path)[0] + ".blend"
    folder = os.path.dirname(os.path.abspath(gltf_path))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=gltf_path)
    users = _material_users(bpy)
    for mat in bpy.data.materials:
        rebuild_material(bpy, mat, folder, users)
    scene = bpy.context.scene
    actions = list(bpy.data.actions)
    if actions:
        frames = [int(a.frame_range[1]) for a in actions]
        scene.frame_start, scene.frame_end = 0, max(frames)
        scene.render.fps = 30
    for img in bpy.data.images:
        if img.packed_file is not None:
            continue
        if img.filepath:
            img.filepath = bpy.path.relpath(bpy.path.abspath(img.filepath), start=folder)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(blend_path), compress=True,
                                relative_remap=True)
    return blend_path


def convert_all(bpy, paths, progress=None):
    errors = []
    for i, p in enumerate(paths):
        try:
            convert(bpy, p)
        except Exception as e:      # keep going
            errors.append(f"{p}\t{type(e).__name__}: {e}")
        if progress:
            progress(i + 1, len(paths))
    return errors


def gltf_files(root):
    out = []
    for folder, _dirs, files in os.walk(root):
        out += [os.path.join(folder, f) for f in files if f.endswith(".gltf")]
    return sorted(out)


if __name__ == "__main__":
    import bpy  # noqa: E402  (run inside Blender)
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    paths = []
    for a in args:
        if a.endswith(".txt") and os.path.isfile(a):
            with open(a, encoding="utf-8") as f:
                paths += [line.strip() for line in f if line.strip()]
        elif os.path.isdir(a):
            paths += gltf_files(a)
        else:
            paths.append(a)
    errs = convert_all(bpy, paths, lambda i, n: print(f"blend {i}/{n}", flush=True))
    for e in errs:
        print("ERROR\t" + e, flush=True)

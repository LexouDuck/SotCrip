"""
.blend output, the same for every *rip script: Blender imports each model's .gltf and saves it
as a .blend next to it. All the models of a run go to one Blender process, in the background:

    blender -b --factory-startup --python riplib/blend.py -- jobs.json

(or this Python, when Blender's bpy module is installed). A job is a dict:
    gltf    the glTF to import          blend   the .blend to write
    temp    delete the glTF (and its .bin) afterwards: it was written only for this
    pack    pack the textures into the .blend instead of linking the PNGs next to it
    fps     scene frame rate (default: the glTF's animations' extras.fps, else 30)
    hook    a .py file whose fixup(bpy, job) does what the game needs beyond the glTF
            (texture animations, extra material layers...), called after the import
plus whatever the hook reads. After the import the scene's frame range covers the
animations, the 3D view shows the materials, and texture paths are made relative.

This file runs inside Blender as well as in the ripper: it imports nothing from riplib.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile


def find_blender(given=None):
    """Path of a Blender executable: `given` (--blender), $BLENDER, `blender` on the PATH, or
    the usual install places (newest version first); None if there's none."""
    for c in (given, os.environ.get("BLENDER")):
        if c:
            return c
    c = shutil.which("blender")
    if c:
        return c
    pats = [r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
            r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
            "/Applications/Blender*.app/Contents/MacOS/Blender",
            os.path.expanduser("~/Applications/Blender*.app/Contents/MacOS/Blender"),
            "/opt/blender*/blender", "/snap/bin/blender"]

    def version(p):
        return [int(x) for x in re.findall(r"\d+", p)] or [0]
    found = [p for pat in pats for p in glob.glob(pat)]
    return max(found, key=version) if found else None


class BlendJobs:
    """The .blend files of a run, made at the end by run()."""

    def __init__(self, blender=None, tmpdir=None, log=print):
        self.blender, self.tmpdir, self.log = blender, tmpdir, log
        self.jobs = []

    def add_gltf(self, gltf, blend=None, temp=False, hook=None, pack=False, **extra):
        blend = blend or os.path.splitext(gltf)[0] + ".blend"
        job = dict(gltf=os.path.abspath(gltf), blend=os.path.abspath(blend), temp=bool(temp), pack=bool(pack))
        if hook:
            job["hook"] = os.path.abspath(hook)
        job.update(extra)
        self.jobs.append(job)
        return job

    def add(self, folder, model, gltf=None, name=None, tex_anims=False, variant=None, hook=None, pack=False,
            **extra):
        """A .blend of a riplib model: from `gltf` if it was written, else from a glTF written
        for it (<name>_blend_source.gltf, deleted afterwards)."""
        name = name or model.name
        temp = gltf is None
        if temp:
            from riplib import export
            src = name + "_blend_source"
            gltf = export.write_gltf(folder, model, tex_anims, variant, src)
        return self.add_gltf(gltf, os.path.join(folder, name + ".blend"), temp, hook, pack, **extra)

    def run(self):
        """Make every .blend. Returns the errors ([] if all went well)."""
        if not self.jobs:
            return []
        self.log(f"writing {len(self.jobs)} .blend files")
        try:
            import bpy  # noqa: F401  (inside Blender, or with the bpy module installed)
            inside = True
        except ImportError:
            inside = False
        if inside:
            return run_jobs(self.jobs, self.log)
        exe = find_blender(self.blender)
        if not exe:
            msg = ("no .blend files: Blender wasn't found (put it on the PATH, set BLENDER, or give its "
                   "path with --blender)")
            self.log("  warning: " + msg)
            for job in self.jobs:
                _cleanup(job)
            return [msg]
        fd, path = tempfile.mkstemp(suffix=".json", prefix="blend_jobs_", dir=self.tmpdir)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.jobs, f)
        errors = []
        try:
            proc = subprocess.Popen([exe, "-b", "--factory-startup", "--python", os.path.abspath(__file__),
                                     "--", path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("BLEND\t"):
                    self.log("  " + line.split("\t", 1)[1])
                elif line.startswith("ERROR\t"):
                    errors.append(line.split("\t", 1)[1])
                    self.log("  warning: " + errors[-1])
            proc.wait()
            if proc.returncode and not errors:
                errors.append(f"Blender ({exe}) stopped with exit code {proc.returncode}")
        except OSError as e:
            errors.append(f"couldn't run Blender ({exe}): {e}")
        finally:
            os.remove(path)
            for job in self.jobs:
                _cleanup(job)
        self.jobs = []
        return errors


def _cleanup(job):
    if job.get("temp"):
        for f in (job["gltf"], os.path.splitext(job["gltf"])[0] + ".bin"):
            if os.path.exists(f):
                os.remove(f)


# --------------------------------------------------------------------------- inside Blender

def _scene_fps(job):
    if job.get("fps"):
        return int(round(job["fps"]))
    try:
        with open(job["gltf"], encoding="utf-8") as f:
            doc = json.load(f)
        rates = [a.get("extras", {}).get("fps") for a in doc.get("animations", [])]
        rates = [r for r in rates if r]
        if rates:
            return int(round(max(set(rates), key=rates.count)))
    except (OSError, ValueError):
        pass
    return 30


def _frame_view(bpy):
    """Material preview, looking at the whole model."""
    import mathutils
    pts = [o.matrix_world @ mathutils.Vector(c) for o in bpy.data.objects if o.type == "MESH"
           for c in o.bound_box]
    if not pts:
        return
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.clip_end = max(space.clip_end, (hi - lo).length * 10)
                    r = space.region_3d
                    r.view_location = (lo + hi) / 2
                    r.view_distance = max((hi - lo).length * 1.2, 0.1)


def _load_hook(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("blend_hook_" + re.sub(r"\W", "_", path), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def convert(bpy, job):
    """Import job["gltf"], fix it up, save job["blend"]."""
    bpy.ops.wm.read_factory_settings(use_empty=False)       # keeps the default screens (_frame_view)
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                 bpy.data.lights, bpy.data.images, bpy.data.actions):
        for item in list(coll):
            coll.remove(item)
    scene = bpy.context.scene
    scene.render.fps = _scene_fps(job)          # before importing: the glTF's animations are in seconds
    try:
        bpy.ops.import_scene.gltf(filepath=job["gltf"], import_pack_images=False)
    except TypeError:                           # Blender < 3.6 has no such option and doesn't pack
        bpy.ops.import_scene.gltf(filepath=job["gltf"])
    ends = [a.frame_range[1] for a in bpy.data.actions]
    if ends:
        scene.frame_start, scene.frame_end = 0, int(round(max(ends)))
    if job.get("hook"):
        _load_hook(job["hook"]).fixup(bpy, job)
    scene.frame_set(scene.frame_start)
    _frame_view(bpy)
    folder = os.path.dirname(os.path.abspath(job["blend"]))
    for img in bpy.data.images:
        if img.source in ("FILE", "SEQUENCE") and img.filepath and img.packed_file is None:
            if job.get("pack"):
                img.pack()
            else:
                img.filepath = "//" + os.path.relpath(bpy.path.abspath(img.filepath), folder).replace(os.sep, "/")
    # replacing a file makes Blender keep the old one as .blend1: remove it first
    out = os.path.abspath(job["blend"])
    for f in (out, out + "1"):
        if os.path.exists(f):
            os.remove(f)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    return out


def run_jobs(jobs, log=print):
    """Every job, in this Blender; returns the errors."""
    import bpy
    errors = []
    for n, job in enumerate(jobs, 1):
        try:
            convert(bpy, job)
            log(f"[{n}/{len(jobs)}] {os.path.basename(job['blend'])}")
        except Exception as e:      # keep going
            errors.append(f"{job['blend']}: {type(e).__name__}: {e}")
            log("  warning: " + errors[-1])
        finally:
            _cleanup(job)
    return errors


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    with open(args[0], encoding="utf-8") as f:
        _jobs = json.load(f)
    _errors = []

    def _log(s):
        if s.startswith("  warning: "):
            print("ERROR\t" + s[len("  warning: "):], flush=True)
        else:
            print("BLEND\t" + s, flush=True)

    run_jobs(_jobs, _log)

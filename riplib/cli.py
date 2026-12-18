"""
The command-line options every *rip script shares, so they are spelled and behave the same
everywhere.

  --dump KINDS    write these things (comma-separated) instead of ripping, each into
                  <out>/_dump/<kind>/, then stop; every ripper has "files" (the game's raw
                  files) and its own kinds (e.g. "sample": a small zip for debugging)
  --formats LIST  the files to write for each model, comma-separated, from obj, dae, glb,
                  gltf, blend (default: gltf); --format is the same option
  --list          list the models a rip would write (output name, internal name) and stop
  -v, --verbose   print more: what is being done, details, a traceback for each failure
  --blender PATH  the Blender program that makes the .blend files (--formats blend)
  --tmp DIR       where temporary files go (decoded .ecm images...; default: the system's)
  --fps N         play the animations at N frames per second (default: the game's rate)
  --no-bones      no skeletons: skinned meshes frozen in their rest pose, without joints
  --no-anims      no animations of the models (skeletons, morphs, parts); texture ones stay
  --no-tex-anims  no texture animations (scrolling UVs, flipbooks, colour changes, their frames)
  --gltf-tex-anims  put the texture animations in the .gltf / .glb too (KHR_animation_pointer)

sort_help(ap, game) puts them first in --help, in that order, then the ripper's own.

adjust(args, model) applies the options that change a riplib Model (--fps, --no-bones, --no-anims, --no-tex-anims...) to it, once,
before it is written.
"""
import os
import tempfile

FORMATS = ("gltf", "glb", "dae", "obj", "blend")


def add_dump(ap, kinds):
    """--dump; kinds: {kind: what it writes}."""
    ap.add_argument("--dump", metavar="KINDS",
                    help="instead of ripping, write these (comma-separated) to <out>/_dump/<kind>/ and stop: "
                         + "; ".join(f"{k} ({v})" for k, v in kinds.items()))


def dump_kinds(args, kinds):
    """The kinds --dump asks for, in the order kinds lists them ([] without --dump)."""
    if not getattr(args, "dump", None):
        return []
    asked = [k.strip().lower() for k in args.dump.split(",") if k.strip()]
    bad = [k for k in asked if k not in kinds]
    if bad:
        raise SystemExit(f"--dump: unknown {', '.join(bad)} (use: {', '.join(kinds)})")
    return [k for k in kinds if k in asked]


def dump_folder(out, kind):
    """<out>/_dump/<kind>, created."""
    path = os.path.join(out, "_dump", kind)
    os.makedirs(path, exist_ok=True)
    return path


def dump_disc_files(disc, dest, log=print, wanted=None):
    """Copy the files of a riplib DiscImage (or NdsRom) to dest, keeping their folders;
    wanted(path) picks some. Returns how many."""
    n = 0
    for path in disc.files():
        if wanted is not None and not wanted(path):
            continue
        target = os.path.join(dest, *path.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        disc.extract(path, target)
        n += 1
    log(f"  {n} files of {disc.label} written to {dest}")
    return n


def add_formats(ap, default="gltf"):
    """--formats (also --format)."""
    ap.add_argument("--formats", "--format", dest="formats", default=default, metavar="LIST",
                    help="what to write for each model, comma-separated: gltf (.gltf + .bin), glb, dae, obj, blend "
                         f"(.blend, made by Blender from the glTF); 'none' for the textures only (default: {default})")


def formats(args):
    """The formats --formats asks for, in a fixed order."""
    spec = (getattr(args, "formats", None) or "").lower()
    asked = [f.strip().lstrip(".") for f in spec.split(",") if f.strip() and f.strip() != "none"]
    bad = [f for f in asked if f not in FORMATS]
    if bad:
        raise SystemExit(f"--formats: unknown {', '.join(bad)} (use: {', '.join(FORMATS)}, or none)")
    return [f for f in FORMATS if f in asked]


def add_list(ap):
    """--list."""
    ap.add_argument("--list", action="store_true",
                    help="list the models that would be ripped (output name, internal name), write nothing and stop")


def add_verbose(ap):
    """-v / --verbose."""
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print more: what is being done, details, and a traceback for each model that fails")


def add_blender(ap, note=""):
    """--blender PATH."""
    ap.add_argument("--blender", metavar="PATH",
                    help="the Blender program that makes the .blend files of --formats blend (default: $BLENDER, "
                         "blender on the PATH, or the usual install folders)" + (f"; {note}" if note else ""))


def add_tmp(ap, note="decoded .ecm disc images, Blender's job lists...", aliases=(),
            default="the system's temporary folder"):
    """--tmp DIR."""
    ap.add_argument("--tmp", *aliases, metavar="DIR", dest="tmp",
                    help=f"folder for temporary files ({note}; default: {default})")


def tempdir(args, prefix="rip_"):
    """A temporary folder inside --tmp (or the system's), removed when the with-block ends."""
    tmp = getattr(args, "tmp", None)
    if tmp:
        os.makedirs(tmp, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=tmp)


def add_fps(ap, default, note=""):
    """--fps N; default: the game's rates, in words (e.g. "30, the game's")."""
    ap.add_argument("--fps", type=float, default=0, metavar="N",
                    help=f"play the animations at N frames per second (default: {default})"
                         + (f"; {note}" if note else ""))


def add_no_bones(ap, note=""):
    """--no-bones."""
    ap.add_argument("--no-bones", action="store_true",
                    help="no skeletons: skinned meshes are written frozen in their rest pose, without "
                         "joints or the animations that move them" + (f" ({note})" if note else ""))


def add_no_anims(ap, note=""):
    """--no-anims."""
    ap.add_argument("--no-anims", action="store_true",
                    help="no animations of the models (skeletons, morphs, moving parts); the texture "
                         "animations stay" + (f"; {note}" if note else ""))


def add_no_tex_anims(ap, note=""):
    """--no-tex-anims."""
    ap.add_argument("--no-tex-anims", action="store_true",
                    help="no texture animations (scrolling or flipping textures, colour changes): not in "
                         "the model files, and no PNGs of their frames" + (f"; {note}" if note else ""))


def add_gltf_tex_anims(ap, note="", levels=None):
    """--gltf-tex-anims; levels: the kinds a ripper can choose from (e.g. ("safe", "all")),
    the first one being what the bare option means (args.gltf_tex_anims: None or a level);
    without: on / off (args.gltf_tex_anims: bool)."""
    text = ("put the texture animations in the .gltf / .glb too, through KHR_texture_transform and "
            "KHR_animation_pointer, which few programs read (default: off; the .blend has them anyway)")
    if note:
        text += f"; {note}"
    if levels:
        ap.add_argument("--gltf-tex-anims", nargs="?", choices=levels, const=levels[0], default=None,
                        metavar="|".join(levels), help=text)
    else:
        ap.add_argument("--gltf-tex-anims", action="store_true", help=text)


def adjust(args, model):
    """Apply the options that change a riplib Model to it: --no-bones, --no-anims,
    --no-tex-anims, --fps. Returns the model."""
    if getattr(args, "no_bones", False):
        model.remove_bones()
    if getattr(args, "no_anims", False):
        model.remove_animations()
    if getattr(args, "no_tex_anims", False):
        model.remove_texture_animations()
    if getattr(args, "fps", 0):
        model.set_fps(args.fps)
    return model


COMMON = ("list", "dump", "formats", "fps", "no_bones", "no_anims", "no_tex_anims", "gltf_tex_anims",
          "blender", "tmp", "verbose")
OUTPUT = ("out", "output")


def sort_help(ap, game):
    """Order --help (and the usage line): the inputs, -h and the output folder, then the
    options every *rip script shares (COMMON, in that order), then the ripper's own (its
    other options under "<game> options", its own groups after that)."""
    by_dest = {a.dest: a for a in ap._actions}
    common = [by_dest[d] for d in COMMON if d in by_dest]
    top = [a for a in ap._actions if a.dest == "help" or a.dest in OUTPUT]
    groups = list(ap._action_groups)
    for g in groups:                           # take them out of whatever group holds them
        g._group_actions[:] = [a for a in g._group_actions if a not in common and a not in top]
    positional, optional = ap._positionals, ap._optionals
    own = [a for a in optional._group_actions if a not in top]
    optional._group_actions[:] = top
    shared = ap.add_argument_group("options shared by every *rip script")
    shared._group_actions[:] = common
    mine = ap.add_argument_group(f"{game} options")
    mine._group_actions[:] = own
    others = [g for g in groups if g not in (positional, optional) and g._group_actions]
    ap._action_groups[:] = [positional, optional, shared] + ([mine] if own else []) + others
    order = (positional._group_actions + top + common + own
             + [a for g in others for a in g._group_actions])
    ap._actions[:] = order + [a for a in ap._actions if a not in order]
    return ap

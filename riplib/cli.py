"""
The command-line options every *rip script shares, so they are spelled and behave the same
everywhere.

  --dump KINDS    write these things (comma-separated) instead of ripping, each into
                  <out>/_dump/<kind>/, then stop; every ripper has "files" (the game's raw
                  files) and its own kinds (e.g. "sample": a small zip for debugging)
"""
import os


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

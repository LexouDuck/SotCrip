#!/usr/bin/env python3
"""
sotcrip: rips the 3D models of Shadow of the Colossus (PS2) from NICO.DAT into ready-to-upload
folders, one per model, each holding the model as .obj/.mtl, .dae and .gltf/.bin with its textures
as .png.

    python sotcrip.py rip   NICO.DAT -o out            # everything
    python sotcrip.py rip   NICO.DAT -o out --only knight_A,player_A_dummy
    python sotcrip.py list  NICO.DAT                    # what is inside (names, kinds, sizes)
    python sotcrip.py sample NICO.DAT -o sample.zip     # a small extract for debugging sotcrip

NICO.DAT can be given as the file or the folder holding it; the European release's extra parts
(XAB, XAC, XAD, XAE) are picked up from the same folder.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict

import numpy as np

import export
import nicodat
from nicodat import Entry, NicoDat
from nmo import NmoError, parse_nmo
from nto import NtoError, decode_nto_file

VERSION = "0.1"

# ----------------------------------------------------------------------------------------------
# Index (cached: building it reads the whole archive once)


def open_index(path, cache_dir=None, quiet=False):
    t0 = time.time()

    def progress(i, n):
        if not quiet and (i % 200 == 0 or i == n):
            print(f"\r  indexing NICO.DAT: {i}/{n} containers", end="", flush=True)

    arch = nicodat.Archive(path)
    size = arch.size
    arch.close()
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f".sotcrip_index_{size}.json")
        if os.path.exists(cache):
            nd = NicoDat.__new__(NicoDat)
            nd.archive = nicodat.Archive(path)
            nd.header = nicodat.read_header(nd.archive)
            with open(cache, encoding="utf-8") as f:
                js = json.load(f)
            if js.get("version") == VERSION and js.get("size") == size:
                nd.entries = [Entry(*e) for e in js["entries"]]
                nd.errors = js["errors"]
                return nd
            nd.close()
    nd = NicoDat(path, progress)
    if not quiet:
        print(f"\r  indexed {len(nd.entries)} files in {time.time() - t0:.0f} s" + " " * 20)
    if cache:
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(dict(version=VERSION, size=size, entries=[list(e) for e in nd.entries],
                           errors=nd.errors), f)
    return nd


def base_key(name):
    b = name.replace("\\", "/").rsplit("/", 1)[-1]
    return os.path.splitext(b)[0].lower()


# ----------------------------------------------------------------------------------------------
# Naming and folders

COLOSSI = {
    "minotaur_A": "01_Valus", "bird_A": "05_Avion", "knight_A": "03_Gaius", "minotaur_B": "02_Quadratus",
    "kirin_A": "04_Phaedra", "minotaur_C": "06_Barba", "eel_B": "07_Hydrus", "yamori_B": "08_Kuromori",
    "kame_A": "09_Basaran", "snake_C": "10_Dirge", "leo_A": "11_Celosia", "poseidon_A": "12_Pelagia",
    "narga_A": "13_Phalanx", "cerberus_A": "14_Cenobia", "buddha_A": "15_Argus", "boss_A": "16_Malus",
}
CHARACTER_PREFIXES = ("player", "horse", "girl", "dormin", "shaman", "guard", "guad", "baby",
                      "deer", "lizard", "eagle", "hawk", "fish", "turtle", "bat", "evis")
MAP_RE = re.compile(r"^(?P<prefix>.+)_(?P<x>[mp]\d\d)_(?P<y>[mp]\d\d)_lyr(?P<layer>\d+)$", re.I)
GRID_CELL_RE = re.compile(r"^[a-j]\d$", re.I)


def map_cell(name):
    """(cell, terrain set) of a map chunk's name, or None.

    Chunks are named <cell>_<set>_<x>_<y>_lyr<layer>: the cell is a square of the world grid
    (a0...j9) or a named place (arena, kirins_hill, sanctuary...), the set names the terrain
    family it was built from, often the cell itself ("e5_e5", "kirins_hill_kirins_hill",
    "a1_oh", "sanctuary_f8")."""
    m = MAP_RE.match(name)
    if not m:
        return None
    words = m.group("prefix").split("_")
    half = len(words) // 2
    if len(words) % 2 == 0 and words[:half] == words[half:]:
        return "_".join(words[:half]), "_".join(words[:half])
    if GRID_CELL_RE.match(words[0]):
        return words[0], "_".join(words[1:])
    return "_".join(words[:-1]), words[-1]


def colossus_of(name):
    for key in sorted(COLOSSI, key=len, reverse=True):
        if name.lower().startswith(key.lower()):
            return key
    return None


def folder_for(name):
    """Category folder (relative) for a model name."""
    cell = map_cell(name)
    if cell:
        return os.path.join("Map", cell[0])
    col = colossus_of(name)
    if col:
        return os.path.join("Colossi", COLOSSI[col])
    low = name.lower()
    if low.startswith(CHARACTER_PREFIXES):
        return os.path.join("Characters", low.split("_")[0])
    if low.startswith(("op_", "demo_", "end_", "ending")):
        return "Cutscenes"
    if low.startswith("item_") or low.startswith("fruit_"):
        return "Items"
    if low.startswith(("sky", "cloud")):
        return "Sky"
    return "Objects"


# ----------------------------------------------------------------------------------------------
# Building a Ripped model

class Library:
    """Looks up and decodes textures (and caches them)."""

    def __init__(self, nd):
        self.nd = nd
        self.by_key = defaultdict(list)
        for e in nd.entries:
            if e.kind == "nto":
                self.by_key[base_key(e.name)].append(e)
        self.cache = {}
        self.failed = Counter()

    def find(self, texname, container):
        cands = self.by_key.get(base_key(texname), [])
        if not cands:
            return None
        for e in cands:
            if e.container == container:
                return e
        group = container.rsplit("/", 1)[0]
        for e in cands:
            if e.container.rsplit("/", 1)[0] == group:
                return e
        return cands[0]

    def texture(self, texname, container):
        e = self.find(texname, container)
        if e is None:
            self.failed[f"missing {texname}"] += 1
            return None
        key = (e.offset, e.size)
        if key not in self.cache:
            try:
                self.cache[key] = decode_nto_file(self.nd.read(e), base_key(e.name))
            except (NtoError, ValueError, IndexError) as ex:
                self.failed[f"{e.name}: {ex}"] += 1
                self.cache[key] = None
            if len(self.cache) > 600:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]


def to_export_space(pos, nrm, tris, mirror=True):
    """SotC's data is left-handed (dormin mirrors X to draw it); mirror X so the model is not
    flipped in Blender & co, and reverse the winding to keep faces facing out."""
    if not mirror:
        return pos, nrm, tris
    pos = pos * np.array([-1.0, 1.0, 1.0])
    if nrm is not None:
        nrm = nrm * np.array([-1.0, 1.0, 1.0])
    return pos, nrm, tris[:, [0, 2, 1]]


def build_ripped(name, models, lib, opts, comment=""):
    """models: [(nmo Model, container, offset)] combined into one Ripped."""
    materials, prims_by_obj = {}, defaultdict(list)
    for model, container, offset in models:
        texs = [lib.texture(t[0], container) if t[0] else None for t in model.textures]
        for mesh in model.meshes:
            if mesh["lod"] != opts.lod:
                continue
            surf = model.surfaces[mesh["surface"]] if model.surfaces else None
            if surf is not None and surf.hidden and not opts.keep_hidden:
                continue
            tex = None
            tidx = surf.tex if surf is not None else -1
            if 0 <= tidx < len(texs):
                tex = texs[tidx]
            mname = (surf.name if surf is not None and surf.name else f"surface{mesh['surface']:02d}")
            mkey = (id(model), mesh["surface"])
            if mkey not in materials:
                tname = model.textures[tidx][0] if 0 <= tidx < len(model.textures) else ""
                blend = surf.blend if surf is not None else None
                kind = tex.alpha_kind if tex is not None else "opaque"
                if not blend and kind == "blend":
                    blend = "alpha"
                cutout = not blend and kind == "cutout"
                materials[mkey] = dict(
                    name=mname, texture=tex, blend=blend, cutout=cutout,
                    png=export.safe_name(base_key(tname) or mname) + ".png",
                    two_sided=opts.double_sided or bool(blend) or cutout)
            if not mesh.get("oriented", True):
                # facing guessed (no normals); the game draws it from both sides anyway
                materials[mkey]["two_sided"] = True
            pos, nrm, tris = to_export_space(mesh["pos"], mesh["nrm"], mesh["tris"], not opts.no_mirror)
            col = mesh["col"].astype(np.float64) / 128.0
            col = np.clip(col, 0.0, 1.0)
            # the vertex alpha is not opacity (map terrain has plenty of 0s on solid ground):
            # leave it out, so viewers do not punch holes in blended and cutout materials
            col[:, 3] = 1.0
            if np.allclose(col, 1.0, atol=0.02) or opts.no_vertex_colors:
                col = None
            prims_by_obj[model.name if len(models) > 1 else name].append(
                dict(material=mkey, pos=pos, nrm=nrm, uv=mesh["uv"], col=col, tris=tris))
    # unique material names
    seen = Counter()
    for k in sorted(materials, key=lambda k: (materials[k]["name"], str(k))):
        n = materials[k]["name"]
        seen[n] += 1
        if seen[n] > 1:
            materials[k]["name"] = f"{n}_{seen[n]}"
    objects = []
    for oname, prims in prims_by_obj.items():
        # merge prims of the same material
        merged = {}
        for p in prims:
            m = merged.setdefault(p["material"], dict(material=p["material"], parts=[]))
            m["parts"].append(p)
        out = []
        for k, m in merged.items():
            ps = m["parts"]
            off = np.cumsum([0] + [len(p["pos"]) for p in ps[:-1]])
            nrm_ok = all(p["nrm"] is not None for p in ps)
            col_any = any(p["col"] is not None for p in ps)
            out.append(dict(
                material=k,
                pos=np.vstack([p["pos"] for p in ps]),
                nrm=np.vstack([p["nrm"] for p in ps]) if nrm_ok else None,
                uv=np.vstack([p["uv"] for p in ps]),
                col=np.vstack([p["col"] if p["col"] is not None else np.ones((len(p["pos"]), 4))
                               for p in ps]) if col_any else None,
                tris=np.vstack([p["tris"] + o for p, o in zip(ps, off)])))
        objects.append((oname, out))
    used = {p["material"] for _, ps in objects for p in ps}
    materials = {k: v for k, v in materials.items() if k in used}
    return export.Ripped(name, materials, objects, comment)


# ----------------------------------------------------------------------------------------------
# Commands

def unique_models(nd, only=None):
    """[(name, [entries with this content])...] for every distinct .nmo, variants suffixed."""
    groups = defaultdict(list)
    for e in nd.entries:
        if e.kind != "nmo":
            continue
        nm = base_key(e.name)
        if only and not any(fnmatch.fnmatch(nm, pat.lower()) for pat in only):
            continue
        groups[os.path.splitext(e.name.replace("\\", "/").rsplit("/", 1)[-1])[0]].append(e)
    out = []
    for name in sorted(groups, key=str.lower):
        by_hash = {}
        for e in groups[name]:
            h = hashlib.sha1(nd.read(e)).hexdigest()
            by_hash.setdefault(h, []).append(e)
        # most common version first
        versions = sorted(by_hash.values(), key=lambda es: -len(es))
        for i, es in enumerate(versions):
            out.append((name if i == 0 else f"{name}_v{i + 1}", es))
    return out


def cmd_list(args):
    nd = open_index(args.nicodat, args.cache)
    kinds = Counter(e.kind for e in nd.entries)
    print(f"{len(nd.entries)} named files: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    if nd.errors:
        print(f"{len(nd.errors)} containers could not be read, e.g. {nd.errors[0]}")
    if args.kind:
        for e in nd.entries:
            if e.kind in args.kind.split(","):
                print(f"{e.name}\t{e.container}\t{e.size}")


def cmd_rip(args):
    nd = open_index(args.nicodat, args.cache or args.output)
    lib = Library(nd)
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    print("  finding the distinct models...")
    models = unique_models(nd, only)
    print(f"  {len(models)} models to rip")
    os.makedirs(args.output, exist_ok=True)
    manifest = []
    errors = []
    map_parts = defaultdict(list)
    t0 = time.time()
    for i, (name, entries) in enumerate(models):
        e = entries[0]
        sname = export.safe_name(name)
        try:
            m = parse_nmo(nd.read(e), name)
        except (NmoError, ValueError, IndexError) as ex:
            errors.append(f"{name}\t{e.container}\t{ex}")
            continue
        cell = map_cell(name)
        if cell and args.combine_maps:
            map_parts[cell[0]].append((m, e))
        try:
            rip = build_ripped(sname, [(m, e.container, e.offset)], lib, args,
                               comment=f"NICO.DAT {e.container} {e.name}")
            v, t = rip.counts()
            if t == 0:
                errors.append(f"{name}\t{e.container}\tno triangles at LOD {args.lod}")
                continue
            folder = os.path.join(args.output, folder_for(name) if not args.flat else "", sname)
            export.write_all(folder, rip, args.embed_textures)
            missing = sum(1 for k in rip.materials.values() if k["texture"] is None)
            manifest.append([os.path.relpath(folder, args.output), name, e.container, str(len(entries)),
                             str(v), str(t), str(len(rip.textures())), str(missing),
                             f"{m.lod_count}", "; ".join(m.warnings[:3])])
        except Exception as ex:      # keep going: one bad model must not stop the batch
            errors.append(f"{name}\t{e.container}\t{type(ex).__name__}: {ex}")
            if args.debug:
                traceback.print_exc()
        if (i + 1) % 25 == 0 or i + 1 == len(models):
            print(f"\r  {i + 1}/{len(models)} models, {time.time() - t0:.0f} s", end="", flush=True)
    print()
    if args.combine_maps:
        combine_maps(args, map_parts, lib, manifest, errors)
    with open(os.path.join(args.output, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("folder\tname\tcontainer\tcopies\tvertices\ttriangles\ttextures\tuntextured_materials\tlod_count\tnotes\n")
        for row in manifest:
            f.write("\t".join(row) + "\n")
    with open(os.path.join(args.output, "errors.txt"), "w", encoding="utf-8", newline="\n") as f:
        for line in errors:
            f.write(line + "\n")
        for k, n in lib.failed.most_common():
            f.write(f"texture\t{k}\t{n}x\n")
        for line in nd.errors:
            f.write(f"container\t{line}\n")
    print(f"  wrote {len(manifest)} models to {args.output} "
          f"({len(errors)} skipped, {sum(lib.failed.values())} texture problems: see errors.txt)")


def combine_maps(args, map_parts, lib, manifest, errors):
    """One extra model per map cell with all its chunks (both layers), if the chunks are stored in
    world coordinates (checked: their centres must spread out like a grid)."""
    for cell, parts in sorted(map_parts.items()):
        if len(parts) < 2:
            continue
        centres = []
        for m, e in parts:
            ps = [x["pos"] for x in m.meshes if x["lod"] == args.lod]
            if ps:
                p = np.vstack(ps)
                centres.append((p.min(0) + p.max(0)) / 2)
        if len(centres) < 2:
            continue
        c = np.array(centres)
        spread = np.ptp(c[:, [0, 2]], axis=0).max()
        sizes = [np.ptp(np.vstack([x["pos"] for x in m.meshes]), axis=0)[[0, 2]].max()
                 for m, _ in parts if m.meshes]
        if spread < 0.5 * float(np.median(sizes)):
            errors.append(f"{cell}\t-\tmap chunks are not in world coordinates; not combined")
            continue
        name = f"map_{cell}"
        rip = build_ripped(name, [(m, e.container, e.offset) for m, e in parts], lib, args,
                           comment=f"all {len(parts)} terrain chunks of map cell {cell}")
        folder = os.path.join(args.output, "Map", "_combined", name)
        export.write_all(folder, rip, args.embed_textures)
        v, t = rip.counts()
        manifest.append([os.path.relpath(folder, args.output), name, "-", str(len(parts)), str(v), str(t),
                         str(len(rip.textures())), "", "", "combined map cell"])


SAMPLE_MODELS = ["knight_A", "minotaur_A", "bird_A", "boss_A", "girl_A", "player_A_dummy", "player_A*",
                 "horse_A*", "sky_x", "fruit_A", "item_boss_eye", "dormin_A", "arena_arena_m01_m0[12]_lyr*",
                 "e5_e5_m01_m0[12]_lyr*", "a1_oh_m01_m01_lyr*"]


def cmd_sample(args):
    """A small zip for debugging: the archive header, a listing of every file (with its first
    bytes), a few models of each kind and the textures/skeletons next to them."""
    try:
        nd = open_index(args.nicodat, args.cache)
    except Exception as ex:
        # the archive itself did not parse: send its start so the header can be looked at
        arch = nicodat.Archive(args.nicodat)
        with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as out:
            out.writestr("start_of_nicodat.bin", arch.read(0, min(arch.size, 8 << 20)))
            out.writestr("error.txt", f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}\n"
                         f"parts: {arch.paths} sizes: {arch.sizes}\n")
        print(f"  NICO.DAT did not parse ({ex}); wrote its first 8 MB to {args.output} instead")
        return
    budget = args.max_mb << 20
    out = zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED)
    out.writestr("header.bin", nd.archive.read(0, nd.header.size))
    lines = ["name\tcontainer\toffset\tsize\tkind\tfirst32"]
    for e in nd.entries:
        head = nd.archive.read(e.offset, min(32, e.size)).hex()
        lines.append(f"{e.name}\t{e.container}\t{e.offset}\t{e.size}\t{e.kind}\t{head}")
    out.writestr("index.tsv", "\n".join(lines) + "\n")
    recs = [f"{r.name}\t{r.sector}\t{r.size}" for r in nd.header.records]
    out.writestr("records.tsv", "name\tsector\tsize\n" + "\n".join(recs) + "\n")
    out.writestr("errors.txt", "\n".join(nd.errors) + "\n")
    used = 0
    added = set()

    def add(e):
        nonlocal used
        key = (e.offset, e.size)
        if key in added or used + e.size > budget:
            return False
        added.add(key)
        used += e.size
        out.writestr(f"files/{e.container}/{e.name}", nd.read(e))
        return True

    nmos = [e for e in nd.entries if e.kind == "nmo"]
    lib = Library(nd)
    for pat in (args.models.split(",") if args.models else SAMPLE_MODELS):
        hits = [e for e in nmos if fnmatch.fnmatch(base_key(e.name), pat.lower())][:6]
        for e in hits:
            if not add(e):
                continue
            try:
                m = parse_nmo(nd.read(e), base_key(e.name))
                for t in m.textures:
                    te = lib.find(t[0], e.container)
                    if te:
                        add(te)
            except Exception:
                for o in nd.entries:      # unreadable: take its container's textures
                    if o.container == e.container and o.kind == "nto":
                        add(o)
            stem = base_key(e.name).split("_")[0]
            for o in nd.entries:
                if o.kind in ("skb",) and base_key(o.name).startswith(stem):
                    add(o)
    # a little of every kind of container, raw, to check the archive parsing
    seen_groups = set()
    for r in nd.header.records:
        g = r.name.rsplit("/", 1)[0]
        if r.size and g not in seen_groups and used + min(r.size, 1 << 20) <= budget:
            seen_groups.add(g)
            n = min(r.size, 1 << 20)
            out.writestr(f"raw/{r.name}.bin", nd.archive.read(r.sector * nicodat.SECTOR, n))
            used += n
    out.close()
    print(f"  wrote {args.output} ({os.path.getsize(args.output) >> 20} MB, {len(added)} files)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("nicodat", help="NICO.DAT (or the folder holding it)")
        p.add_argument("--cache", help="folder for the index cache (default: the output folder)")

    p = sub.add_parser("rip", help="rip models")
    common(p)
    p.add_argument("-o", "--output", default="sotc_models")
    p.add_argument("--only", help="comma-separated model names or wildcards (knight_A,e5_*)")
    p.add_argument("--lod", type=int, default=0, help="level of detail to export (0 = most detailed)")
    p.add_argument("--flat", action="store_true", help="no category folders")
    p.add_argument("--combine-maps", action="store_true",
                   help="also write one model per map cell holding all its terrain chunks")
    p.add_argument("--double-sided", action="store_true", help="make every material double-sided")
    p.add_argument("--keep-hidden", action="store_true", help="keep surfaces the game never draws")
    p.add_argument("--no-mirror", action="store_true", help="keep the game's left-handed coordinates")
    p.add_argument("--no-vertex-colors", action="store_true")
    p.add_argument("--embed-textures", action="store_true", help="put the textures inside the .bin too")
    p.add_argument("--debug", action="store_true")
    p.set_defaults(func=cmd_rip)

    p = sub.add_parser("list", help="list the archive's contents")
    common(p)
    p.add_argument("--kind", help="print the files of these kinds (nmo,nto,skb,...)")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("sample", help="write a small zip of game files for debugging sotcrip")
    common(p)
    p.add_argument("-o", "--output", default="sotc_sample.zip")
    p.add_argument("--models", help="comma-separated model names/wildcards to include")
    p.add_argument("--max-mb", type=int, default=60)
    p.set_defaults(func=cmd_sample)

    args = ap.parse_args(argv)
    if args.cmd != "rip" and not args.cache:
        args.cache = "."
    args.func(args)


if __name__ == "__main__":
    main()

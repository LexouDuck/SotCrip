#!/usr/bin/env python3
"""
sotcrip: rips the 3D models of Shadow of the Colossus (PS2) from NICO.DAT into ready-to-upload
folders, one per model, each holding the model as .obj/.mtl, .dae and .gltf/.bin with its textures
as .png.

    python sotcrip.py rip   NICO.DAT -o out            # everything
    python sotcrip.py rip   NICO.DAT -o out --only knight_A,player_A_dummy
    python sotcrip.py list  NICO.DAT                    # what is inside (names, kinds, sizes)
    python sotcrip.py rip   NICO.DAT -o out --dump sample   # a small extract for debugging sotcrip

NICO.DAT can be given as the file or the folder holding it; the European release's extra parts
(XAB, XAC, XAD, XAE) are picked up from the same folder.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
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
from skb import SkbError, parse_skb
from anb import AnbError, parse_anb
from riplib import discimage
from riplib import cli
from riplib.log import Log

VERSION = "0.1"

# ----------------------------------------------------------------------------------------------
# Index (cached: building it reads the whole archive once)


def open_game(path, tmpdir=None, log=print):
    """The archive stream of NICO.DAT (and its parts) from the file, the folder holding it or
    the game's disc image (.iso, .bin/.cue, .ecm; through riplib.discimage)."""
    try:
        return nicodat.Archive(path, tmpdir, log)
    except (OSError, discimage.DiscError) as e:
        raise SystemExit(f"error: {e}")


def open_index(path, cache_dir=None, quiet=False):
    t0 = time.time()

    def progress(i, n):
        if not quiet and (i % 200 == 0 or i == n):
            print(f"\r  indexing NICO.DAT: {i}/{n} containers", end="", flush=True)

    arch = open_game(path)
    size = arch.size
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, f".sotcrip_index_{size}.json")
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                js = json.load(f)
            if js.get("version") == VERSION and js.get("size") == size:
                nd = NicoDat.__new__(NicoDat)
                nd.archive = arch
                nd.header = nicodat.read_header(arch)
                nd.entries = [Entry(*e) for e in js["entries"]]
                nd.errors = js["errors"]
                return nd
    nd = NicoDat(arch, progress)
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

# Folder per colossus, numbered and named as on https://teamico.fandom.com/wiki/The_Colossi (the
# names are fan-made; the game has none), with the internal name prefixes of its models, effects
# and parts. boss_A uses the mammoth textures (hn_manmos_*), so it is Quadratus ("Mammoth");
# buddha_A goes with evis_A_dead_body, Malus ("Evis").
COLOSSI = [
    ("01_Valus", ("minotaur_a", "mino_a", "minoa")),
    ("02_Quadratus", ("boss_a", "mammoth")),
    ("03_Gaius", ("knight",)),
    ("04_Phaedra", ("kirin",)),
    ("05_Avion", ("bird",)),
    ("06_Barba", ("minotaur_b", "mino_b")),
    ("07_Hydrus", ("eel",)),
    ("08_Kuromori", ("yamori",)),
    ("09_Basaran", ("kame", "tortoise")),
    ("10_Dirge", ("narga",)),
    ("11_Celosia", ("leo",)),
    ("12_Pelagia", ("poseidon",)),
    ("13_Phalanx", ("snake",)),
    ("14_Cenobia", ("cerberus", "null_cerberus")),
    ("15_Argus", ("minotaur_c", "mino_c")),
    ("16_Malus", ("buddha", "evis")),
]
CHARACTER_PREFIXES = ("player", "horse", "girl", "dormin", "shaman", "guard", "guad", "baby",
                      "deer", "lizard", "eagle", "hawk", "fish", "turtle", "bat")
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
    """The colossus folder a model belongs to (its body, parts, attacks, effects), or None."""
    low = name.lower()
    for folder, prefixes in COLOSSI:
        if low.startswith(prefixes):
            return folder
    return None


def folder_for(name):
    """Category folder (relative) for a model name."""
    cell = map_cell(name)
    if cell:
        return os.path.join("MAP", cell[0])
    low = name.lower()
    if low.startswith("slow_"):             # low-detail stand-ins for map cells and places
        slow = re.match(r"slow_([a-j]\d)(_|$)", low)
        return os.path.join("MAP", slow.group(1) if slow else "slow")
    if re.search(r"(^|_)statue", low):      # the colossi's statues in the shrine, and their debris
        return "STATUE"
    col = colossus_of(name)
    if col:
        return os.path.join("COLOSSUS", col)
    if low.startswith(CHARACTER_PREFIXES):
        kind = low.split("_")[0]
        return os.path.join("CHARACTER", {"guad": "guard"}.get(kind, kind))
    if low.startswith(("op_", "demo_", "end_", "ending")) or re.match(r"op\d+_", low):
        return "CUTSCENE"
    if low.startswith("item_") or low.startswith("fruit_"):
        return "ITEM"
    if low.startswith(("sky", "cloud")):
        return "SKY"
    return "OBJECT"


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


class Skeletons:
    """Finds the skeleton (.skb) of a model: the longest skeleton name that starts the model's
    name (player_A_LV16 -> player_A, player_A_head_LV16 -> player_A_head), with enough bones for
    its skin weights, from the model's own container if it is there."""

    def __init__(self, nd):
        self.nd = nd
        self.by_key = defaultdict(list)
        for e in nd.entries:
            if e.kind == "skb":
                self.by_key[base_key(e.name)].append(e)
        self.keys = sorted(self.by_key, key=len, reverse=True)
        self.cache = {}
        self.failed = Counter()

    def _load(self, e):
        key = (e.offset, e.size)
        if key not in self.cache:
            try:
                self.cache[key] = parse_skb(self.nd.read(e), base_key(e.name))
            except (SkbError, ValueError, IndexError) as ex:
                self.failed[f"{e.name}: {ex}"] += 1
                self.cache[key] = None
        return self.cache[key]

    def find(self, model_name, container, max_bone):
        low = model_name.lower()
        for k in self.keys:
            if low != k and not low.startswith(k + "_"):
                continue
            es = sorted(self.by_key[k], key=lambda e: e.container != container)
            skel = self._load(es[0])
            if skel is not None and len(skel.bones) > max_bone:
                return skel
        return None


class Animations:
    """The animation clips (.anb) of each skeleton: anim/<skeleton>_<clip>.anb, the clip going to
    the longest skeleton name that starts it (player_A_head_* to player_A_head, not player_A),
    decoded once per skeleton."""

    def __init__(self, nd, skeleton_keys, fps):
        self.nd, self.fps = nd, fps
        self.by_skel = defaultdict(dict)
        keys = sorted(skeleton_keys, key=len, reverse=True)
        for e in nd.entries:
            if e.kind != "anb":
                continue
            stem = os.path.splitext(e.name.replace("\\", "/").rsplit("/", 1)[-1])[0]
            low = stem.lower()
            for k in keys:
                if low.startswith(k + "_"):
                    self.by_skel[k].setdefault(stem[len(k) + 1:], e)
                    break
        self.cache = {}
        self.failed = Counter()

    def clips(self, skel, mirror=True):
        key = skel.name.lower()
        if key not in self.cache:
            out = []
            for clip, e in sorted(self.by_skel.get(key, {}).items(), key=lambda kv: kv[0].lower()):
                try:
                    c = parse_anb(self.nd.read(e), clip)
                except (AnbError, ValueError, IndexError) as ex:
                    self.failed[f"{e.name}: {ex}"] += 1
                    continue
                if c.bones != len(skel.bones):
                    self.failed[f"{e.name}: {c.bones} bones, its skeleton has {len(skel.bones)}"] += 1
                    continue
                moves = {}
                if c.root is not None:
                    # the root track places the skeleton's root(s) above the model's origin
                    s = np.array([-1.0, 1.0, 1.0]) if mirror else np.ones(3)
                    for i, b in enumerate(skel.bones):
                        if b.parent < 0:
                            moves[i] = (b.pos + c.root) * s
                out.append(export.Animation(clip, np.arange(c.frames) / self.fps,
                                            mirror_rotations(c.rotations, mirror), moves))
            self.cache = {key: out}             # one skeleton's clips at a time (models are sorted)
        return self.cache[key]


def max_skin_bone(model, lod):
    top = -1
    for mesh in model.meshes:
        if mesh["lod"] == lod and mesh["skin"] is not None:
            vals, counts = mesh["skin"]
            used = np.arange(3)[None, :] < np.clip(counts, 1, 3)[:, None]
            if used.any():
                top = max(top, int(np.floor(vals[used]).max()))
    return top


def to_export_space(pos, nrm, tris, mirror=True):
    """SotC's data is left-handed (dormin mirrors X to draw it); mirror X so the model is not
    flipped in Blender & co, and reverse the winding to keep faces facing out."""
    if not mirror:
        return pos, nrm, tris
    pos = pos * np.array([-1.0, 1.0, 1.0])
    if nrm is not None:
        nrm = nrm * np.array([-1.0, 1.0, 1.0])
    return pos, nrm, tris[:, [0, 2, 1]]


MIRROR_Q = np.array([1.0, -1.0, -1.0, 1.0])


def mirror_rotations(q, mirror=True):
    """Quaternions (x, y, z, w) seen in the X-mirrored export space."""
    return q * MIRROR_Q if mirror else q


def armature_of(skel, mirror=True):
    s = np.array([-1.0, 1.0, 1.0]) if mirror else np.ones(3)
    return export.Armature([b.name for b in skel.bones], [b.parent for b in skel.bones],
                           np.array([b.pos for b in skel.bones]) * s,
                           mirror_rotations(np.array([b.rot for b in skel.bones]), mirror))


def skin_weights(skin, n, bones=None):
    """(joints (n,4), weights (n,4)) from the VU skinning data: up to 3 floats "bone index + weight"
    and the number of bones used. The odd broken value (shaman_A_head has a weight of -0.04) is
    dropped, and bone indices are kept within the skeleton's `bones`."""
    if skin is None:
        j = np.zeros((n, 4), np.int64)
        w = np.zeros((n, 4))
        w[:, 0] = 1.0
        return j, w
    vals, counts = skin
    counts = np.clip(counts, 1, 3)
    idx = np.floor(vals).astype(np.int64)
    w = vals - idx
    used = (np.arange(3)[None, :] < counts[:, None]) & (vals >= 0)
    if bones is not None:
        used &= idx < bones
    w = np.where(used, w, 0.0)
    idx = np.where(used, idx, 0)
    single = counts == 1
    w[single, 0] = np.where(used[single, 0], 1.0, 0.0)
    total = w.sum(axis=1, keepdims=True)
    # nothing left: all on the first valid bone named
    first = np.where(used.any(axis=1), idx[np.arange(n), np.argmax(used, axis=1)], 0)
    empty = total[:, 0] <= 1e-6
    idx[empty, 0] = first[empty]
    w[empty] = [1.0, 0.0, 0.0]
    total = w.sum(axis=1, keepdims=True)
    w = w / total
    idx = np.where(w > 0, idx, 0)           # glTF wants joint 0 in slots without weight
    return np.pad(idx, ((0, 0), (0, 1))), np.pad(w, ((0, 0), (0, 1)))


def place_clips(animations, armature, objects, mode):
    """Where each clip puts the model. The root tracks are in the game's coordinates, and many
    clips (cutscenes above all) place the model where the scene happens, tens of units away.
      "world"  as in the game
      "clip"   each clip starts at the model's own spot: its first frame's horizontal offset is
               removed, and its height too when that is off by more than the model's height
               (the movement within the clip is kept)
      "none"   the root stays put: everything plays in place"""
    if mode == "world":
        return list(animations)
    roots = [i for i, p in enumerate(armature.parents) if p < 0]
    ys = [p["pos"][:, 1] for _, ps in objects for p in ps if len(p["pos"])]
    height = float(np.ptp(np.concatenate(ys))) if ys else 0.0
    out = []
    for a in animations:
        moves = a.translations
        if mode == "none":
            moves = {i: armature.local_pos[i][None] for i in roots}
        elif moves and roots[0] in moves:
            rest = armature.local_pos[roots[0]]
            first = np.asarray(moves[roots[0]][0])
            off = np.array([first[0] - rest[0], 0.0, first[2] - rest[2]])
            if abs(first[1] - rest[1]) > height:
                off[1] = first[1] - rest[1]
            moves = {i: np.asarray(t) - off for i, t in moves.items()}
        out.append(export.Animation(a.name, a.times, a.rotations, moves))
    return out


def build_ripped(name, models, lib, opts, comment="", skeleton=None, animations=()):
    """models: [(nmo Model, container, offset)] combined into one Ripped. With a skeleton, the
    model is rigged (and the animations, export.Animation, are added)."""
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
            tname = model.textures[tidx][0] if 0 <= tidx < len(model.textures) else ""
            # one material per surface name and texture, so the chunks of a combined map cell
            # share their materials instead of repeating them
            t2idx = surf.tex2 if surf is not None and surf.texmode == 2 and mesh.get("uv2") is not None else -1
            t2name = model.textures[t2idx][0] if 0 <= t2idx < len(model.textures) else ""
            tex2 = texs[t2idx] if t2name else None
            lit = mesh["nrm"] is not None
            mkey = (mname, base_key(tname), surf.blend if surf is not None else None, tex is None,
                    base_key(t2name) if tex2 is not None else "", lit)
            if mkey not in materials:
                blend = surf.blend if surf is not None else None
                kind = tex.alpha_kind if tex is not None else "opaque"
                if not blend and kind == "blend":
                    blend = "alpha"
                cutout = not blend and kind == "cutout"
                materials[mkey] = dict(
                    name=mname, texture=tex, blend=blend, cutout=cutout,
                    png=export.safe_name(base_key(tname) or mname) + ".png",
                    two_sided=opts.double_sided or bool(blend) or cutout,
                    # second texture drawn over the first with uv2 (cracks, scratches, detail)
                    overlay=tex2, overlay_png=export.safe_name(base_key(t2name)) + ".png" if tex2 is not None else None,
                    # lit by the game's lights (has normals); terrain and sky carry their
                    # lighting in their vertex colours instead
                    lit=lit)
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
            prim = dict(material=mkey, pos=pos, nrm=nrm, uv=mesh["uv"], col=col, tris=tris,
                        uv2=mesh.get("uv2") if tex2 is not None else None)
            if skeleton is not None:
                prim["joints"], prim["weights"] = skin_weights(mesh["skin"], len(pos), len(skeleton.bones))
            prims_by_obj[model.name if len(models) > 1 else name].append(prim)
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
                uv2=np.vstack([p["uv2"] if p["uv2"] is not None else np.zeros((len(p["pos"]), 2)) for p in ps])
                if any(p["uv2"] is not None for p in ps) else None,
                col=np.vstack([p["col"] if p["col"] is not None else np.ones((len(p["pos"]), 4))
                               for p in ps]) if col_any else None,
                tris=np.vstack([p["tris"] + o for p, o in zip(ps, off)])))
            if skeleton is not None:
                out[-1]["joints"] = np.vstack([p["joints"] for p in ps])
                out[-1]["weights"] = np.vstack([p["weights"] for p in ps])
        objects.append((oname, out))
    used = {p["material"] for _, ps in objects for p in ps}
    materials = {k: v for k, v in materials.items() if k in used}
    armature = None
    if skeleton is not None:
        armature = armature_of(skeleton, not opts.no_mirror)
        # skeletons have their root (the hips) at the origin, leaving the rest pose half
        # underground: lift it so its lowest point is on the ground, as the animations' root
        # tracks place it in the game
        ys = [p["pos"][:, 1].min() for _, ps in objects for p in ps if len(p["pos"])]
        lift = -min(ys) if ys else 0.0
        if lift:
            for _, ps in objects:
                for p in ps:
                    p["pos"] = p["pos"] + [0.0, lift, 0.0]
            pos = armature.local_pos.copy()
            for i, parent in enumerate(armature.parents):
                if parent < 0:
                    pos[i, 1] += lift
            armature = export.Armature(armature.names, armature.parents, pos, armature.local_rot)
        animations = place_clips(animations, armature, objects, getattr(opts, "root_motion", "clip"))
        # a one-frame clip of the rest pose, first in alphabetical order, to get back to it
        # (it keys every bone, so it also resets whatever another clip left behind)
        roots = {i: armature.local_pos[i][None] for i, p in enumerate(armature.parents) if p < 0}
        animations = [export.Animation("_default", np.zeros(1), armature.local_rot[None], roots)] + \
            list(animations)
    return export.Ripped(name, materials, objects, comment, armature, animations)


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


DUMPS = {"files": "every named file of NICO.DAT, in <container>/ folders",
         "sample": "sotc_sample.zip, a small zip of game files for debugging sotcrip, see --sample-models"}


def dump(args, dumps):
    if "files" in dumps:
        nd = open_index(args.nicodat, args.cache or args.output)
        dest = cli.dump_folder(args.output, "files")
        for e in nd.entries:
            target = os.path.join(dest, *e.container.split("/"), *e.name.replace("\\", "/").split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(nd.read(e))
        print(f"  {len(nd.entries)} files written to {dest}")
        nd.close()
    if "sample" in dumps:
        dump_sample(args, os.path.join(cli.dump_folder(args.output, "sample"), "sotc_sample.zip"))


def cmd_rip(args):
    dumps = cli.dump_kinds(args, DUMPS)
    if dumps:
        dump(args, dumps)
        return
    log = args.log = Log()
    nd = open_index(args.nicodat, args.cache or args.output)
    lib = Library(nd)
    skels = Skeletons(nd)
    anims = Animations(nd, skels.keys, args.fps) if args.anims != "none" else None
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    log.info("  finding the distinct models...")
    models = unique_models(nd, only)
    log.info(f"  {len(models)} models to rip")
    os.makedirs(args.output, exist_ok=True)
    manifest = []
    errors = []
    written = []
    map_parts = defaultdict(list)
    for name, entries in models:
        e = entries[0]
        sname = export.safe_name(name)
        try:
            m = parse_nmo(nd.read(e), name)
        except (NmoError, ValueError, IndexError) as ex:
            log.warn(f"{name} ({e.container}): {ex}")
            continue
        cell = map_cell(name)
        if cell and args.combine_maps:
            map_parts[cell[0]].append((m, e))
        try:
            skel = None
            top = max_skin_bone(m, args.lod)
            if top >= 0 and not args.no_rig:
                skel = skels.find(name, e.container, top)
            clips = anims.clips(skel, not args.no_mirror) if skel is not None and anims else []
            rip = build_ripped(sname, [(m, e.container, e.offset)], lib, args,
                               comment=f"NICO.DAT {e.container} {e.name}", skeleton=skel,
                               animations=clips)
            v, t = rip.counts()
            if t == 0:
                log.warn(f"{name} ({e.container}): no triangles at LOD {args.lod}")
                continue
            folder = os.path.join(args.output, folder_for(name) if not args.flat else "", sname)
            model = export.write_all(folder, rip, args.embed_textures, formats(args))
            written.append(os.path.join(folder, f"{sname}.gltf"))
            log.model(os.path.relpath(folder, args.output).replace(os.sep, "/"), e.name, model)
            missing = sum(1 for k in rip.materials.values() if k["texture"] is None)
            manifest.append([os.path.relpath(folder, args.output), name, e.container, str(len(entries)),
                             str(v), str(t), str(len(rip.textures())), str(missing),
                             f"{m.lod_count}", skel.name if skel else "", str(len(clips)),
                             "; ".join(m.warnings[:3])])
        except Exception as ex:      # keep going: one bad model must not stop the batch
            log.fail(f"{name} ({e.container})", ex)
            if args.debug:
                traceback.print_exc()
    if args.combine_maps:
        combine_maps(args, map_parts, lib, manifest, errors, written)
    if args.blend:
        errors += make_blends(args, written)
        if args.no_gltf:                    # only written for Blender to read
            for p in written:
                for f in (p, os.path.splitext(p)[0] + ".bin"):
                    if os.path.exists(f):
                        os.remove(f)
    with open(os.path.join(args.output, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("folder\tname\tcontainer\tcopies\tvertices\ttriangles\ttextures\tuntextured_materials\tlod_count\tskeleton\tanimations\tnotes\n")
        for row in manifest:
            f.write("\t".join(row) + "\n")
    # problems met along the way, counted rather than printed one by one
    log.warnings += errors
    log.warnings += [f"texture {k}: {n}x" for k, n in lib.failed.most_common()]
    log.warnings += [f"skeleton {k}: {n}x" for k, n in skels.failed.most_common()]
    log.warnings += [f"animation {k}: {n}x" for k, n in (anims.failed.most_common() if anims else [])]
    log.warnings += [f"container {line}" for line in nd.errors]
    log.done(args.output)


def formats(args):
    """The model formats to write (the glTF is also needed to make the .blend files)."""
    out = [f for f in export.FORMATS if not getattr(args, f"no_{f}", False)]
    if args.blend and "gltf" not in out:
        out.append("gltf")
    return tuple(out)


def make_blends(args, gltfs):
    """Turn the written .gltf files into .blend files (blend.py), with Blender's Python module if
    it is installed here, else with the blender program. Returns error lines."""
    if not gltfs:
        return []
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        import bpy                          # pip install bpy (the version for this Python)
    except ImportError:
        bpy = None
    if bpy is not None and not args.blender:
        import blend
        print(f"  writing {len(gltfs)} .blend files...")
        return [f"blend\t{e}" for e in blend.convert_all(
            bpy, gltfs, lambda i, n: print(f"\r  {i}/{n} .blend files", end="", flush=True))]
    exe = args.blender or shutil.which("blender")
    if not exe:
        print("  no .blend files: Blender was not found (install Blender and put it on the PATH, "
              "give --blender PATH, or pip install bpy)")
        return ["blend\tBlender not found: no .blend files written"]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(os.path.abspath(p) for p in gltfs))
        listfile = f.name
    print(f"  writing {len(gltfs)} .blend files with {exe}...")
    try:
        proc = subprocess.run([exe, "--background", "--factory-startup", "--python",
                               os.path.join(here, "blend.py"), "--", listfile],
                              capture_output=True, text=True, errors="replace")
    finally:
        os.unlink(listfile)
    errs = [f"blend\t{line[6:]}" for line in proc.stdout.splitlines() if line.startswith("ERROR\t")]
    if proc.returncode:
        errs.append(f"blend\tBlender exited with code {proc.returncode}: {proc.stderr.strip()[-500:]}")
    return errs


def combine_maps(args, map_parts, lib, manifest, errors, written):
    """One extra model per map cell holding all its chunks (both layers). Chunks are stored in
    world coordinates, so they line up as they are."""
    for cell, parts in sorted(map_parts.items()):
        if len(parts) < 2:
            continue
        name = f"map_{cell}"
        rip = build_ripped(name, [(m, e.container, e.offset) for m, e in parts], lib, args,
                           comment=f"all {len(parts)} terrain chunks of map cell {cell}")
        folder = os.path.join(args.output, "MAP", "_COMBINED", name)
        model = export.write_all(folder, rip, args.embed_textures, formats(args))
        args.log.model(os.path.relpath(folder, args.output).replace(os.sep, "/"), f"map cell {cell}", model)
        written.append(os.path.join(folder, f"{name}.gltf"))
        v, t = rip.counts()
        manifest.append([os.path.relpath(folder, args.output), name, "-", str(len(parts)), str(v), str(t),
                         str(len(rip.textures())), "", "", "", "", "combined map cell"])


SAMPLE_MODELS = ["knight_A", "minotaur_A", "bird_A", "boss_A", "girl_A", "player_A_dummy", "player_A*",
                 "horse_A*", "sky_x", "fruit_A", "item_boss_eye", "dormin_A", "arena_arena_m01_m0[12]_lyr*",
                 "e5_e5_m01_m0[12]_lyr*", "a1_oh_m01_m01_lyr*"]


def dump_sample(args, output):
    """--dump sample: a small zip for debugging: the archive header, a listing of every file
    (with its first bytes), a few models of each kind and the textures, skeletons and
    animations that go with them."""
    try:
        nd = open_index(args.nicodat, args.cache)
    except Exception as ex:
        # the archive itself did not parse: send its start so the header can be looked at
        arch = open_game(args.nicodat)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as out:
            out.writestr("start_of_nicodat.bin", arch.read(0, min(arch.size, 8 << 20)))
            out.writestr("error.txt", f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}\n"
                         f"parts: {arch.paths} sizes: {arch.sizes}\n")
        print(f"  NICO.DAT did not parse ({ex}); wrote its first 8 MB to {output} instead")
        return
    budget = args.sample_max_mb << 20
    out = zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED)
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
    for pat in (args.sample_models.split(",") if args.sample_models else SAMPLE_MODELS):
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
                if o.kind in ("skb", "weightinfo") and base_key(o.name).startswith(stem):
                    add(o)
            # a few animations of each kind of size, short and long
            anbs = sorted((o for o in nd.entries if o.kind == "anb" and base_key(o.name).startswith(stem + "_")),
                          key=lambda o: o.size)
            for o in anbs[::max(1, len(anbs) // 8)][:8]:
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
    print(f"  wrote {output} ({os.path.getsize(output) >> 20} MB, {len(added)} files)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("nicodat", help="NICO.DAT, the folder holding it, or the game's disc image "
                                       "(.iso, .bin/.cue, .bin.ecm)")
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
    p.add_argument("--no-rig", action="store_true", help="no skeletons: plain meshes in their rest pose")
    p.add_argument("--anims", choices=("all", "none"), default="all",
                   help="put every animation of a rigged model's skeleton in its glTF (default), or none")
    p.add_argument("--fps", type=float, default=30.0, help="animation frame rate (default 30)")
    p.add_argument("--root-motion", choices=("clip", "world", "none"), default="clip",
                   help="clip: every clip starts at the model's spot (default); world: where the "
                        "game puts it (cutscenes far away); none: everything in place")
    p.add_argument("--embed-textures", action="store_true", help="put the textures inside the .bin too")
    p.add_argument("--no-gltf", action="store_true", help="no .gltf/.bin files")
    p.add_argument("--no-dae", action="store_true", help="no .dae files")
    p.add_argument("--no-obj", action="store_true", help="no .obj/.mtl files")
    p.add_argument("--blend", action="store_true",
                   help="also write a .blend per model (needs Blender, or its bpy module)")
    p.add_argument("--blender", help="the Blender program to use for --blend (default: on the PATH)")
    p.add_argument("--debug", action="store_true")
    cli.add_dump(p, DUMPS)
    p.add_argument("--sample-models", help="with --dump sample: comma-separated model names/wildcards to include")
    p.add_argument("--sample-max-mb", type=int, default=60, help="with --dump sample: its size limit (default 60)")
    p.set_defaults(func=cmd_rip)

    p = sub.add_parser("list", help="list the archive's contents")
    common(p)
    p.add_argument("--kind", help="print the files of these kinds (nmo,nto,skb,...)")
    p.set_defaults(func=cmd_list)

    args = ap.parse_args(argv)
    if args.cmd != "rip" and not args.cache:
        args.cache = "."
    args.func(args)


if __name__ == "__main__":
    main()

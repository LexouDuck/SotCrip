# sotcrip — 3D model ripper for Shadow of the Colossus (PS2)

Rips the 3D models of the PlayStation 2 *Shadow of the Colossus* from its `NICO.DAT` archive into
ready-to-upload folders, one per model, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | glTF 2.0: skeleton, animations, vertex colours, both UV sets |
| `<name>.glb` | with `--formats glb`: the same in one binary glTF file |
| `<name>.dae` | with `--formats dae`: COLLADA 1.4.1: skeleton, vertex colours, both UV sets |
| `<name>.obj` / `.mtl` | with `--formats obj`: Wavefront OBJ (vertex colours as `v x y z r g b`) |
| `<name>.blend` | with `--formats blend`: Blender scene with the skeleton, every animation as an action, and materials rebuilt as shader nodes |
| `<texture>.png` | the textures, named as in the game, shared by all the formats |

plus a `manifest.tsv` listing every model (folder, name, where it came from, vertex / triangle /
texture counts) and a `warnings.txt` for anything that could not be read.

No GUI needed: plain Python 3.9+ with `numpy` and `Pillow` (and Blender for the `.blend` files).

> **Status:** checked on a sample of real files from the US `NICO.DAT` (Wander, Agro, Mono,
> Dormin, five colossi, the sky, map chunks of e5, a1 and the first colossus's arena): every model
> and texture in it decodes, the triangle strips add up exactly to the counts the files declare,
> and the textures come out unscrambled; the skeletons sit where their skin weights say they
> should, and 120 real animation clips of 10 characters decode into sound poses. Not yet run over
> the whole archive in one go.

## What it rips

Everything 3D in the game is an `.nmo` model with `.nto` textures inside `NICO.DAT` (about 5,200
distinct models on the US disc):

| folder | what |
|---|---|
| `COLOSSUS/NN_Name` | the 16 colossi, numbered and named as on the [Team Ico wiki](https://teamico.fandom.com/wiki/The_Colossi), with their parts, armour, weapons, attacks and effects, dead bodies (`knight_A`, `eel_pulse_*`, `null_cerberus_armor_*`...) |
| `STATUE` | the colossi's statues in the Shrine of Worship, and their debris |
| `CHARACTER/<kind>` | Wander (`player_*`), Agro (`horse_*`), Mono (`girl_*`), Dormin, Lord Emon and his men... |
| `MAP/<cell>` | the world's terrain, in chunks: `e5_e5_m01_m01_lyr0` is map cell e5, chunk (-1, -1), layer 0. A cell is a square of the 10 x 10 world grid (a0...j9) or a named place (`arena`, `kirins_hill`, `leos_cave`, `sanctuary`...): 100 cells, up to 72 chunks each (6 x 6 chunks, 2 layers). Also the low-detail stand-ins for distant cells (`slow_e5`; others in `MAP/slow`) |
| `ITEM`, `SKY`, `CUTSCENE`, `OBJECT` | fruit, lizard tails, the sky domes, cutscene sets, props, doors, bridges, trees... |

Only the most detailed level of detail is exported (`--lod N` for another), and surfaces the game
flags as never drawn are left out (`--keep-hidden` keeps them).

`--combine-maps` also writes one model per map cell holding all its terrain chunks
(`MAP/_COMBINED/map_e5`); the chunks are stored in world coordinates, so they line up.

### Things to know about the output

- **Facing.** The game draws everything double-sided, and the triangle strips it stores start with
  an arbitrary winding. Characters, colossi and props have vertex normals, which set the facing
  of every triangle. Map terrain and the sky have none: their triangles are made consistent with
  their neighbours and turned to face up (terrain) or inwards (sky), and their materials are
  exported double-sided.
- **Shading.** Characters, colossi and props are lit by the game's lights (they have normals), so
  their materials are lit. Terrain and the sky have their lighting baked into their vertex
  colours, so theirs are unlit, with the vertex colours multiplied in.
- **Transparency** comes from the texture's alpha: opaque, cutout (alpha mask: foliage, hair...)
  or blended (clouds, fur shells, cracks); additive surfaces (caustics, glows) are blended at half
  strength in glTF, which has no additive mode, and added as emission in the `.blend`.
- **Vertex colours** hold the terrain's baked lighting (PS2 scale: 0x80 = 1.0, clamped to 1).
  Terrain looks rather dark with them (median around 0.3); how the game brightens it is not
  worked out yet. `--no-vertex-colors` leaves them out.
- **Two-texture surfaces** (a colossus's stone with its cracks and scratches, terrain with its
  detail layer) have a second UV set and a second texture, drawn over the first by its alpha. The
  `.blend` layers them as the game does; glTF and COLLADA carry both UV sets and both textures
  but show only the first (each glTF material notes its overlay in `extras.sotcrip`); the OBJ has
  only the first.

### Blender files

`--formats blend` writes a `.blend` per model. It needs either Blender's Python module
(`pip install bpy`, the version made for your Python) or Blender itself (found on the PATH, or
given with `--blender "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"`). Blender
imports the `.gltf` and sotcrip rebuilds each material as shader nodes (`riplib/blend.py`, the same
in every *rip script, runs Blender once for the whole rip; sotcrip's `blend.py` is its hook): the overlay texture over
the base one, vertex colours, lit or unlit shading, additive glows, alpha clip or blending. Textures
are linked with relative paths to the PNGs next to the `.blend`. To convert models ripped
earlier: `blender --background --factory-startup --python blend.py -- sotc_models`.

### Rigging and animations

Characters and colossi come out rigged: the `.gltf`, `.dae` and `.blend` hold the skeleton (from the `.skb`
whose name starts the model's, e.g. `player_A.skb` for `player_A_LV16`) and the skin weights,
and the `.gltf` and `.blend` also hold every animation of that skeleton (`anim/player_A_*.anb`: about 690
clips for Wander, 170 for Agro), named after the clips, at 30 frames per second. The `.obj` is
the rest pose. Models sharing a skeleton (Wander's outfits and damage levels...) each get the
whole set of clips.

| option | |
|---|---|
| `--no-bones` | no skeletons: plain meshes in their rest pose, without animations |
| `--anims none` | rigged, but without the animations |
| `--fps N` | play the animations at N frames per second (default: 30, the game's) |
| `--root-motion clip` | (default) every clip starts at the model's own spot, keeping the movement within it |
| `--root-motion world` | clips place the model where the game does: cutscenes often put it tens of units away |
| `--root-motion none` | the root never moves: everything plays in place |

Each clip moves the skeleton's root as the game does (walking forward, galloping, climbing,
bobbing), and rigged models are lifted so they stand on the ground in their rest pose too. The game
places many clips in its world (Mono 94 units up in an ending cutscene, Hydrus 72 units out): by
default each clip is moved back to start at the model's spot (see `--root-motion`). Every rigged
model also gets a one-frame `_default` clip of its rest pose, first in alphabetical order.
Clips named `*_add_*` are ones the game layers over others for a few bones (hit reactions,
head turns); they are whole poses, so they play fine on their own.

Not included: the skeletons' helper points (`OptBone_*`: IK targets, weapon and camera anchors),
whose attachment is not worked out, and animations of objects and cameras (`objanim_*`,
`camera_*`).

## Install

```
pip install numpy pillow
```

## Usage

Give the game's disc image (`.iso`, or `.bin`/`.cue`, `.bin.ecm`), or copy `NICO.DAT` off the disc
(for the European release also `XAB`, `XAC`, `XAD`, `XAE`, next to it).

```
python sotcrip.py "Shadow of the Colossus (USA).iso" -o sotc_models
python sotcrip.py NICO.DAT -o sotc_models
python sotcrip.py NICO.DAT -o out --only knight_A,player_A*     # model names or wildcards
python sotcrip.py NICO.DAT -o out --combine-maps
python sotcrip.py NICO.DAT -o out --formats gltf,blend            # also .blend files
python sotcrip.py NICO.DAT --list                               # what would be ripped
python sotcrip.py NICO.DAT --list --kind nmo                    # what is inside
python sotcrip.py NICO.DAT -o out --dump sample                 # small extract for debugging (out/_dump/sample/)
```

(`sotcrip.py rip ...` and `sotcrip.py list ...`, the old commands, still work.) The first run
reads the whole archive once to index it (a minute or two) and caches the index in the
output folder.

| option | |
|---|---|
| `--lod N` | export level of detail N instead of 0 (the most detailed) |
| `--flat` | no category folders |
| `--double-sided` | make every material double-sided |
| `--no-mirror` | keep the game's left-handed coordinates (by default X is mirrored so models are not flipped in Blender & co.) |
| `--no-vertex-colors` | leave out the vertex colours (the terrain's baked lighting) |
| `--formats LIST` | what to write for each model, comma-separated: `gltf` (`.gltf` + `.bin`), `glb`, `dae`, `obj`, `blend` (see "Blender files"); `none` for the textures only. Default: `gltf` (`--format` is the same option) |
| `--blender PATH` | the Blender program that makes the `.blend` files of `--formats blend` (default: `$BLENDER`, `blender` on the PATH, or the usual install folders) |
| `--tmp DIR` | folder for temporary files (decoded `.ecm` disc images, Blender's job lists...; default: the system's temporary folder) |
| `--embed-textures` | also put the textures inside the `.bin` |
| `--dump KINDS` | instead of ripping, write these (comma-separated) to `<out>/_dump/<kind>/` and stop: `files` (every named file of `NICO.DAT`, in folders by container), `sample` (`sotc_sample.zip`, a small zip of game files for debugging sotcrip; `--sample-models` and `--sample-max-mb` choose what goes in) |
| `--list` | list the models that would be ripped (folder, `.nmo` file), write nothing and stop; with `--kind nmo,nto,...`, list the archive's files of those kinds instead |
| `-v`, `--verbose` | print more: what is being done, details, and a traceback for each model that fails |

## How it works

| module | |
|---|---|
| `nicodat.py` | `NICO.DAT`'s header (segment types, maps, records) and the bundles of named files in its containers |
| `xff.py` | the XFF relocatable-object wrapper every data file comes in |
| `nto.py` | `NTO2` textures: 4/8-bit paletted (CSM1 palette order) and 32-bit, swizzled or not, PS2 alpha |
| `nmo.py` | `NMO` models: texture list, surfaces, draw packets, and their VIF vertex streams (positions, normals, UVs, colours, skin weights) |
| `skb.py` | `SKB` skeletons: bone hierarchy and rest pose |
| `anb.py` | `ANB` animations: per-bone rotation tracks in their five packings, and the root track |
| `blend.py` | the `.blend` files: after Blender imported the glTF (`riplib/blend.py`), the materials are rebuilt as shader nodes |
| `export.py` | a ripped model as the riplib model (`riplib/model.py`), which `riplib/export.py` writes as glTF, COLLADA and OBJ |
| `riplib/` | code shared by every *rip script (FF8rip, FF9rip, FFTrip, CvSotNrip, MGSrip, MPHDSrip, SotCrip, SC2rip; the same files in each): `discimage.py` + `ecm.py` read disc images (`.iso`/`.cue`/`.bin`/`.bin.ecm`), `ndsrom.py` DS ROMs; `model.py` is the model every ripper builds before writing files (nodes, meshes, skins, materials, animations), which `export.py` writes as glTF, GLB, COLLADA and OBJ |
| `tools/make_synthetic.py` | builds a fake `NICO.DAT` for testing |

## Credits

- [dormin](https://github.com/Lenbok/dormin) by malc, Mikael Kalms et al.: the first `.nmo`, `.nto`, `.skb` and `.anb` decoders, and how the skin, skeleton and animations fit together.
- [SOTC-Translate-PS2-PS3](https://github.com/cobra838/SOTC-Translate-PS2-PS3): the layout of `NICO.DAT`'s bundles and the NTO header fields.
- [sotc-decomp](https://github.com/TheRealestNwah/sotc-decomp): `NICO.DAT`'s header, the `xff2` format, and the root track of animations (decompiled `func_00031DB8`).
- [celosia](https://github.com/HenryKun55/celosia): notes on the model header, surfaces and draw packets.
- Sparky's PS2 swizzle code, via dormin.

## License

GPL-3.0

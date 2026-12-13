# sotcrip — 3D model ripper for Shadow of the Colossus (PS2)

Rips the 3D models of the PlayStation 2 *Shadow of the Colossus* from its `NICO.DAT` archive into
ready-to-upload folders, one per model, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | glTF 2.0, unlit materials, vertex colours |
| `<name>.dae` | COLLADA 1.4.1 |
| `<name>.obj` / `.mtl` | Wavefront OBJ (vertex colours as `v x y z r g b`) |
| `<texture>.png` | the textures, named as in the game, shared by all three formats |

plus a `manifest.tsv` listing every model (folder, name, where it came from, vertex / triangle /
texture counts) and an `errors.txt` for anything that could not be read.

No GUI and no Blender needed: plain Python 3.9+ with `numpy` and `Pillow`.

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
| `Colossi/NN_Name` | the 16 colossi and their parts, weapons, dead bodies, statues (`knight_A`, `minotaur_A`...) |
| `Characters/<kind>` | Wander (`player_*`), Agro (`horse_*`), Mono (`girl_*`), Dormin, Lord Emon and his men... |
| `Map/<cell>` | the world's terrain, in chunks: `e5_e5_m01_m01_lyr0` is map cell e5, chunk (-1, -1), layer 0. A cell is a square of the 10 x 10 world grid (a0...j9) or a named place (`arena`, `kirins_hill`, `leos_cave`, `sanctuary`...): 100 cells, up to 72 chunks each (6 x 6 chunks, 2 layers) |
| `Items`, `Sky`, `Cutscenes`, `Objects` | fruit, lizard tails, the sky domes, cutscene sets, props, doors, bridges, trees... |

Only the most detailed level of detail is exported (`--lod N` for another), and surfaces the game
flags as never drawn are left out (`--keep-hidden` keeps them).

`--combine-maps` also writes one model per map cell holding all its terrain chunks
(`Map/_combined/map_e5`); the chunks are stored in world coordinates, so they line up.

### Things to know about the output

- **Facing.** The game draws everything double-sided, and the triangle strips it stores start with
  an arbitrary winding. Characters, colossi and props have vertex normals, which set the facing
  of every triangle. Map terrain and the sky have none: their triangles are made consistent with
  their neighbours and turned to face up (terrain) or inwards (sky), and their materials are
  exported double-sided.
- **Transparency** comes from the texture's alpha: opaque, cutout (alpha mask: foliage, hair...)
  or blended (clouds, fur shells, cracks); additive surfaces (caustics, glows) are blended at half
  strength, as glTF has no additive mode.
- **Vertex colours** hold the terrain's baked lighting (PS2 scale: 0x80 = 1.0, clamped to 1).
  Terrain looks rather dark with them (median around 0.3); how the game brightens it is not
  worked out yet. `--no-vertex-colors` leaves them out.
- **Multi-texture surfaces** (a colossus's skin with its cracks, the lake's caustics) are exported
  with their base texture.

### Rigging and animations

Characters and colossi come out rigged: the `.gltf` and `.dae` hold the skeleton (from the `.skb`
whose name starts the model's, e.g. `player_A.skb` for `player_A_LV16`) and the skin weights,
and the `.gltf` also holds every animation of that skeleton (`anim/player_A_*.anb`: about 690
clips for Wander, 170 for Agro), named after the clips, at 30 frames per second. The `.obj` is
the rest pose. Models sharing a skeleton (Wander's outfits and damage levels...) each get the
whole set of clips.

| option | |
|---|---|
| `--no-rig` | plain meshes in their rest pose |
| `--anims none` | rigged, but without the animations |
| `--fps N` | animation frame rate (default 30) |

Animations play in place: the bones rotate, but the root does not move (no walking forward, no
bobbing up and down), as the packing of the root's position track is not worked out yet.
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

Copy `NICO.DAT` off the disc (for the European release also `XAB`, `XAC`, `XAD`, `XAE`, next to it).

```
python sotcrip.py rip NICO.DAT -o sotc_models
python sotcrip.py rip NICO.DAT -o out --only knight_A,player_A*     # model names or wildcards
python sotcrip.py rip NICO.DAT -o out --combine-maps
python sotcrip.py list NICO.DAT --kind nmo                           # what is inside
python sotcrip.py sample NICO.DAT -o sotc_sample.zip                 # small extract for debugging
```

The first run reads the whole archive once to index it (a minute or two) and caches the index in the
output folder.

| option | |
|---|---|
| `--lod N` | export level of detail N instead of 0 (the most detailed) |
| `--flat` | no category folders |
| `--double-sided` | make every material double-sided |
| `--no-mirror` | keep the game's left-handed coordinates (by default X is mirrored so models are not flipped in Blender & co.) |
| `--no-vertex-colors` | leave out the vertex colours (the terrain's baked lighting) |
| `--embed-textures` | also put the textures inside the `.bin` |

## How it works

| module | |
|---|---|
| `nicodat.py` | `NICO.DAT`'s header (segment types, maps, records) and the bundles of named files in its containers |
| `xff.py` | the XFF relocatable-object wrapper every data file comes in |
| `nto.py` | `NTO2` textures: 4/8-bit paletted (CSM1 palette order) and 32-bit, swizzled or not, PS2 alpha |
| `nmo.py` | `NMO` models: texture list, surfaces, draw packets, and their VIF vertex streams (positions, normals, UVs, colours, skin weights) |
| `skb.py` | `SKB` skeletons: bone hierarchy and rest pose |
| `anb.py` | `ANB` animations: per-bone rotation tracks in their five packings |
| `export.py` | glTF, COLLADA and OBJ writers (from CvSotNrip) |
| `tools/make_synthetic.py` | builds a fake `NICO.DAT` for testing |

## Credits

- [dormin](https://github.com/Lenbok/dormin) by malc, Mikael Kalms et al.: the first `.nmo`, `.nto`, `.skb` and `.anb` decoders, and how the skin, skeleton and animations fit together.
- [SOTC-Translate-PS2-PS3](https://github.com/cobra838/SOTC-Translate-PS2-PS3): the layout of `NICO.DAT`'s bundles and the NTO header fields.
- [sotc-decomp](https://github.com/TheRealestNwah/sotc-decomp): `NICO.DAT`'s header and the `xff2` format.
- [celosia](https://github.com/HenryKun55/celosia): notes on the model header, surfaces and draw packets.
- Sparky's PS2 swizzle code, via dormin.

## License

GPL-3.0

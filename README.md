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

> **Status: first version, written without the game data at hand.** The archive reader, texture
> decoder and model decoder follow the formats as documented by earlier projects (see *Credits*),
> and the whole pipeline is tested on a synthetic archive (`tools/make_synthetic.py`), but not yet
> on the real `NICO.DAT`. Run `python sotcrip.py sample NICO.DAT` and send the zip it makes to get
> it checked and tuned on real files.

## What it rips

Everything 3D in the game is an `.nmo` model with `.nto` textures inside `NICO.DAT` (about 5,200
distinct models on the US disc):

| folder | what |
|---|---|
| `Colossi/NN_Name` | the 16 colossi and their parts, weapons, dead bodies, statues (`knight_A`, `minotaur_A`...) |
| `Characters/<kind>` | Wander (`player_*`), Agro (`horse_*`), Mono (`girl_*`), Dormin, Lord Emon and his men... |
| `Map/<area>` | the world's terrain chunks (`e5_e5_m01_m01_lyr0`: map cell e5, chunk (-1, -1), layer 0) and the colossus arenas (`arena_*`, `temple_*`, `canyon_*`...) |
| `Items`, `Sky`, `Cutscenes`, `Objects` | fruit, lizard tails, the sky domes, cutscene sets, props, doors, bridges, trees... |

Only the most detailed level of detail is exported (`--lod N` for another), and surfaces the game
flags as never drawn are left out (`--keep-hidden` keeps them).

`--combine-maps` also writes one model per map cell holding all its terrain chunks
(`Map/_combined/map_e5`), if the chunks turn out to be stored in world coordinates.

### Not (yet) included

Skeletons and animations (`.skb` / `.anb`): the models come out in their rest pose, unrigged.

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
| `export.py` | glTF, COLLADA and OBJ writers (from CvSotNrip) |
| `tools/make_synthetic.py` | builds a fake `NICO.DAT` for testing |

## Credits

- [dormin](https://github.com/Lenbok/dormin) by malc, Mikael Kalms et al.: the first `.nmo`, `.nto`, `.skb` and `.anb` decoders.
- [SOTC-Translate-PS2-PS3](https://github.com/cobra838/SOTC-Translate-PS2-PS3): the layout of `NICO.DAT`'s bundles and the NTO header fields.
- [sotc-decomp](https://github.com/TheRealestNwah/sotc-decomp): `NICO.DAT`'s header and the `xff2` format.
- [celosia](https://github.com/HenryKun55/celosia): notes on the model header, surfaces and draw packets.
- Sparky's PS2 swizzle code, via dormin.

## License

GPL-3.0

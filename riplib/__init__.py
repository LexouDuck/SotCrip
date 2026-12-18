"""
riplib - the code every *rip script shares (FF8rip, FF9rip, FFTrip, CvSotNrip, MGSrip,
MPHDSrip, SotCrip, SC2rip). Each repo holds an identical copy of this folder (SC2rip, which
converts its models in Blender, only of the modules it uses): change it in one, copy it to
the others.

  discimage.py   disc images (.cue/.bin/.iso/.ecm) through ISO9660
  ecm.py         .ecm decoder, used by discimage
  ndsrom.py      Nintendo DS ROMs (.nds), same interface as discimage
  model.py       the model every ripper builds (a small glTF-like scene graph)
  export.py      writes a model as .gltf/.bin, .glb, .dae, .obj and the PNG textures
  blend.py       .blend files, made by Blender from the glTFs (one Blender run per rip)
  log.py         the console output: one row per model, warnings, totals
  cli.py         the command-line options every ripper shares
"""

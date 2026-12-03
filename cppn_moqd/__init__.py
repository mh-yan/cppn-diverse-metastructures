"""CPPN-based multi-objective quality-diversity design of structures.

Entry point: python -m cppn_moqd sym4 | sym_rotate | thermo   (see run.py)
  cppn/           CPPN genome and its batched evaluation
  evolution/      multi-objective quality-diversity neuroevolution and the process pool
  archive/        CVT archive and the autoencoder behavior descriptor
  geometry/       point clouds, contours, meshes (template or mmg2d) and connectivity checks
  surrogate/      online multi-fidelity surrogate and learned behavior descriptor
  metamaterial/   periodic homogenization (metamaterial examples)
  thermoelastic/  finite element model, decoding and reproduction of the thermoelastic example
"""

<div align="center">

# Diversity-driven generation of meta-structures via multi-objective neuroevolution

Maohua Yan<sup>1,2</sup>, Zhaohe Dai<sup>2</sup>, Zhilang Zhang<sup>1</sup>, Zhi X. Chen<sup>2</sup>, Ke Liu<sup>1</sup>

<sup>1</sup>School of Advanced Manufacturing and Robotics, Peking University, Beijing, China<br>
<sup>2</sup>School of Mechanics and Engineering Science, Peking University, Beijing, China

![Manuscript](https://img.shields.io/badge/manuscript-submitted-e67e22)
![Python](https://img.shields.io/badge/python-3.8-3776ab)
![FEniCS](https://img.shields.io/badge/FEniCS-2019.1-c0392b)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%20CPU-ee4c2c)
![MMG](https://img.shields.io/badge/mmg2d-5.8-555555)
![License](https://img.shields.io/badge/license-MIT-2ea44f)

</div>

The framework searches for many geometrically different structures along the trade-off between competing properties,
instead of a single optimum.

<p align="center">
  <img src="assets/framework.png" width="88%" alt="Overview of the framework">
</p>
<p align="center"><sub>
<b>Framework.</b> (a) A CPPN maps each point (x<sub>r</sub>, y<sub>r</sub>) of a point cloud to an intensity whose level
set is the structure. Finite element analysis (FEA) or the surrogate gives its properties, and the autoencoder its
behavior descriptor, which selects its cell in the archive. (b) In every cell, a multi-objective neuroevolution moves
the designs toward the Pareto front.
</sub></p>

- **CPPN encoding**: each structure is the level set of a continuous field produced by a Compositional
  Pattern-Producing Network.
- **Multi-objective quality-diversity search**: a NEAT-style neuroevolution drives every cell of an archive toward its
  own Pareto front.
- **Learned descriptors**: an autoencoder trained during the run places each design in the archive.
- **Multi-fidelity surrogate**: a CNN corrects a coarse finite element solution, so that only a fixed budget of designs
  per generation needs the full model.

<p align="center">
  <img src="assets/cppn_encoding.png" width="88%" alt="CPPN encoding">
</p>
<p align="center"><sub>
<b>CPPN encoding.</b> (a) The genome is a list of connections, each with a history marker for crossover (dashed: a
disabled connection). (b) Every node applies its activation function to its weighted inputs, and the output field is
cut at η = 0.5 into material and void. (c) The field can be sampled at any density.
</sub></p>

## Examples

| Example | Objectives | Command |
| --- | --- | --- |
| Metamaterial, symmetry p4mm | Maximize Young's modulus, minimize Poisson's ratio | `bash scripts/run_metamaterial.sh sym4` |
| Metamaterial, symmetry p4 | Same as above | `bash scripts/run_metamaterial.sh sym_rotate` |
| Thermoelastic structure | Minimize structural and thermal compliance at volume fraction 0.3 | `bash scripts/run_thermo.sh` |

The p4 cell has no mirror lines, so p4 is analysed on body-fitted meshes (mmg2d, 69 × 69 sampling); p4mm uses the
structured template mesh.

<p align="center">
  <img src="assets/thermoelastic_gallery.png" width="80%" alt="Designs of the thermoelastic example">
</p>
<p align="center"><sub>
<b>Thermoelastic example.</b> Designs found in one run, drawn at their positions in the objective space (structural
compliance C<sub>s</sub>, thermal compliance C<sub>t</sub>) over all evaluated designs (grey): many different
structures for every trade-off.
</sub></p>

## Getting started

On Linux with [conda](https://docs.conda.io/en/latest/miniconda.html), `setup.sh` creates the environment
`cppn-moqd` and builds the mesher [mmg2d](https://www.mmgtools.org) into `bin/`:

```bash
git clone https://github.com/mh-yan/cppn-diverse-metastructures.git && cd cppn-diverse-metastructures
bash scripts/setup.sh
bash scripts/demo.sh        # two generations of each example, a few minutes
```

Every run script accepts `WORKERS`, `GENS`, `RANDOM_SEED` and `OUT`, e.g.
`WORKERS=32 GENS=500 bash scripts/run_metamaterial.sh sym4`. A run writes to `runs/<example>_<date>_<time>/` the
archive (`map_archive_meta.pkl`), plots of the property and behavior spaces (`fit.png`, `map.png`) and a log.

## Code

```text
cppn_moqd/
├── run.py              settings and the evolution run (python -m cppn_moqd sym4 | sym_rotate | thermo)
├── cppn/               CPPN genome and forward pass
├── evolution/          multi-objective quality-diversity neuroevolution
├── archive/            CVT archive, autoencoder descriptor
├── geometry/           point clouds, contours, meshes
├── surrogate/          online multi-fidelity surrogate, learned descriptor
├── metamaterial/       periodic homogenization
└── thermoelastic/      finite element model, decoding, mutation
configs/                NEAT settings, settings of the thermoelastic run
scripts/                setup, demo and run scripts
```

## Citation

```bibtex
@unpublished{yan2026diverse,
  title  = {Diversity-driven generation of meta-structures via multi-objective neuroevolution},
  author = {Yan, Maohua and Dai, Zhaohe and Zhang, Zhilang and Chen, Zhi X. and Liu, Ke},
  note   = {Manuscript submitted},
  year   = {2026}
}
```

The full run archives (several GB) are available from the authors on request. For questions, please open an issue.
The code is released under the [MIT License](LICENSE).

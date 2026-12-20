# DeltaTilt

Code for **Conformational Free Energy Estimation Using Differences between Machine-Learning Potentials as Correction Directions**.

What one model exaggerates, their difference can reveal. What both models share, their difference conceals.

Δ-tilting takes differences between machine-learning potentials as directions and lets DFT decide the step, so a less accurate potential can correct where a better one samples poorly.

## Setup

Requires Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or create the Conda environment with `conda env create -f environment.yml`.

External quantum-chemistry backends run in separate environments:

```bash
conda env create -f environments/psi4.yml
conda env create -f environments/xtb.yml
export GPU4PYSCF_PYTHON=/path/to/gpu4pyscf/bin/python
export PSI4_PYTHON=/path/to/deltatilt-qm/bin/python
export XTB_EXECUTABLE=/path/to/deltatilt-xtb/bin/xtb
```

## Inputs

Set dataset paths in `configs/ethanol.json`, `configs/aspirin.json`, and `configs/3bpa.json`:

- rMD17 v4 NPZ files with original frame indices for ethanol and aspirin.
- [3BPA](https://github.com/davkovacs/BOTNet-datasets/tree/29e6d467317e4b5967b7ea5cbee54de953fa0d45/dataset_3BPA) 300 K training and test XYZ files.

Set pretrained checkpoint paths in `configs/development.json` and `configs/physical.json` for `MDEA` as `D0` and `1,2-BDO`, `MMEA`, `MMP`, `DEG` as `F1`–`F4`:

- [MACE-OFF](https://github.com/ACEsuit/mace-off): OFF23 medium, OFF23 large, and OFF24 medium.
- [AIMNet2](https://github.com/isayevlab/AIMNet2): four ωB97M-D3 JIT ensemble members via AIMNetCentral.

## Usage

Mechanism experiments:

```bash
python preprocess.py configs/aspirin.json
python train.py configs/aspirin.json --job-index 0
deltatilt predict-mechanism configs/aspirin.json --role ref
deltatilt predict-mechanism configs/aspirin.json --role fit
deltatilt predict-mechanism configs/3bpa.json --role ref
deltatilt predict-mechanism configs/3bpa.json --role fit
deltatilt mechanism-pivot --config configs/aspirin.json configs/3bpa.json
deltatilt mechanism-fit --config configs/aspirin.json configs/3bpa.json
deltatilt mechanism-calibrate --config configs/aspirin.json configs/3bpa.json
deltatilt predict-mechanism configs/aspirin.json --role test
deltatilt predict-mechanism configs/3bpa.json --role test
deltatilt mechanism-confirm --config configs/aspirin.json configs/3bpa.json
```

Use `--all` to run every training job and `--resume` to continue an interrupted run.

Molecular sampling and evaluation:

```bash
deltatilt prepare-physical "1,2-BDO" --output data/prepared/F1 --xtb "$XTB_EXECUTABLE"
deltatilt train-flow configs/physical.json --molecule "1,2-BDO" --output outputs/flows/F1
python evaluate.py configs/physical.json --molecule "1,2-BDO" --output outputs/physical
deltatilt summarize configs/physical.json --input outputs/physical/panel-results.json
```

Omit `--molecule` to run the four-molecule confirmation panel, or use `configs/development.json` with `--molecule MDEA`.

Self-contained example and tests:

```bash
deltatilt demo --config configs/example.json --output outputs/example
pip install -e '.[test]'
python -m pytest -q
```

## Structure

```text
configs/            task configurations
src/deltatilt/      package implementation and defaults
results/plots/      manuscript figure scripts
environments/       Psi4 and xTB environment specs
tests/              mathematical and workflow tests
preprocess.py       mechanism data preparation
train.py            MACE replica training
evaluate.py         molecular sampling and DFT evaluation
```

## Acknowledgements

Built on [MACE](https://github.com/ACEsuit/mace), [normflows](https://github.com/VincentStimper/normalizing-flows), [FAB](https://github.com/lollcat/fab-torch), [AIMNetCentral](https://github.com/isayevlab/aimnetcentral), and internal-coordinate routines adapted from [boltzmann-generators](https://github.com/VincentStimper/boltzmann-generators). Original licenses for adapted files are kept alongside their sources.

## License

MIT License - Use this however you want. Make it your own.

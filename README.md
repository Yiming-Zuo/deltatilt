# DeltaTilt

Research code for **Conformational Free Energy Estimation Using Differences between Machine-Learning Potentials as Correction Directions**. Δ-tilting uses differences between machine-learning potentials to correct a sampling proposal. DFT data calibrate the correction and an independent validation sample determines adoption.

## Installation

Python 3.11 or 3.12 is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, run `conda env create -f environment.yml`. `requirements.txt` lists the runtime dependencies explicitly and installs this package. Optional dependency groups are also available in `pyproject.toml`.

The confirmation panel uses GPU4PySCF. Set GPU4PYSCF_PYTHON to the Python executable in that environment. Development and numerical checks use Psi4. xTB runs separately.

```bash
conda env create -f environments/psi4.yml
conda env create -f environments/xtb.yml
export GPU4PYSCF_PYTHON=/path/to/gpu4pyscf-environment/bin/python
export PSI4_PYTHON=/path/to/psi4-environment/bin/python
export XTB_EXECUTABLE=/path/to/xtb-environment/bin/xtb
```

Training uses float64 on CPU or CUDA. Executable and checkpoint paths are supplied locally; the repository does not depend on a particular machine or another project directory.

## Data and pretrained models

Configure the original data paths in `configs/ethanol.json`, `configs/aspirin.json`, and `configs/3bpa.json`:

- rMD17 version 4: ethanol and aspirin NPZ files, including original frame indices.
- [3BPA](https://github.com/davkovacs/BOTNet-datasets/tree/29e6d467317e4b5967b7ea5cbee54de953fa0d45/dataset_3BPA): original 300 K training and test XYZ files.

For the confirmation panel, the planning limits are 0.078 kcal/mol for the interval half-width and 0.0365 kcal/mol for the bias bound including the uncertainty allowance (SI S9.4). Production counts range from 512 to 12,288. The reference records all four cumulative looks and uses 2,048 DFT labels for the main analysis.

The physical experiments use MDEA for development and 1,2-BDO, MMEA, MMP and DEG for confirmation. Commands accept these names; the corresponding data identifiers are D0 and F1–F4.

Set pretrained model paths in `configs/physical.json`:

- [MACE-OFF](https://github.com/ACEsuit/mace-off): OFF23 medium and large, and OFF24 medium.
- [AIMNet2](https://github.com/isayevlab/AIMNet2): four original ωB97M-D3 JIT members, loaded through the pinned AIMNetCentral adapter.

Raw data, checkpoints and generated outputs are excluded from version control. A single AIMNet2 member or a different-format release does not replace the four-member ensemble.

## Configuration

Task files in `configs/` expose data paths, model paths, device and seed. Algorithm defaults are bundled in `src/corrective_fusion/defaults/`; nested settings can be overridden in a task file.

The `root` directory supports `~`, `$VARIABLE` and `${VARIABLE}` expansion. Relative roots are resolved from the configuration file's directory; input paths are then resolved from that root. Undefined environment variables produce an explicit error.

The default seed is `1024`. Changing it creates a new split or run. Resume with the same data and configuration. Inference calibration constants are separate from the run seed.

```bash
deltatilt doctor configs/physical.json
deltatilt training-jobs configs/aspirin.json
```

These commands inspect inputs or list jobs without starting training or DFT.

## Mechanism experiments

Prepare a dataset and train a replica:

```bash
python preprocess.py configs/aspirin.json
python train.py configs/aspirin.json --job-index 0
python train.py configs/aspirin.json --job-index 0 --resume
```

Task indices start at 0; negative and out-of-range values are rejected before training starts. Use `--all` for the full job list. Reference, fit and test roles use independent random streams; widths within a replica share paired streams. Training uses a 3,000-epoch limit, with `--extend` allowing up to 6,000 when the stopping rule has not been met.

After the required replicas have matured:

```bash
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

## Molecular sampling and evaluation

For 1,2-BDO:

```bash
deltatilt prepare-physical "1,2-BDO" --output data/prepared/F1 --xtb "$XTB_EXECUTABLE"
deltatilt train-flow configs/physical.json --molecule "1,2-BDO" --output outputs/flows/F1
python evaluate.py configs/physical.json --molecule "1,2-BDO" --output outputs/physical
deltatilt summarize configs/physical.json --input outputs/physical/panel-results.json
```

Use `configs/development.json` with `--molecule MDEA` for development. Omit `--molecule` to evaluate the full confirmation panel. Add `--resume` to continue a compatible run.

## Example and tests

```bash
deltatilt demo --config configs/example.json --output outputs/example
pip install -e '.[test]'
python -m pytest -q
```

## Reproduce the result figures

The [results bundle](results/README.md) includes cleaned sample-level and unit-level exports in three data files, checks their numerical summaries, and redraws Figs. 5–8 and S1–S3 without installing the training or quantum-chemistry dependencies:

```bash
pip install -r results/requirements.txt
python results/reproduce.py
```

## Structure

```text
configs/                    task configurations
src/corrective_fusion/      implementation and algorithm defaults
tests/                      mathematical and workflow tests
results/                    source data and standalone figure scripts
environments/               external quantum-chemistry environments
preprocess.py               data preparation
train.py                    neural-potential training
evaluate.py                 molecular workflow
```

## Acknowledgements

This implementation uses [MACE](https://github.com/ACEsuit/mace), [normflows](https://github.com/VincentStimper/normalizing-flows), [FAB](https://github.com/lollcat/fab-torch), [AIMNetCentral](https://github.com/isayevlab/aimnetcentral), and internal-coordinate code from [boltzmann-generators](https://github.com/VincentStimper/boltzmann-generators). Licenses for adapted source files are retained alongside those files.

## License

The core implementation uses the [MIT License](LICENSE). Adapted result-plotting scripts retain their [third-party licenses and attribution](results/licenses/README.md).

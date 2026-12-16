# PROFECIA

PROFECIA is a research project for estimating and interpreting global Leaf Area Index (LAI) over 1982–2022 from environmental predictors. The Python package prepares harmonized geospatial data, defines reconstruction and transfer experiments, searches model hyperparameters, trains final models, and saves predictions for scientific evaluation.

Seven model families are available: Random Forest (RF), Histogram Gradient Boosting (HGB), MLP, CNN1D, CNN2D, LSTM and ConvLSTM. Experiments include spatial gaps, continents, temporal gaps and forward temporal transfer. Interpretation is a planned stage of the project.

## Installation

Use Python 3.11 or later. From the extracted package directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[deep,notebooks]"
```

On Windows, activate with `.venv\Scripts\activate`. The `deep` extra installs PyTorch; `notebooks` installs JupyterLab and ipykernel. RF and HGB require the base installation, `python -m pip install -e .`.

A CPU laptop can run every model. For GPU execution, install a CUDA-compatible PyTorch build for your machine and select `device = "cuda"` in the relevant model parameters. Confirm availability in the same environment:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Register the environment with the existing kernel name if desired:

```bash
python -m ipykernel install --user --name PROFECIA --display-name PROFECIA
jupyter lab
```

## Getting started

1. Set absolute storage roots and input files in `config/paths.toml`.
2. Select the target, predictors, period, region and transformations in `config/data.toml`.
3. Run notebook 01 to inspect the selection and build the master table.
4. Configure `config/train.toml`: notebook 02 creates splits, 03 runs CV and 04 trains final models.
5. Select saved final models and target cases in `config/evaluation.toml`, then run notebook 04b for inference.
6. Use notebooks 05–07 to inspect an individual prediction and notebook 08 to compare models or gap sizes.

The command-line equivalents for the first stages are:

```bash
profecia plan --config config/data.toml
profecia build --config config/data.toml
profecia split --config config/train.toml
profecia cv --config config/train.toml
profecia train --config config/train.toml
```

All products derived from one master table live in its experiment directory, under `processed/`, `splits/`, `cv/`, `models/` and `predictions/`. Figures and analysis tables are stored with their source product. Local temporary storage can stage frequent reads and writes before publishing to remote storage.

## Documentation

Start with the [documentation index](docs/README.md) and [configuration reference](docs/configuration.md). The workflow chapters explain the scientific procedure, relevant configuration fields, Python modules, public functions and saved products. The [variables guide](docs/variables.md) describes source data, masks and transformations.

For an existing installation, follow [updating an existing project](docs/migration.md) before replacing your working configuration.

## Development

```bash
python -m pip install -e ".[deep,test]"
python -m pytest -q
```

CPU tests cover data preparation, split construction, model interfaces, checkpoint recovery, scheduling, inference and evaluation. Hardware-specific GPU tests require CUDA hardware. Research inputs and generated experiment outputs are supplied separately.

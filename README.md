# HyPER

[![Documentation Status](https://readthedocs.org/projects/hyper-hep/badge/?version=latest)](https://hyper-hep.readthedocs.io/en/latest/?badge=latest)
[![arXiv](https://img.shields.io/badge/arXiv-2402.10149-b31b1b.svg)](https://arxiv.org/abs/2402.10149)

**HyPER** (_Hypergraph for Particle Event Reconstruction_) is a Graph
Neural Network (GNN) utilising **blended graph-hypergraph representation
learning** for particle physics event reconstruction and classification.

Final-state objects are represented as nodes, while edges and
hyperedges represent candidate combinations of two and three objects,
respectively.

HyPER supports three tasks:

- **Reconstruction:** identification of particle candidates.
- **Classification:** binary event classification.
- **Joint:** simultaneous reconstruction and event classification.

## 1. Environment

A Conda environment file is provided for Linux with Python 3.10,
PyTorch 2.5 and CUDA 11.8.

We recommend using [Miniforge](https://github.com/conda-forge/miniforge).

```bash
conda env create -f environment_linux.yaml
conda activate HyPER
```

Run the following commands from the root of the HyPER repository.

## 2. Input data

HyPER takes HDF5 (`.h5`) files containing reconstructed objects,
event-level features and truth labels.

We use semileptonic ttbar reconstruction as an example throughout
this README, but the same procedure applies to other physics processes.

### Dataset structure

```text
dataset.h5
├── INPUTS
│   ├── JET
│   ├── LEPTON
│   ├── MET
│   └── GLOBAL
└── LABELS
    ├── JET
    ├── LEPTON
    ├── MET
    └── GLOBAL
```

The object collections are defined by the user and can be adapted
to the physics process of interest.

### Input features

Each object collection is a structured NumPy array of shape
`(N_events, N_objects_max)`.

For example, the object features can be defined as:

```python
import numpy as np

node_dtype = np.dtype([
    ("e", np.float32),
    ("eta", np.float32),
    ("phi", np.float32),
    ("pt", np.float32),
    ("btag", np.float32),
    ("charge", np.float32),
    ("id", np.float32),
])
```

All object collections must contain the features specified in
the configuration file.

- Four-vector information (`e`, `eta`, `phi`, `pt`) is required.
  Alternatively, `sin_phi` and `cos_phi` can replace `phi`.
- Additional features can be chosen by the user.
- Features that are not applicable to an object can be filled
  with zero.
- Unused object slots should be padded with `NaN`.

Event-level features, such as jet multiplicities, are stored
as a structured array in `INPUTS/GLOBAL`.

### Reconstruction labels

Each object collection has a corresponding dataset under `LABELS`,
containing the truth label of each object.

For semileptonic ttbar, one possible convention is:

| Collection | Truth label | Particle role |
| --- | --- | --- |
| JET | 1 | Leptonic b-quark |
| JET | 2 | Hadronic b-quark |
| JET | 3 | First quark from the hadronic W |
| JET | 4 | Second quark from the hadronic W |
| LEPTON | 1 | Lepton from the leptonic W |
| MET | 1 | Missing momentum associated with the neutrino |

For example:

```python
jet_labels = [2, 0, 4, 1, 3, np.nan]
lepton_labels = [1]
met_labels = [1]
```

Use `0` for unmatched objects and `NaN` for padded objects.
The labels must follow the same ordering as the input objects.

Events do not need to be fully truth-matched.

### Event classification labels

`LABELS/GLOBAL` contains the binary event classification target:

- `0`: background
- `1`: signal

These labels are independent of the reconstruction labels.
The current dataset loader requires them for all three tasks.

## 3. Configuration

HyPER uses [Hydra](https://hydra.cc/) for configuration.

To configure HyPER for your physics process, start from one of
the existing configuration files in [`configs/`](configs/).

For example:

```bash
cp configs/ttbar1L_joint.yaml configs/my_config.yaml
```

The main sections to adapt are described below.

### Task and topology

```yaml
topology: ttbar1L
task: joint
```

Choose between `reconstruction`, `classification` and `joint`.

For a new topology, register its name in
`CANONICAL_TOPOLOGIES` in `HyPER/configuration.py`.

### Dataset

HyPER supports two ways of providing training and validation data.

**Option 1: Random splitting of a single dataset**

```yaml
dataset:
  mode: random_split
  root: /path/to/datasets
  source_h5_path: /path/to/datasets/events.h5
  train_set: events
  predict_set: events

  split:
    train_fraction: 0.8
    val_fraction: 0.1
    test_fraction: 0.1
    stratify: true
    seed: 42
    cache_path: /path/to/datasets/split.npz
    require_existing: false
```

**Option 2: Separate datasets**

```yaml
dataset:
  mode: predefined_datasets
  root: /path/to/datasets
  train_set: training
  val_set: validation
  predict_set: testing
```

In this case, HyPER expects `training.h5`, `validation.h5`
and `testing.h5` in the specified directory.

Keep the remaining dataset settings from the template configuration.

Graph construction and caching are handled automatically.
Parallel graph cache construction can be enabled with:

```bash
export HYPER_CACHE_WORKERS=8
```

### Input features

Define the object collections and features to be used by the network:

```yaml
input:
  padding: 12

  nodes:
    JET: 1
    LEPTON: 2
    MET: 3

  node_features: [e, eta, phi, pt, btag, charge, id]

  node_feature_transforms:
    phi: sincos

  node_transforms: [torch.log(x), x, x, x, torch.log(x), x/6, x, x/4]

  edge_features: [delta_eta, delta_phi, delta_R, M2]

  global_features: [njet, nBjets]
  global_transforms: [x/8, x/8]
```

- `nodes` assigns a unique number to each object type.
- `node_features` selects the features of individual objects.
- `edge_features` selects features calculated between pairs of objects.
- `global_features` selects event-level features.
- `node_transforms` and `global_transforms` define feature preprocessing.

When using `phi: sincos`, two scalar transformations must be
provided for the resulting sine and cosine features.

### Reconstruction targets

Define which particle candidates HyPER should learn to reconstruct.
The first number identifies the object type (`input.nodes`),
and the second its truth label in the HDF5 file.

For semileptonic ttbar:

```yaml
target:
  edge:
    Wlep: ["2-1", "3-1"]
    Whad: ["1-3", "1-4"]

  hyperedge:
    tlep: ["1-1", "2-1", "3-1"]
    thad: ["1-2", "1-3", "1-4"]
```

For example, `Whad` connects the two jets with truth labels 3 and 4.

Each named target defines a separate reconstruction class.
Background combinations are handled automatically.

Multiple combinations can share the same reconstruction class.
For example, the two W-boson decay modes can be grouped together
by replacing the `edge` section with:

```yaml
edge:
  W:
    - ["1-3", "1-4"]
    - ["2-1", "3-1"]
```

To adapt HyPER to another physics process, change the object
collections, truth labels and target definitions accordingly.

The current implementation supports two-object edges and
three-object hyperedges.

### Model and training parameters

The network architecture is configured through:

```yaml
model:
  message_feats: 128
  contraction_feats: 192
  dropout: 0.05
  num_message_passing_layers: 3
```

For joint training, the relative contributions of the three
loss terms are defined as:

```yaml
loss:
  edge_weight: 0.4
  hyperedge_weight: 0.4
  classification_weight: 0.2
```

For reconstruction-only training, omit `classification_weight`.
Classification-only training does not require loss coefficients.

The remaining configuration sections control the optimiser,
learning-rate scheduler, batch size, number of epochs,
computing resources and output directory.

Refer to the existing configuration files for complete examples.

## 4. Training

HyPER is built upon
[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/).

To train a model:

```bash
python -m HyPER.train --config-name=my_config
```

Configuration parameters can also be overridden from the command line:

```bash
python -m HyPER.train --config-name=my_config \
    dataset.batch_size=512 \
    optimizer.learning_rate=0.0003
```

Training logs and checkpoints are saved under `paths.savedir`.

Training can be monitored using TensorBoard:

```bash
tensorboard --logdir HyPER_logs
```

To resume training from a checkpoint:

```bash
python -m HyPER.train --config-name=my_config \
    training.resume_from_checkpoint=/path/to/model.ckpt
```

## 5. Prediction

Specify the prediction dataset using `dataset.predict_set`
and configure the following parameters:

```yaml
predicting:
  accelerator: gpu
  checkpoint: /path/to/model.ckpt
  save_as: predictions.pkl
  split: null
  include_raw: false
```

For prediction on a randomly split dataset, set `split` to
`train`, `val` or `test`. For a separate dataset, use `null`.

Run prediction with:

```bash
python -m HyPER.predict --config-name=my_config
```

Predictions are saved as a pandas DataFrame in a pickle file.
For large datasets, use a `.pkl.parts` output path to save
predictions in chunks.

Set `include_raw: true` to retain the raw reconstruction
outputs alongside the selected particle candidates when using
a reconstruction or joint model.

Classification and joint models also provide the event
classification score `HyPER_CLS_PROB`.

### Topology-specific reconstruction

HyPER predicts scores for individual edges and hyperedges.
A topology-specific reconstruction function uses these scores
to select a consistent combination of particle candidates.

These functions are implemented in [`HyPER/topology/`](HyPER/topology/).

Existing examples include:

- [`ttbar.py`](HyPER/topology/ttbar.py): semileptonic ttbar.
- [`tth.py`](HyPER/topology/tth.py): ttH.

For a new physics process, implement the corresponding
reconstruction function and integrate it into `HyPER/predict.py`,
including its selected output fields and truth-label mappings.

Classification-only prediction does not require a
topology-specific reconstruction function.

## 6. ONNX export (work in progress)

HyPER has previously been exported to ONNX using a dedicated
version of the model with custom operations.

Support for ONNX export of the current implementation is
a work in progress.

# DNA Activity Prediction with Attention Mechanisms

This repository contains the core source code for DNA sequence activity
prediction used in the Co-CAD study. The implementation includes sequence
preprocessing, the CNN12ae architecture, several attention modules, custom loss
functions, and an inference script.

## Repository scope

This development repository contains source code only. The following materials
are intentionally not included at this stage:

- source or patient data;
- trained model weights and checkpoints;
- generated predictions, figures, and result tables.

The omitted materials are required to reproduce the reported numerical results.
Their availability will be updated in accordance with the manuscript's data and
code availability statements.

## Included code

```text
bin/
  predict.py                 Command-line inference
dna_activity/
  models/
    attention_modules.py     Attention layer implementations
    cnn12ae.py               CNN12ae model definition
  prepare/
    data_utils.py            Sequence preprocessing and one-hot encoding
  utils/
    losses.py                Custom losses and model-loading objects
LICENSE
README.md
requirements.txt
setup.py
```

## Installation

Python 3.9 is recommended because the released code uses TensorFlow 2.9.

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Model construction

```python
from dna_activity.models import build_cnn12ae_model

model = build_cnn12ae_model(
    input_shape=(45, 10, 1),
    attention_type="ca",
)
model.summary()
```

Available attention types are `simam`, `ca`, `cbam`, `eca`, `se`, `spatial`,
`ge`, and `none`. Loss types `0` to `4` select mean squared error, weighted
mean squared error, correlation-enhanced loss, ranking loss, and adaptive
compound loss, respectively.

## Inference with local files

The inference command requires an input table and a compatible trained model
stored outside this repository:

```bash
python bin/predict.py \
  --input /path/to/input.csv \
  --model /path/to/model.keras \
  --output predictions.csv
```

The input must be a CSV or Excel file containing `guide_seq` and
`target_at_guide`. The aliases `crRNA` and `DNA` are also accepted. The model
argument may point to a TensorFlow `.keras`/`.h5` model or a compatible
XGBoost model serialized as `.joblib`.

To avoid negative activity values that are inconvenient for comparison, the
inference script adds `4.0` to each raw prediction and clips the shifted value
at zero.

## License

The source code is released under the MIT License. See `LICENSE`.

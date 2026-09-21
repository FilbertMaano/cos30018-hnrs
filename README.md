# cos30018-hnrs

## Setup

Create a virtual environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the data

MNIST downloads automatically the first time you run code that needs it. To
download it now:

```bash
python src/dataset.py
```

## Training a model

```bash
python src/train.py --model baseline
python src/train.py --model lenet
python src/train.py --model simple_cnn
python src/train.py --model deep_cnn
```

You can also set `--epochs`, `--lr` and `--batch-size`. The best weights are
saved to `checkpoints/`.

## Training with data augmentation

`--augment` randomly shifts, rotates and scales the training images, so the
model sees slightly different digits each epoch:

```bash
python src/train.py --model deep_cnn --augment --epochs 20
```

Augmented runs are saved separately, for example `checkpoints/deep_cnn_aug.pt`,
so they can be compared against the plain ones.

## Evaluating the models

Once the models are trained:

```bash
python src/evaluate.py
```

This writes four files to `results/evaluation/`:

| File | What it holds |
| --- | --- |
| `comparison.csv` | accuracy, errors, parameters and training time per model |
| `per_class.csv` | precision, recall and F1 for each digit |
| `confusion_matrix.png` | which digits the best model mixes up |
| `learning_curves.png` | training loss and validation accuracy per epoch |

Run every command from the top folder of the project, so `data/`, `checkpoints/`
and `results/` are always created in the same place.

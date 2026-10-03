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

There is a second dataset, `math_symbols`, which is MNIST plus the six
operators `( ) + - × ÷`. The operators come from three downloads:

| Folder | Download |
| --- | --- |
| `data/xainano/` | Kaggle `xainano/handwrittenmathsymbols` |
| `data/sagyam/` | Kaggle `sagyamthapa/handwritten-math-symbols` |
| `data/hasyv2/` | HASYv2, both `hasy-data/` and `hasy-data-labels.csv` |

Once they are in place, build the dataset. This only needs running once:

```bash
python src/prepare_math_symbols.py
```

## Training a model

```bash
python src/train.py --model mlp
python src/train.py --model lenet
python src/train.py --model resnet
python src/train.py --model vgg
```

Add `--dataset math_symbols` to train on the 16 symbols instead of the 10
digits. You can also set `--epochs`, `--lr` and `--batch-size`. The best
weights are saved to `checkpoints/<dataset>/`.

## Training options

`--augment` randomly shifts, rotates and scales the training images, so the
model sees slightly different writing each epoch. `--lr-schedule` lowers the
learning rate towards zero as the run goes on.

```bash
python src/train.py --model vgg --augment --epochs 20
python src/train.py --model vgg --augment --lr-schedule --epochs 20
```

Each setting is saved separately, so `vgg.pt`, `vgg_aug.pt` and
`vgg_aug_lr.pt` can be compared against each other.

## Evaluating the models

Once the models are trained:

```bash
python src/evaluate.py
```

This writes four files to `results/evaluation/<dataset>/`:

| File | What it holds |
| --- | --- |
| `comparison.csv` | accuracy, errors, parameters and training time per model |
| `per_class.csv` | precision, recall and F1 for each class |
| `confusion_matrix.png` | which classes the best model mixes up |
| `learning_curves.png` | training loss and validation accuracy per epoch |

Run every command from the top folder of the project, so `data/`, `checkpoints/`
and `results/` are always created in the same place.

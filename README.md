# cos30018-hnrs

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download the datasets, then build the two training datasets:

```bash
python src/download_data.py
python src/prepare_math_symbols.py
python src/prepare_segmentation.py
```

| Dataset | Contents |
| --- | --- |
| `mnist` | 70,000 handwritten digits |
| `math_symbols` | MNIST plus `( ) + - × ÷`, with handwritten `*` labelled as `×` |
| `segmentation` | 22,000 synthetic one-line expressions with a bounding box for every symbol |

The `math_symbols` classifiers are also trained on the symbols cropped from the
segmentation training set.

## Training

```bash
python src/train_classifier.py --model resnet --dataset math_symbols --augment --lr-schedule --epochs 20
```

| Option | Effect |
| --- | --- |
| `--model` | `mlp`, `lenet`, `resnet` or `vgg` |
| `--dataset` | `mnist` (default) or `math_symbols` |
| `--augment` | random rotation, shift, scale and stroke thickening |
| `--lr-schedule` | cosine learning rate decay |
| `--epochs`, `--lr`, `--batch-size` | training hyperparameters |

The best checkpoint is saved to `checkpoints/<dataset>/`, named by its settings,
such as `resnet_aug_lr.pt`.

## Evaluation

```bash
python src/evaluate_classifier.py
```

Writes to `results/evaluation/<dataset>/`:

| File | Contents |
| --- | --- |
| `comparison.csv` | test accuracy, errors, parameters and training time per model |
| `per_class.csv` | precision, recall and F1-score per class |
| `confusion_matrix.png` | confusion matrix of the best model |
| `learning_curves.png` | training loss and validation accuracy per epoch |

The Week 8 results, from before training on the cropped symbols, are kept in
`results/evaluation/math_symbols_week8/`.

Run every command from the project root.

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

## Segmentation

The segmentation models read one 64×256 canvas of handwriting and find the box
around every symbol, so each symbol can be passed to a classifier. For every pixel
column of the canvas a model predicts whether the column is inside a symbol,
whether a new symbol starts there, and the top and bottom of the symbol. The
start output is what lets it split symbols that touch. `decode_boxes` in
`src/train_segmentation.py` turns these four outputs into one box per symbol.

`src/models.py` has the four segmentation models, listed in
`SEGMENTATION_MODELS`. They share their names with the classifiers but are
separate networks, trained on different data and saved to a different folder.

| Model | Description | Parameters |
| --- | --- | --- |
| `mlp` | fully connected, no convolutions | 4,457,728 |
| `lenet` | LeNet-5 style CNN | 158,672 |
| `resnet` | small ResNet built from `ResidualBlock` | 333,684 |
| `vgg` | VGG style CNN with batch normalisation and dropout | 307,908 |

### Training

```bash
python src/train_segmentation.py --model resnet --augment --lr-schedule --epochs 20
```

| Option | Effect |
| --- | --- |
| `--model` | `mlp`, `lenet`, `resnet` or `vgg` |
| `--augment` | random shifts, a fainter pen and grain |
| `--lr-schedule` | cosine learning rate decay |
| `--epochs`, `--lr`, `--batch-size` | training hyperparameters |

The best checkpoint, by validation F1, is saved to `checkpoints/segmentation/`,
named by its settings, such as `resnet_aug_lr.pt`. `src/pipeline.py` loads
`checkpoints/segmentation/resnet_aug_lr.pt`.

### Evaluation

```bash
python src/evaluate_segmentation.py
```

Writes to `results/evaluation/segmentation/`:

| File | Contents |
| --- | --- |
| `comparison.csv` | precision, recall, F1, mean IoU, count accuracy, perfect canvases, parameters, speed and training time per model |
| `by_condition.csv` | the same scores for clean and noisy canvases, with and without touching symbols |
| `predictions.png` | the boxes drawn by the best model next to the real boxes |
| `learning_curves.png` | training loss and validation F1 per epoch |

A box counts as found when it overlaps the real box by at least 0.5 (IoU). A
canvas is perfect when every symbol is found and nothing extra is drawn.

### Results

Trained for 5 epochs each with `--augment --lr-schedule` on the CPU, and scored
on the 2,000 test canvases:

| Model | F1 | Perfect canvases | Training time |
| --- | --- | --- | --- |
| `mlp` | 0.2970 | 0.0930 | 119 s |
| `lenet` | 0.9281 | 0.6735 | 259 s |
| `resnet` | 0.9687 | 0.8285 | 1,378 s |
| `vgg` | 0.9569 | 0.7815 | 2,221 s |

Canvases with touching symbols are harder: `resnet` gets 71% of them perfect,
against 90% of canvases with separate symbols.

Run every command from the project root.
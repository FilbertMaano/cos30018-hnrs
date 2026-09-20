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
```

You can also set `--epochs`, `--lr` and `--batch-size`. The best weights are
saved to `checkpoints/`.

Run every command from the top folder of the project, so `data/`, `checkpoints/`
and `results/` are always created in the same place.

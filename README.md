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
python dataset.py
```

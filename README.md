# CIFAR-10: Traditional ML vs. Convolutional Neural Network

A modular benchmark comparing three traditional machine learning models (**Logistic Regression**, **LightGBM**, **RBF-Kernel SVM**) across multiple feature representations (**Raw Pixels**, **PCA-95%**, **HOG + HSV Color Histograms + Uniform LBP**) against a custom **ResNet-style CNN** (`CifarResNet`) on CIFAR-10.

## Project Structure

```text
cifar10-classical-vs-cnn/
├── README.md
├── requirements.txt
├── main.py
├── notebooks/
│   └── analysis_report.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── traditional_models.py
│   ├── cnn.py
│   ├── evaluate.py
│   └── plots.py
└── reports/
    ├── results_summary.csv
    └── figures/
```

## Setup

Create a fresh virtual environment (recommended) and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Benchmark

### Default Run (Balanced CPU/GPU Defaults)
Uses 15,000 stratified training samples for traditional models, 10,000 for RBF SVM, and trains the CNN for 25 epochs on the full 45k/5k split:

```bash
python main.py
```

### Full Dataset Run (Recommended on GPU / Multi-Core CPU)
```bash
python main.py --trad-subset 0 --svm-subset 15000 --epochs 35
```

### Traditional ML Only (Skip CNN)
```bash
python main.py --skip-cnn
```

## Packaging as a `.zip` Submission

Before archiving, remove downloaded CIFAR-10 data and Python caches so the archive stays lightweight while preserving `reports/results_summary.csv` and `reports/figures/*.png`:

```powershell
Remove-Item -Recurse -Force data, __pycache__, src\__pycache__ -ErrorAction SilentlyContinue
Compress-Archive -Path README.md, requirements.txt, main.py, src, notebooks, reports -DestinationPath cifar10_submission.zip -Force
```

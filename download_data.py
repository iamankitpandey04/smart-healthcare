"""Fetch the three public datasets from Kaggle: python download_data.py"""
import shutil
from pathlib import Path

import kagglehub

ROOT = Path(__file__).parent
DATASETS = {  # file name the code reads: (Kaggle dataset, file inside it)
    "diabetes.csv": ("uciml/pima-indians-diabetes-database", "diabetes.csv"),
    "heart__1_.csv": ("johnsmith88/heart-disease-dataset", "heart.csv"),
    "healthcare-dataset-stroke-data.csv": (
        "fedesoriano/stroke-prediction-dataset", "healthcare-dataset-stroke-data.csv"),
}

for target, (dataset, source) in DATASETS.items():
    if (ROOT / target).exists():
        print(f"{target}: already here")
        continue
    shutil.copy(Path(kagglehub.dataset_download(dataset)) / source, ROOT / target)
    print(f"{target}: downloaded from {dataset}")

"""Fetch the three public datasets from Kaggle: python download_data.py"""
import shutil
import sys
from pathlib import Path

import kagglehub

ROOT = Path(__file__).parent
DATASETS = {  # file name the code reads: (Kaggle dataset, file inside it)
    "diabetes.csv": ("uciml/pima-indians-diabetes-database", "diabetes.csv"),
    "heart__1_.csv": ("johnsmith88/heart-disease-dataset", "heart.csv"),
    "healthcare-dataset-stroke-data.csv": (
        "fedesoriano/stroke-prediction-dataset", "healthcare-dataset-stroke-data.csv"),
}

failed = []
for target, (dataset, source) in DATASETS.items():
    if (ROOT / target).exists():
        print(f"{target}: already here")
        continue
    try:
        shutil.copy(Path(kagglehub.dataset_download(dataset)) / source, ROOT / target)
        print(f"{target}: downloaded from {dataset}")
    except Exception as error:  # Kaggle can refuse a dataset without a login (403)
        print(f"{target}: could not download ({str(error).strip().splitlines()[0]})")
        failed.append(f"  https://www.kaggle.com/datasets/{dataset} -> save {source} here as {target}")

if failed:
    sys.exit("Sign in to Kaggle and download these by hand:\n" + "\n".join(failed))

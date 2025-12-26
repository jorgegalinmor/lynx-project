#!/usr/bin/env python3
import os
import json
from wildlife_datasets import datasets

# --- Ensure Kaggle credentials are exposed ---
kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
if os.path.exists(kaggle_json):
    with open(kaggle_json) as f:
        creds = json.load(f)
    os.environ["KAGGLE_USERNAME"] = creds["username"]
    os.environ["KAGGLE_KEY"] = creds["key"]
else:
    raise FileNotFoundError("❌ No kaggle.json found in ~/.kaggle/")

# --- Base directory for datasets ---
base_dir = "data"
os.makedirs(base_dir, exist_ok=True)

def download_dataset(dataset_cls, name):
    target = os.path.join(base_dir, name)
    print(f"⬇️ Downloading {name} into {target} ...")
    dataset_cls.get_data(target)
    print(f"✅ {name} ready in {target}")

if __name__ == "__main__":
    # CzechLynx (Kaggle-protected)
    download_dataset(datasets.CzechLynx, "CzechLynx")

    # WildlifeReID10k (public)
    download_dataset(datasets.WildlifeReID10k, "WildlifeReID10k")

    # WildlifeReID10k (public)
    download_dataset(datasets.AnimalCLEF2025, "AnimalCLEF2025")

    print("🎉 All datasets downloaded successfully.")
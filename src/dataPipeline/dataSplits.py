from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
import torch
from torchvision import transforms

# DATASET_DIR = Path(r"D:/microOrg DS_combnd")
# RANDOM_STATE = 42


def splitDataset(dataset_dir, manifest_path,random_state):
    dataset_dir = Path(dataset_dir)
    manifest_path = Path(manifest_path)

    records = []

    for class_dir in dataset_dir.iterdir():

        if not class_dir.is_dir():
            continue

        class_name = class_dir.name

        for img in class_dir.glob("*"):

            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            records.append({"image_path": str(img.relative_to(dataset_dir)).replace("\\", "/"), "class_name": class_name})

    manifest = pd.DataFrame(records)

    train_df, temp_df = train_test_split(
        manifest, train_size=0.70, stratify=manifest["class_name"], random_state=random_state
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["class_name"], random_state=random_state
    )

    manifest["assignment"] = ""

    manifest.loc[train_df.index, "assignment"] = "train"
    manifest.loc[val_df.index, "assignment"] = "validation"
    manifest.loc[test_df.index, "assignment"] = "test"

    manifest.to_csv(manifest_path, index=False)


def getSplitManifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(
        f"Split manifest not found: {manifest_path}"
    )
    
    manifest = pd.read_csv(manifest_path)

    return {
        split: df.reset_index(drop=True) for split, df in manifest.groupby("assignment")
    }


def saveSplitNormStats(
    manifest_path,
    dataset_dir
):
    dataset_dir = Path(dataset_dir)
    manifest_path = Path(manifest_path)

    manifest = pd.read_csv(manifest_path)

    train_df = manifest.query("assignment == 'train'")

    transform = transforms.ToTensor()

    train_means = []
    train_stds = []

    for image_path in train_df["image_path"]:

        img = Image.open(dataset_dir / image_path).convert("RGB")
        tensor = transform(img)

        train_means.append(tensor.mean(dim=(1, 2)))
        train_stds.append(tensor.std(dim=(1, 2)))

    train_mean = torch.stack(train_means).mean(dim=0)
    train_std = torch.stack(train_stds).mean(dim=0)

    normalizationStats = pd.DataFrame({"mean": train_mean, "std": train_std})

    normalizationStats.to_csv(manifest_path.parent / "normalization_stats.csv", index=False)


def getSplitNormStats(dataset_dir, manifest_path):
    dataset_dir = Path(dataset_dir)
    manifest_path = Path(manifest_path)
    normalizationStatsPath = manifest_path.parent / "normalization_stats.csv"
    if not normalizationStatsPath.exists():
        saveSplitNormStats(manifest_path, dataset_dir)

    normalizationStats = pd.read_csv(normalizationStatsPath)
    train_mean = torch.tensor(normalizationStats["mean"].values)
    train_std = torch.tensor(normalizationStats["std"].values)

    return (train_mean, train_std)

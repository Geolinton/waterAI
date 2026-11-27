from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


class CyanobacteriaDataset(Dataset):

    def __init__(self, manifest_df, transform=None):
        self.df = manifest_df.reset_index(drop=True)
        self.transform = transform
        classes = sorted(self.df["class_name"].unique())

        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = self.class_to_idx[row["class_name"]]
        if self.transform:
            image = self.transform(image)
        return image, label


def createDataLoaders(
    batch_size=32,
    num_workers=2,
    normalize_mean=[0.485, 0.456, 0.406],
    normalize_std=[0.229, 0.224, 0.225],
):
    """
    creates data loaders for train, val, and test datasets based on the split manifest.
    Thus, does not require passing in the train, val, test splits.

    Transforms use ImageNet normalization values but can be changed by passing in dataset-specific mean and std values.
    """

    manifest = pd.read_csv("D:/waterAI/dataset/split_manifest.csv")
    # pd.read_csv("dataset/split_manifest.csv") XXX

    train_df = manifest.query("assignment == 'train'")
    val_df = manifest.query("assignment == 'validation'")
    test_df = manifest.query("assignment == 'test'")

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std),
        ]
    )

    train_dataset = CyanobacteriaDataset(train_df, transform=train_transform)

    val_dataset = CyanobacteriaDataset(val_df, transform=eval_transform)

    test_dataset = CyanobacteriaDataset(test_df, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader

from pathlib import Path
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import pandas as pd


class OpenSetDataset(Dataset):
    def __init__(self, dataset_dir, dataframe, transform=None):

        self.dataset_dir = Path(dataset_dir)
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image = Image.open(self.dataset_dir / row["image_path"]).convert("RGB")

        image_path = row["image_path"]

        if self.transform:
            image = self.transform(image)

        return (image, image_path, idx)


def createOpenSetDataLoader(
    dataset_dir,
    manifest_path,
    batch_size=32,
    num_workers=2,
    normalize_mean=None,
    normalize_std=None,
    image_size=(224, 224),
):
    """
    creates data loaders for open set test datasets based on the manifest.
    It doesn't perform any train/val/test split since the open set test dataset is already provided as a separate manifest.

    Transforms use ImageNet normalization values but can be changed by passing in dataset-specific mean and std values.
    """
    normalize_mean = (
        normalize_mean if normalize_mean is not None else [0.485, 0.456, 0.406]
    )
    normalize_std = (
        normalize_std if normalize_std is not None else [0.229, 0.224, 0.225]
    )

    dataset_dir = Path(dataset_dir)
    manifest_path = Path(manifest_path)

    open_set_df = pd.read_csv(manifest_path)

    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalize_mean,
                std=normalize_std,
            ),
        ]
    )

    open_set_dataset = OpenSetDataset(
        dataset_dir, open_set_df, transform=eval_transform
    )

    open_set_loader = DataLoader(
        open_set_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return open_set_loader

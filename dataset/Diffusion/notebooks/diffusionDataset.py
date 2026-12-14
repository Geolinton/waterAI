from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class LoRADataset(Dataset):
    def __init__(
        self,
        dataset_dir,
        manifest_path,
        image_size=512,
    ):
        manifest_path = Path(manifest_path)
        dataset_dir = Path(dataset_dir)

        self.dataset_dir = dataset_dir
        self.df = pd.read_csv(manifest_path)

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                ),
            ]
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image = Image.open(self.dataset_dir / row["image_path"]).convert("RGB")

        image = self.transform(image)

        return {"pixel_values": image, "prompt": row["prompt"]}


def createLoRADataLoader(
    dataset_dir,
    manifest_path,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    image_size=512,
):

    dataset = LoRADataset(
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        image_size=image_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
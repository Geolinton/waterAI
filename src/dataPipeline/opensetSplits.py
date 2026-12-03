from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def build_open_manifest(images_dir, manifest_output_path):

    images_dir = Path(images_dir)
    manifest_output_path = Path(manifest_output_path)

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png"
    }

    records = []

    for img in images_dir.iterdir():

        if (
            img.is_file()
            and img.suffix.lower() in image_extensions
        ):

            records.append({
                "image_path": img.name
            })

    manifest = pd.DataFrame(records)

    manifest.to_csv(
        manifest_output_path,
        index=False
    )

    print(
        f"Created manifest with {len(manifest)} images"
    )

    return manifest

def dev_test_split(open_1000, manifest_output_dir):

    manifest_output_dir = Path(manifest_output_dir)

    open_dev_df, open_test_df = train_test_split(
        open_1000,
        test_size=0.5,
        random_state=42
    )

    open_dev_df.to_csv(
        manifest_output_dir / "open_set_dev.csv",
        index=False
    )

    open_test_df.to_csv(
        manifest_output_dir / "open_set_test.csv",
        index=False
    )

    open_dev_df["human_label"] = ""
    open_dev_df["open_set_category"] = ""
    open_dev_df["notes"] = ""

    open_test_df["human_label"] = ""
    open_test_df["open_set_category"] = ""
    open_test_df["notes"] = ""

    return (open_dev_df, open_test_df)
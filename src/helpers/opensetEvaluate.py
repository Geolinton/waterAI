import torch.nn.functional as F
import pandas as pd
import torch

from pathlib import Path


def load_best_model(
    model,
    checkpoint_path,
    device,
):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,  # XXX XXX XXX XXX XXX XXX XXX potential error here XXX XXX XXX XXX XXX XXX XXX
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    return model, checkpoint


def generate_prediction_dataframe(model, dataloader, class_mapping, device):

    idx_to_class = {v: k for k, v in class_mapping.items()}

    records = []

    model.eval()

    with torch.no_grad():
        for images, image_paths, idx in dataloader:
            images = images.to(device)

            outputs = model(images)

            probs = F.softmax(outputs, dim=1)

            confs, preds = probs.max(dim=1)

            for path, pred, conf in zip(image_paths, preds.cpu(), confs.cpu()):
                records.append(
                    {
                        "image_path": path,
                        "predicted_class": idx_to_class[pred.item()],
                        "confidence": float(conf.item()),
                        "human_label": "",
                        "notes": "",
                    }
                )

            predictions_df = pd.DataFrame(records)

            predictions_df.sort_values(by="confidence", ascending=False, inplace=True)

            predictions_df.reset_index(drop=True, inplace=True)

            predictions_df.insert(0, "id", range(len(predictions_df)))
    return predictions_df


def save_predictions_for_annotation(dataframe, output_path, human_label_path=None):
    output_path = Path(output_path)
    human_label_path = Path(human_label_path) if human_label_path is not None else None
    if human_label_path is not None and human_label_path.exists():
        existing_df = pd.read_csv(human_label_path)

        # find predictions for image_path
        pred_lookup = dataframe.set_index("image_path")

        # update predicted_class column
        existing_df["predicted_class"] = existing_df["image_path"].map(
            pred_lookup["predicted_class"]
        )
        print(existing_df.head())

        # update confidence column
        existing_df["confidence"] = existing_df["image_path"].map(
            pred_lookup["confidence"]
        )
        print(existing_df.head())

        existing_df.to_csv(output_path, index=False)

        print(f"Updated predictions for {len(existing_df)} records in {output_path}")
        return existing_df

    else:
        dataframe.to_csv(output_path, index=False)

        print(f"Saved {len(dataframe)} predictions to {output_path}")
        return dataframe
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

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    print(
        f"Loaded checkpoint from epoch "
        f"{checkpoint['epoch']}"
    )

    return model, checkpoint

def generate_prediction_dataframe(
    model,
    dataloader,
    class_mapping,
    device
):

    idx_to_class = {
        v: k
        for k, v in class_mapping.items()
    }

    records = []

    model.eval()

    with torch.no_grad():

        for images, image_paths, idx in dataloader:

            images = images.to(device)

            outputs = model(images)

            probs = F.softmax(outputs, dim=1)

            confs, preds = probs.max(dim=1)

            for path, pred, conf in zip(
                image_paths, preds.cpu(), confs.cpu()
            ):

                records.append({
                    "image_path": path,
                    "predicted_class":
                        idx_to_class[
                            pred.item()
                        ],
                    "confidence":
                        float(conf.item()),
                    "human_label": "",
                    "notes": ""
                })
            
            predictions_df = pd.DataFrame(records)

            predictions_df.sort_values(
                by="confidence",
                ascending=False,
                inplace=True
            )

            predictions_df.reset_index(
                drop=True,
                inplace=True
            )

            predictions_df.insert(
                0, "id", range(len(predictions_df))
            )
    return predictions_df

def save_predictions_for_annotation(
    dataframe,
    output_path
):

    dataframe.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved {len(dataframe)} predictions to "
        f"{output_path}"
    )
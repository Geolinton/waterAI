import json
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import torch


def load_best_model(
    model,
    checkpoint_path,
    device,
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)

    print(f"Loaded checkpoint from epoch " f"{checkpoint['epoch']}")

    return model, checkpoint


def get_predictions(model, dataloader, device):

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)

            outputs = model(images)

            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())

            all_labels.extend(labels.tolist())

    return all_labels, all_preds


def plot_class_distribution(dataset, save_path=None):
    counts = dataset.df["class_name"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values)
    plt.title("Training Dataset Class Distribution")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()

    for i, v in enumerate(counts.values):
        plt.text(i, v + 5, str(v), ha="center")

    if save_path is not None:
        plt.savefig(save_path, dpi=300)

    plt.show()


def plot_confusion_matrix(cm, class_names, save_path=None):

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)

    plt.show()


def plot_training_history(history_csv_path, save_dir=None):

    history = pd.read_csv(history_csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train")

    axes[0].plot(history["epoch"], history["val_loss"], label="Validation")

    axes[0].set_title("Loss")

    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_acc"], label="Train")

    axes[1].plot(history["epoch"], history["val_acc"], label="Validation")

    axes[1].set_title("Accuracy")

    axes[1].legend()

    axes[2].plot(history["epoch"], history["f1_macro"], label="Macro F1")

    axes[2].plot(history["epoch"], history["f1_weighted"], label="Weighted F1")

    axes[2].set_title("F1 Scores")

    axes[2].legend()

    plt.tight_layout()

    if save_dir is not None:
        plt.savefig(Path(save_dir) / "training_curves.png", dpi=300)

    plt.show()


def evaluate_model(
    model,
    test_loader,
    device,
    experiment_dir,
    class_mapping,
):
    idx_to_class = {v: k for k, v in class_mapping.items()}

    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    y_true, y_pred = get_predictions(model, test_loader, device)

    accuracy = accuracy_score(y_true, y_pred)

    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro")

    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    report_df = pd.DataFrame(report_dict).transpose()

    report_df.to_csv(experiment_dir / "classification_report.csv")

    results = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    with open(experiment_dir / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, experiment_dir / "confusion_matrix.png")

    print("\nTest Results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    return {
        "results": results,
        "classification_report": report_df,
        "confusion_matrix": cm,
    }

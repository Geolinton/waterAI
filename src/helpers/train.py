# from src.models.DenseNet121 import transfrLrnDenseNet121
from datetime import datetime
import time
from pathlib import Path
import pandas as pd
import json
import torch
from sklearn.metrics import accuracy_score, f1_score


def train_one_epoch(model, dataloader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):

    model.eval()

    running_loss = 0.0

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")

    return (epoch_loss, epoch_acc, macro_f1, weighted_f1)


def train_model(
    experiment_name,
    experiment_notes,
    model,
    model_config,
    criterion,
    optimizer,
    scheduler,
    scheduler_config,
    batch_size,
    image_size,
    num_epochs,
    train_loader,
    val_loader,
    device,
    model_selection_metric,
    seed,
    class_mapping,
):

    results_dir = Path("experiments")
    results_dir.mkdir(parents=True, exist_ok=True)

    history = {}  # history saves metrics for each epoch

    best_macro_f1 = float(
        "-inf"
    )  # metric for saving best model. initialized to -infinity

    # the following lists store metrics across all epochs for plotting and analysis
    train_losses = []
    val_losses = []

    train_accs = []
    val_accs = []

    macro_f1s = []
    weighted_f1s = []

    # save training configurations
    config = {
        # experiment
        "experiment_name": experiment_name,
        "notes": experiment_notes,
        # model
        "model": model_config["model_name"],
        "pretrained": model_config["pretrained"],
        "freeze_backbone": model_config["freeze_backbone"],
        # running model using
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "model_selection_metric": model_selection_metric,
        "loss_function": criterion.__class__.__name__,
        "optimizer": optimizer.__class__.__name__,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "scheduler": scheduler.__class__.__name__ if scheduler is not None else None,
        "scheduler_on": (
            scheduler_config["scheduler_on"] if scheduler is not None else None
        ),
        "scheduler_mode": scheduler_config["mode"] if scheduler is not None else None,
        "scheduler_factor": (
            scheduler_config["factor"] if scheduler is not None else None
        ),
        "scheduler_patience": (
            scheduler_config["patience"] if scheduler is not None else None
        ),
        # running model on
        "image_size": image_size,
        "train_dataset_size": len(train_loader.dataset),
        "val_dataset_size": len(val_loader.dataset),
        "num_classes": len(train_loader.dataset.class_to_idx),
        "class_mapping": class_mapping,
        "class_counts": (
            train_loader.dataset.df["class_name"].value_counts().to_dict()
        ),
        # running model with
        "device": device.type,
        "seed": seed,
        # timestamp of when the training started
        "training_start_time": datetime.now().isoformat(),
    }

    experiment_dir = results_dir / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with open(experiment_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_start = time.time()

        epoch_train_loss, epoch_train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        epoch_end = time.time()
        epoch_duration = (epoch_end - epoch_start) / 60  # in minutes

        epoch_val_loss, epoch_val_acc, epoch_macro_f1, epoch_weighted_f1 = validate(
            model, val_loader, criterion, device
        )

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)
        macro_f1s.append(epoch_macro_f1)
        weighted_f1s.append(epoch_weighted_f1)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Completed in {epoch_duration:.2f} mins | "
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Train Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f} | "
            f"Val Acc: {epoch_val_acc:.4f} | "
            f"Macro F1: {epoch_macro_f1:.4f} | "
            f"Weighted F1: {epoch_weighted_f1:.4f}"
        )

        history[epoch + 1] = {
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "val_acc": epoch_val_acc,
            "val_loss": epoch_val_loss,
            "f1_macro": epoch_macro_f1,
            "f1_weighted": epoch_weighted_f1,
            "lr": current_lr,
        }

        # save best model
        if epoch_macro_f1 > best_macro_f1:

            best_macro_f1 = epoch_macro_f1

            (results_dir / experiment_name).mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "macro_f1": epoch_macro_f1,
                    "weighted_f1": epoch_weighted_f1,
                },
                results_dir / experiment_name / f"best_{experiment_name}.pth",
            )

            print(f"New best model saved. " f"Macro F1 = {epoch_macro_f1:.4f}")

        if scheduler is not None:
            if scheduler_config["scheduler_on"] == "val_acc":
                scheduler.step(val_accs[-1])
            elif scheduler_config["scheduler_on"] == "train_loss":
                scheduler.step(train_losses[-1])
            elif scheduler_config["scheduler_on"] == "val_loss":
                scheduler.step(val_losses[-1])
            else:
                raise ValueError(
                    "scheduler_on must be one of: val_acc, train_loss, val_loss"
                )

    historyDf = pd.DataFrame.from_dict(history, orient="index")
    historyDf.to_csv(
        results_dir / experiment_name / f"{experiment_name}_training_history.csv",
        index_label="epoch",
    )

    return (train_losses, val_losses, train_accs, val_accs, macro_f1s, weighted_f1s)

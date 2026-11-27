# from src.models.DenseNet121 import transfrLrnDenseNet121
from time import time
from pathlib import Path
import pandas as pd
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

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    # weighted_f1 = f1_score(all_labels, all_preds, average="weighted")

    return (epoch_loss, epoch_acc, macro_f1) #, weighted_f1)


def train_model(
    model, criterion, optimizer,
    scheduler, scheduler_on, num_epochs,
    train_loader, val_loader, device
):

    results_dir = Path("experiments")
    results_dir.mkdir(parents=True, exist_ok=True)
    history = {}

    best_macro_f1 = float("-inf")

    train_losses = []
    val_losses = []

    train_accs = []
    val_accs = []

    macro_f1s = []      # val_weighted_f1s = []

    for epoch in range(num_epochs):
        epoch_start = time.time()

        epoch_train_loss, epoch_train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        epoch_end = time.time()
        epoch_duration = (epoch_end - epoch_start)/60  # in minutes

        epoch_val_loss, epoch_val_acc, epoch_macro_f1 = validate(model, val_loader, criterion, device)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)
        macro_f1s.append(epoch_macro_f1)
        # val_weighted_f1s.append(val_weighted_f1)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Completed in {epoch_duration:.2f} mins"
            f"Train Loss: {epoch_train_loss:.4f} "
            f"Train Acc: {epoch_train_acc:.4f} "
            f"Val Loss: {epoch_val_loss:.4f} "
            f"Val Acc: {epoch_val_acc:.4f} "
            f"Macro F1: {epoch_macro_f1:.4f}"
            # f"Val Weighted F1: {val_weighted_f1:.4f}"
        )

        history[epoch + 1] = {
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "valid_acc": epoch_val_acc,
            "valid_loss": epoch_val_loss,
            "f1_macro": epoch_macro_f1,
        }

        # save best model
        if epoch_macro_f1 > best_macro_f1:

            best_macro_f1 = epoch_macro_f1

            (results_dir/"densenet121(baseline)").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), results_dir/"densenet121(baseline)"/"best_DN121_BLn.pth")

            print(f"New best model saved. " f"Macro F1 = {epoch_macro_f1:.4f}")

        if scheduler is not None:
            if scheduler_on == "valid_acc":
                scheduler.step(val_accs[-1])
            elif scheduler_on == "train_loss":
                scheduler.step(train_losses[-1])
            elif scheduler_on == "valid_loss":
                scheduler.step(val_losses[-1])
            else:
                raise ValueError(
                    "scheduler_on must be one of: valid_acc, train_loss, valid_loss"
                )

    historyDf = pd.DataFrame.from_dict(history, orient="index")
    historyDf.to_csv("training_history.csv", index_label="epoch")

    return (train_losses, val_losses, train_accs, val_accs, macro_f1s)

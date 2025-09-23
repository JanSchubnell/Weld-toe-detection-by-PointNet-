# train_semseg.py
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

import numpy as np
from tqdm import tqdm
import torch
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
from data_utils.weld_dataset import WeldDataset
from models.pointnet2_sem_seg import get_model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from collections import Counter


# Function to count class frequencies in all files
def count_class_frequencies(dataset_dir, num_classes=3):
    class_counts = np.zeros(num_classes)  # Initialize class counts
    print("Counting class frequencies across all files...")
    for filename in os.listdir(dataset_dir):
        file_path = os.path.join(dataset_dir, filename)
        if os.path.isfile(file_path) and filename.endswith(".txt"):  # Only process .txt files
            try:
                data = np.loadtxt(file_path)  # Load file
                labels = data[:, -1].astype(int)  # Assuming labels are in the last column
                counts = Counter(labels)
                for class_idx in range(num_classes):
                    class_counts[class_idx] += counts.get(class_idx, 0)  # Accumulate counts
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    print(f"Class counts: {class_counts}")
    return class_counts


# Function to calculate accuracy
def calculate_accuracy(pred, labels):
    pred_choice = pred.data.max(2)[1].cpu().numpy().flatten()
    labels = labels.cpu().numpy().flatten()

    overall_correct = np.sum(pred_choice == labels)
    overall_total = len(labels)
    overall_accuracy = overall_correct / overall_total * 100.0

    cm = confusion_matrix(labels, pred_choice, labels=[0, 1, 2])
    per_class_correct = cm.diagonal()
    per_class_total = cm.sum(axis=1)

    per_class_accuracy = np.divide(
        per_class_correct,
        per_class_total,
        out=np.zeros_like(per_class_correct, dtype=float),
        where=per_class_total != 0,
    ) * 100.0

    return overall_accuracy, per_class_accuracy


# Function to calculate per-class losses
def calculate_per_class_loss(pred, labels, num_classes):
    pred_flat = pred.reshape(-1, num_classes).float()  # Ensure float type
    labels_flat = labels.reshape(-1)

    per_class_loss = np.zeros(num_classes)
    total_class_counts = np.zeros(num_classes)

    for class_idx in range(num_classes):
        mask = (labels_flat == class_idx)
        class_count = mask.sum().item()
        if class_count > 0:
            class_loss = F.nll_loss(
                pred_flat[mask], labels_flat[mask], reduction="sum"
            ).item()
            per_class_loss[class_idx] += class_loss
            total_class_counts[class_idx] += class_count

    per_class_loss = np.divide(
        per_class_loss,
        total_class_counts,
        out=np.zeros_like(per_class_loss),
        where=total_class_counts != 0,
    )

    return per_class_loss


# Function to create k-fold dataloaders
def create_kfold_loaders(dataset, k=5, batch_size=16, shuffle=True, num_workers=1):
    kfold = KFold(n_splits=k, shuffle=shuffle, random_state=42)
    folds = []

    for train_idx, val_idx in kfold.split(dataset):
        train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)

        train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers)
        val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sampler, num_workers=num_workers)

        folds.append((train_loader, val_loader))
    
    return folds


# Function to validate the model
def validate_model(model, dataloader, num_classes, class_weights=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    total_per_class_accuracy = np.zeros(num_classes)
    total_per_class_loss = np.zeros(num_classes)
    total_batches = len(dataloader)

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation", leave=False)
        for points, labels in pbar:
            points, labels = points.to(device), labels.to(device)
            points = points.transpose(2, 1)

            pred, _ = model(points)
            loss = F.nll_loss(
                pred.reshape(-1, num_classes).float(),  # Ensure float type
                labels.reshape(-1),
                weight=class_weights.float() if class_weights is not None else None,  # Ensure float type
                ignore_index=-1,
            )
            total_loss += loss.item()

            batch_accuracy, batch_per_class_accuracy = calculate_accuracy(pred, labels)
            total_accuracy += batch_accuracy
            total_per_class_accuracy += batch_per_class_accuracy

            batch_per_class_loss = calculate_per_class_loss(pred, labels, num_classes)
            total_per_class_loss += batch_per_class_loss

    avg_loss = total_loss / total_batches
    avg_accuracy = total_accuracy / total_batches
    avg_per_class_accuracy = total_per_class_accuracy / total_batches
    avg_per_class_loss = total_per_class_loss / total_batches

    print("\nValidation Metrics:")
    print(f"Overall Loss: {avg_loss:.4f}, Overall Accuracy: {avg_accuracy:.2f}%")
    print(f"Per-Class Accuracy: {avg_per_class_accuracy}")
    print(f"Per-Class Loss: {avg_per_class_loss}")

    return avg_loss, avg_accuracy, avg_per_class_accuracy, avg_per_class_loss


# Function to plot and save metrics
def plot_metrics(training_metrics, validation_metrics, save_path, description, metric_type, num_classes):
    os.makedirs(save_path, exist_ok=True)

    for class_idx in range(num_classes):
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(training_metrics[class_idx]) + 1)

        plt.plot(epochs, training_metrics[class_idx], label=f"Training {metric_type.capitalize()}", linestyle="-")
        plt.plot(epochs, validation_metrics[class_idx], label=f"Validation {metric_type.capitalize()}", linestyle="--")

        plt.title(f"Class {class_idx} {metric_type.capitalize()} Over Epochs - {description}")
        plt.xlabel("Epochs")
        plt.ylabel(metric_type.capitalize())
        plt.legend()
        plt.grid(True)

        graph_save_path = os.path.join(save_path, f"{description}_Class_{class_idx}_{metric_type}.png")
        plt.savefig(graph_save_path)
        plt.close()
        print(f"Saved {metric_type} graph for Class {class_idx} to {graph_save_path}")


# Function to train with k-fold cross-validation
def train_model_with_kfold(model, dataset, num_epochs, k, save_dir, description, num_classes, class_weights):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    folds = create_kfold_loaders(dataset, k=k, batch_size=16)

    best_val_accuracy = 0
    best_train_accuracy = 0
    best_model_val_path = os.path.join(save_dir, "best_model_val.pth")
    best_model_train_path = os.path.join(save_dir, "best_model_train.pth")

    training_per_class_accuracies = [[] for _ in range(num_classes)]
    training_per_class_losses = [[] for _ in range(num_classes)]
    validation_per_class_accuracies = [[] for _ in range(num_classes)]
    validation_per_class_losses = [[] for _ in range(num_classes)]

    for fold_idx, (train_loader, val_loader) in enumerate(folds):
        print(f"\nStarting Fold {fold_idx + 1}/{k}...")
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs} for Fold {fold_idx + 1}/{k}")
            model.train()

            total_train_loss = 0.0
            total_train_accuracy = 0.0
            total_train_per_class_accuracy = np.zeros(num_classes)
            total_train_per_class_loss = np.zeros(num_classes)

            for points, labels in tqdm(train_loader, desc="Training"):
                points, labels = points.to(device), labels.to(device)
                points = points.transpose(2, 1)

                optimizer.zero_grad()
                pred, _ = model(points)
                loss = F.nll_loss(
                    pred.reshape(-1, num_classes).float(),  # Ensure float type
                    labels.reshape(-1),
                    weight=class_weights.float(),  # Ensure float type
                    ignore_index=-1,
                )
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()

                accuracy, per_class_accuracy = calculate_accuracy(pred, labels)
                total_train_accuracy += accuracy
                total_train_per_class_accuracy += per_class_accuracy

                per_class_loss = calculate_per_class_loss(pred, labels, num_classes)
                total_train_per_class_loss += per_class_loss

            avg_train_loss = total_train_loss / len(train_loader)
            avg_train_accuracy = total_train_accuracy / len(train_loader)
            avg_train_per_class_accuracy = total_train_per_class_accuracy / len(train_loader)
            avg_train_per_class_loss = total_train_per_class_loss / len(train_loader)

            print("\nTraining Metrics:")
            print(f"Overall Loss: {avg_train_loss:.4f}, Overall Accuracy: {avg_train_accuracy:.2f}%")
            print(f"Per-Class Accuracy: {avg_train_per_class_accuracy}")
            print(f"Per-Class Loss: {avg_train_per_class_loss}")

            val_loss, val_accuracy, val_per_class_accuracy, val_per_class_loss = validate_model(
                model, val_loader, num_classes, class_weights
            )

            for class_idx in range(num_classes):
                training_per_class_accuracies[class_idx].append(avg_train_per_class_accuracy[class_idx])
                training_per_class_losses[class_idx].append(avg_train_per_class_loss[class_idx])
                validation_per_class_accuracies[class_idx].append(val_per_class_accuracy[class_idx])
                validation_per_class_losses[class_idx].append(val_per_class_loss[class_idx])

            if avg_train_accuracy > best_train_accuracy:
                best_train_accuracy = avg_train_accuracy
                torch.save(model.state_dict(), best_model_train_path)
                print(f"Best training model updated with Training Accuracy: {best_train_accuracy:.2f}%")

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), best_model_val_path)
                print(f"Best validation model updated with Validation Accuracy: {best_val_accuracy:.2f}%")

    plot_metrics(training_per_class_accuracies, validation_per_class_accuracies, save_dir, description, "accuracy", num_classes)
    plot_metrics(training_per_class_losses, validation_per_class_losses, save_dir, description, "loss", num_classes)


# Main function
def main():
    dataset_dir = "data/train_welds/train_filletwelds"
    num_classes = 3
    num_epochs = 8
    k = 5
    save_dir = "models"

    class_counts = count_class_frequencies(dataset_dir, num_classes=num_classes)
    class_weights = 1.0 / class_counts
    class_weights = torch.tensor(class_weights / class_weights.sum()).to("cuda" if torch.cuda.is_available() else "cpu")

    dataset = WeldDataset(dataset_dir)
    model = get_model(num_classes)

    train_model_with_kfold(model, dataset, num_epochs, k, save_dir, "Fillet Welds", num_classes, class_weights)


if __name__ == "__main__":
    main()

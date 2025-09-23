# train_semseg.py
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data_utils.weld_dataset import WeldDataset
from models.pointnet2_sem_seg import get_model
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt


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
    pred_flat = pred.reshape(-1, num_classes)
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


# Function to plot and save per-class metrics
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


# Function to plot and save total accuracy and loss metrics
def plot_total_metrics(training_metric, validation_metric, save_path, description, metric_type):
    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(training_metric) + 1)

    plt.plot(epochs, training_metric, label=f"Training {metric_type.capitalize()}", linestyle="-")
    plt.plot(epochs, validation_metric, label=f"Validation {metric_type.capitalize()}", linestyle="--")
    plt.title(f"Total {metric_type.capitalize()} Over Epochs - {description}")
    plt.xlabel("Epochs")
    plt.ylabel(metric_type.capitalize())
    plt.legend()
    plt.grid(True)

    graph_save_path = os.path.join(save_path, f"{description}_Total_{metric_type.capitalize()}.png")
    plt.savefig(graph_save_path)
    plt.close()
    print(f"Saved Total {metric_type.capitalize()} graph to {graph_save_path}")


# Validation Function
def validate_model(model, dataloader, num_classes):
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

            loss = F.nll_loss(pred.reshape(-1, num_classes), labels.reshape(-1), ignore_index=-1)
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

    return avg_loss, avg_accuracy, avg_per_class_accuracy, avg_per_class_loss


# Training Function
def train_model(model, train_loader, num_epochs, save_dir, description, num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Metrics storage
    training_total_accuracy = []
    validation_total_accuracy = []
    training_total_loss = []
    validation_total_loss = []
    training_per_class_accuracies = [[] for _ in range(num_classes)]
    training_per_class_losses = [[] for _ in range(num_classes)]
    validation_per_class_accuracies = [[] for _ in range(num_classes)]
    validation_per_class_losses = [[] for _ in range(num_classes)]

    best_train_model_path = os.path.join(save_dir, f"best_model_train_{description}.pth")
    best_val_model_path = os.path.join(save_dir, f"best_model_val_{description}.pth")

    for epoch in range(num_epochs):
        # Feedback Mechanism: Load the best training model from the saved file
        if os.path.exists(best_train_model_path):
            model.load_state_dict(torch.load(best_train_model_path, map_location=device))
            print(f"Loaded best model from {best_train_model_path} for Epoch {epoch + 1}")

        model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        total_per_class_accuracy = np.zeros(num_classes)
        total_per_class_loss = np.zeros(num_classes)

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Training")
        for points, labels in pbar:
            points, labels = points.to(device), labels.to(device)
            points = points.transpose(2, 1)

            optimizer.zero_grad()
            pred, _ = model(points)

            loss = F.nll_loss(pred.reshape(-1, num_classes), labels.reshape(-1), ignore_index=-1)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            batch_accuracy, batch_per_class_accuracy = calculate_accuracy(pred, labels)
            total_accuracy += batch_accuracy
            total_per_class_accuracy += batch_per_class_accuracy

            batch_per_class_loss = calculate_per_class_loss(pred, labels, num_classes)
            total_per_class_loss += batch_per_class_loss

        avg_train_loss = total_loss / len(train_loader)
        avg_train_accuracy = total_accuracy / len(train_loader)
        avg_train_per_class_accuracy = total_per_class_accuracy / len(train_loader)
        avg_train_per_class_loss = total_per_class_loss / len(train_loader)

        training_total_loss.append(avg_train_loss)
        training_total_accuracy.append(avg_train_accuracy)
        for class_idx in range(num_classes):
            training_per_class_accuracies[class_idx].append(avg_train_per_class_accuracy[class_idx])
            training_per_class_losses[class_idx].append(avg_train_per_class_loss[class_idx])

        torch.save(model.state_dict(), best_train_model_path)

        # Validation
        val_loss, val_accuracy, val_per_class_accuracy, val_per_class_loss = validate_model(model, train_loader, num_classes)

        validation_total_loss.append(val_loss)
        validation_total_accuracy.append(val_accuracy)
        for class_idx in range(num_classes):
            validation_per_class_accuracies[class_idx].append(val_per_class_accuracy[class_idx])
            validation_per_class_losses[class_idx].append(val_per_class_loss[class_idx])

        torch.save(model.state_dict(), best_val_model_path)

        # Print metrics
        print(f"\nEpoch [{epoch+1}/{num_epochs}] Summary")
        print(f"Training - Loss: {avg_train_loss:.4f}, Accuracy: {avg_train_accuracy:.2f}%")
        print(f"Per-Class Training Accuracy: {avg_train_per_class_accuracy}")
        print(f"Per-Class Training Loss: {avg_train_per_class_loss}")
        print(f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}%")
        print(f"Per-Class Validation Accuracy: {val_per_class_accuracy}")
        print(f"Per-Class Validation Loss: {val_per_class_loss}")

    # Plot graphs
    plot_total_metrics(training_total_accuracy, validation_total_accuracy, save_dir, description, "accuracy")
    plot_total_metrics(training_total_loss, validation_total_loss, save_dir, description, "loss")
    plot_metrics(training_per_class_losses, validation_per_class_losses, save_dir, description, "loss", num_classes)
    plot_metrics(training_per_class_accuracies, validation_per_class_accuracies, save_dir, description, "accuracy", num_classes)


# Main function
def main():
    num_classes = 3
    num_epochs = 50
    batch_size = 16
    save_dir = "models"

    train_data_dir = "data/train_welds/train_filletwelds"
    train_dataset = WeldDataset(train_data_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=1)

    model = get_model(num_classes)

    train_model(model, train_loader, num_epochs, save_dir, "Fillet Welds", num_classes)


if __name__ == "__main__":
    main()

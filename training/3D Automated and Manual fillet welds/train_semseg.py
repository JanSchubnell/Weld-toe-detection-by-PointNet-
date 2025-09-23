# train_semseg.py
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data_utils.weld_dataset import get_weld_dataloaders
from models.pointnet2_sem_seg import get_model
import numpy as np
from tqdm import tqdm

# Compute class weights dynamically
def compute_class_weights(dataset, num_classes, alpha=0.1):
    
    labels = np.concatenate([data[1].numpy().flatten() for data in dataset])
    labels = labels[labels >= 0]  # Exclude padding (-1) before bincount


    class_counts = np.bincount(labels, minlength=num_classes)
    total_points = np.sum(class_counts)

    class_weights = total_points / (num_classes * class_counts + alpha * total_points)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    print("\nUpdated Class Weights:", class_weights.numpy())
    return class_weights

# Compute overall and per-class accuracy
def compute_accuracy(pred, labels, num_classes):
    pred_labels = pred.argmax(dim=1)
    mask = labels != -1  # Ignore padding labels
    correct = (pred_labels[mask] == labels[mask]).sum().item()
    total = mask.sum().item()

    # Per-class accuracy
    class_correct = torch.zeros(num_classes).to(labels.device)
    class_total = torch.zeros(num_classes).to(labels.device)

    for i in range(num_classes):
        class_mask = (labels == i) & mask
        class_correct[i] = (pred_labels[class_mask] == labels[class_mask]).sum().item()
        class_total[i] = class_mask.sum().item()

    class_acc = class_correct / (class_total + 1e-8)  # Avoid division by zero
    overall_acc = correct / (total + 1e-8)

    return overall_acc, class_acc.cpu().numpy()

# Load the best Training model if available
def load_best_train_model(model, save_dir):
    best_train_model_path = os.path.join(save_dir, "best_train_model.pth")
    if os.path.exists(best_train_model_path):
        model.load_state_dict(torch.load(best_train_model_path))
        print("Loaded Best Training Model for Feedback Learning")
    return model

# Validation function
def validate_model(model, dataloader, num_classes, device):
    model.eval()
    total_loss = 0.0
    total_accuracy = 0.0
    total_batches = len(dataloader)
    per_class_acc = np.zeros(num_classes)

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation", leave=False)
        for points, labels in pbar:
            points, labels = points.to(device), labels.to(device)
            points = points.transpose(2, 1)

            pred, _ = model(points)
            loss = F.nll_loss(pred.reshape(-1, num_classes), labels.reshape(-1), ignore_index=-1)
            total_loss += loss.item()

            overall_acc, class_acc = compute_accuracy(pred.reshape(-1, num_classes), labels.reshape(-1), num_classes)
            total_accuracy += overall_acc
            per_class_acc += class_acc

    avg_loss = total_loss / total_batches
    avg_accuracy = total_accuracy / total_batches
    per_class_acc /= total_batches

    return avg_loss, avg_accuracy, per_class_acc

# Training function
def train_model(model, train_loader, val_loader, num_epochs, save_dir, description, num_classes, class_weights, device):
    model.to(device)
    class_weights = class_weights.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-3)

    best_train_loss = float("inf")
    best_val_loss = float("inf")

    os.makedirs(save_dir, exist_ok=True)

    # Load best training model at the start for feedback learning
    model = load_best_train_model(model, save_dir)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        total_batches = len(train_loader)
        per_class_acc = np.zeros(num_classes)

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Training")
        for points, labels in pbar:
            points, labels = points.to(device), labels.to(device)
            points = points.transpose(2, 1)

            optimizer.zero_grad()
            pred, _ = model(points)

            loss = F.nll_loss(pred.reshape(-1, num_classes), labels.reshape(-1), weight=class_weights, ignore_index=-1)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            overall_acc, class_acc = compute_accuracy(pred.reshape(-1, num_classes), labels.reshape(-1), num_classes)
            total_accuracy += overall_acc
            per_class_acc += class_acc

        avg_train_loss = total_loss / total_batches
        avg_train_accuracy = total_accuracy / total_batches
        per_class_acc /= total_batches

        print(f"\n[Epoch {epoch+1}] TRAINING RESULTS:")
        print(f"Total Accuracy: {avg_train_accuracy*100:.2f}%")
        for i in range(num_classes):
            print(f"Class {i} Accuracy: {per_class_acc[i]*100:.2f}%")

        # Validate
        val_loss, val_accuracy, val_class_acc = validate_model(model, val_loader, num_classes, device)

        print(f"\n[Epoch {epoch+1}] VALIDATION RESULTS:")
        print(f"Total Accuracy: {val_accuracy*100:.2f}%")
        for i in range(num_classes):
            print(f"Class {i} Accuracy: {val_class_acc[i]*100:.2f}%")

        # Save best train model
        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_train_model.pth"))
            print("Saved Best Train Model")

        # Save best validation model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_val_model.pth"))
            print("Saved Best Validation Model")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = get_weld_dataloaders("data/welds/train_filletwelds", "data/welds/train_filletwelds")

    class_weights = compute_class_weights(train_loader.dataset, num_classes=3).to(device)

    model = get_model(num_classes=3).to(device)

    train_model(model, train_loader, val_loader, num_epochs=800, save_dir="models", description="Fillet Welds",
                num_classes=3, class_weights=class_weights, device=device)

if __name__ == "__main__":
    main()

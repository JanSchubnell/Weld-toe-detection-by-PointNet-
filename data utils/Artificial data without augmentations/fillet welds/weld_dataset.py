import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import random
import math

class WeldDataset(Dataset):
    def __init__(self, data_dir, num_points=1001, transform=None, augment=False):
        """
        Args:
            data_dir (str): Directory with the .txt files.
            num_points (int): Number of points to sample from each file.
            transform (callable, optional): Optional transform to be applied on a sample.
            augment (bool): Whether to apply augmentations to the data.
        """
        self.data_dir = data_dir
        self.num_points = num_points
        self.transform = transform
        self.augment = augment
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]
        self.data = [np.loadtxt(f) for f in self.files]  # Load all files

    def augment_data(self, points):
        """
        Applies augmentations to the input point cloud data.
        """
        
        # Shift: ±5 mm along x-direction, 75% probability
        if random.random() < 0.75:
            shift_x = random.uniform(-5, 5)
            points[:, 0] += shift_x  # Shift only the x-axis
        
        # Rotation: ±14°, 60% probability
        if random.random() < 0.6:
            angle = math.radians(random.uniform(-14, 14))  # Convert degrees to radians
            cos_val, sin_val = np.cos(angle), np.sin(angle)
            x, y = points[:, 0], points[:, 1]
            points[:, 0] = cos_val * x - sin_val * y
            points[:, 1] = sin_val * x + cos_val * y
        
        # Gaussian Noise: 1.1 μm, applied always
        noise_std = 5.0 / 1000  # Convert μm to mm
        points[:, :2] += np.random.normal(0, noise_std, points[:, :2].shape)
        
        # Remove Points: Remove 5% of points, 50% probability
        if random.random() < 0.5:
            num_points = points.shape[0]
            num_remove = int(0.05 * num_points)
            indices = np.random.choice(num_points, num_remove, replace=False)
            points = np.delete(points, indices, axis=0)
        
        # Remove Clusters: Remove 35 consecutive points, 20% probability
        if random.random() < 0.2 and points.shape[0] > 35:
            start_idx = random.randint(0, points.shape[0] - 35)
            points = np.delete(points, range(start_idx, start_idx + 35), axis=0)
        
        return points

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Fetch data
        data = self.data[idx]
        points = data[:, :6]  # xyzrgb
        labels = data[:, 6].astype(int)  # labels

        # Padding or truncating the number of points
        if points.shape[0] < self.num_points:
            pad_size = self.num_points - points.shape[0]
            points = np.pad(points, ((0, pad_size), (0, 0)), mode='constant', constant_values=0)
            labels = np.pad(labels, (0, pad_size), mode='constant', constant_values=-1)  # -1 for padded points
        elif points.shape[0] > self.num_points:
            indices = np.random.choice(points.shape[0], self.num_points, replace=False)
            points = points[indices]
            labels = labels[indices]

        # Apply augmentations if enabled
        if self.augment:
            points = self.augment_data(points)

        # Apply any transformations if necessary
        if self.transform:
            points, labels = self.transform(points, labels)

        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def get_weld_dataloaders(train_fillet_dir, test_fillet_dir, batch_size=16, augment=False):
    """
    Returns DataLoader objects for both training and testing, using the specific directories.

    Args:
        train_fillet_dir (str): Directory containing train_filletwelds.
        test_fillet_dir (str): Directory containing test_filletwelds.
        batch_size (int): Number of samples per batch to load.
        augment (bool): Whether to apply augmentations during training and testing.
    """

    # Create separate datasets for fillet welds for both train and test sets
    train_fillet_dataset = WeldDataset(data_dir=train_fillet_dir, augment=augment)
    test_fillet_dataset = WeldDataset(data_dir=test_fillet_dir, augment=augment)

    # Combine datasets for training and testing
    train_dataset = torch.utils.data.ConcatDataset([train_fillet_dataset])
    test_dataset = torch.utils.data.ConcatDataset([test_fillet_dataset])

    # Create DataLoaders for both training and testing
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=1)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=1)

    return train_loader, test_loader


# Example usage:
if __name__ == "__main__":
    train_fillet_dir = "data/train_welds/train_filletwelds"
    test_fillet_dir = "data/test_welds/test_filletwelds"

    # Augmentation enabled
    train_loader, test_loader = get_weld_dataloaders(train_fillet_dir, test_fillet_dir, augment=False)

    # Print the number of samples
    print(f"Training dataset size: {len(train_loader.dataset)}")
    print(f"Testing dataset size: {len(test_loader.dataset)}")

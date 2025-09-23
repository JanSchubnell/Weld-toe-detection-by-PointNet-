import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

class WeldDataset(Dataset):
    def __init__(self, data_dir, num_points=30000, transform=None):
        """
        Args:
            data_dir (str): Directory containing .txt files.
            num_points (int): Number of points to sample from each file.
            transform (callable, optional): Transformations to apply.
        """
        self.data_dir = data_dir
        self.num_points = num_points
        self.transform = transform
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]

        self.data = []
        self.valid_files = []

        for f in self.files:
            try:
                # Open file safely
                with open(f, "r", encoding="utf-8", errors="ignore") as file:
                    raw_data = np.loadtxt(file, dtype=np.float32, delimiter=" ", comments="#", ndmin=2)

                # Drop rows where column count is incorrect
                if raw_data.shape[1] != 7:
                    print(f"Skipping file {f} due to incorrect column count: {raw_data.shape[1]}")
                    continue

                self.data.append(raw_data)
                self.valid_files.append(f)

            except Exception as e:
                print(f"Error reading file {f}: {e}")

        if len(self.data) == 0:
            raise ValueError("No valid data files found! Check dataset for errors.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx]
        points = data[:, :6]  # XYZ + RGB
        labels = data[:, 6].astype(int)  # Labels

        # Ensure correct number of points
        if points.shape[0] < self.num_points:
            pad_size = self.num_points - points.shape[0]
            points = np.pad(points, ((0, pad_size), (0, 0)), mode='constant', constant_values=0)
            labels = np.pad(labels, (0, pad_size), mode='constant', constant_values=-1)  # -1 = Padding
        elif points.shape[0] > self.num_points:
            indices = np.random.choice(points.shape[0], self.num_points, replace=False)
            points = points[indices]
            labels = labels[indices]

        if self.transform:
            points, labels = self.transform(points, labels)

        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

def get_weld_dataloaders(train_dir, test_dir, batch_size=8):
    """
    Returns DataLoader objects for training and validation.

    Args:
        train_dir (str): Path to train data directory.
        test_dir (str): Path to test data directory.
        batch_size (int): Batch size (reduce if memory issue).
    """
    train_dataset = WeldDataset(data_dir=train_dir)
    test_dataset = WeldDataset(data_dir=test_dir)

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("One or both datasets are empty. Check file paths and content.")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, test_loader

if __name__ == "__main__":
    train_loader, test_loader = get_weld_dataloaders("data/welds/train_filletwelds", "data/welds/test_filletwelds")
    print(f"Training dataset size: {len(train_loader.dataset)}")
    print(f"Testing dataset size: {len(test_loader.dataset)}")

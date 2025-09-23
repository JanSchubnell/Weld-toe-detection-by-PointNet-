import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

class WeldDataset(Dataset):
    def __init__(self, data_dir, num_points=450, transform=None):
        """
        Args:
            data_dir (str): Directory with the .txt files.
            num_points (int): Number of points to sample from each file.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_dir = data_dir
        self.num_points = num_points
        self.transform = transform
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]
        self.data = [np.loadtxt(f) for f in self.files]  # Load all files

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

        # Apply any transformations if necessary
        if self.transform:
            points, labels = self.transform(points, labels)

        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def get_weld_dataloaders(train_fillet_dir, test_fillet_dir, batch_size=16):
    """
    Returns DataLoader objects for both training and testing, using the specific directories.

    Args:
        train_butt_dir (str): Directory containing train_buttwelds.
        train_fillet_dir (str): Directory containing train_filletwelds.
        test_butt_dir (str): Directory containing test_buttwelds.
        test_fillet_dir (str): Directory containing test_filletwelds.
        batch_size (int): Number of samples per batch to load.
    """

    # Create separate datasets for buttwelds and filletwelds for both train and test sets
    
    train_fillet_dataset = WeldDataset(data_dir=train_fillet_dir)
    
    test_fillet_dataset = WeldDataset(data_dir=test_fillet_dir)

    # Combine the buttwelds and filletwelds datasets for training and testing
    train_dataset = torch.utils.data.ConcatDataset([train_fillet_dataset])
    test_dataset = torch.utils.data.ConcatDataset([test_fillet_dataset])

    # Create DataLoaders for both training and testing
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=1)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=1)

    return train_loader, test_loader


# Example usage:
if __name__ == "__main__":
    
    train_fillet_dir = "data/welds/train_filletwelds"
    
    test_fillet_dir = "data/welds/test_filletwelds"

    train_loader, test_loader = get_weld_dataloaders(train_fillet_dir, test_fillet_dir)

    # Print the number of samples
    print(f"Training dataset size: {len(train_loader.dataset)}")
    print(f"Testing dataset size: {len(test_loader.dataset)}")

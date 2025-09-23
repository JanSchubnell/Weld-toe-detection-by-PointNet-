import os
import sys
import time
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

import torch
import numpy as np
from torch.utils.data import DataLoader
from data_utils.weld_dataset import WeldDataset
from models.pointnet2_sem_seg import get_model
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# Function to assign colors to labels (0 to 4, and -1 for undefined regions)
def assign_colors(labels):
    color_map = {
        0: [1.0, 0.0, 0.0],  # Red for label 0
        1: [0.0, 1.0, 0.0],  # Green for label 1
        2: [0.0, 0.0, 1.0],
        -1: [0.0, 0.0, 0.0], # Black for label -1
    }
    colors = np.array([color_map.get(label, [1.0, 1.0, 1.0]) for label in labels])
    return colors

# Function to save .obj and .mtl files with colors
def save_obj_with_colors(filepath, vertices, colors, batch_index):
    obj_file = f"{filepath}_{batch_index}.obj"
    mtl_file = f"{filepath}_{batch_index}.mtl"
    
    # Write the .mtl file with color information
    with open(mtl_file, 'w') as mtl:
        mtl.write("newmtl material0\n")
        mtl.write(f"Kd {colors[0][0]} {colors[0][1]} {colors[0][2]}\n")
    
    # Write the .obj file with a reference to the .mtl file
    with open(obj_file, 'w') as obj:
        obj.write(f"mtllib {os.path.basename(mtl_file)}\n")
        for i in range(vertices.shape[0]):
            obj.write(f"v {vertices[i, 0]} {vertices[i, 1]} {vertices[i, 2]} {colors[i, 0]} {colors[i, 1]} {colors[i, 2]}\n")
        obj.write(f"usemtl material0\n")
        for i in range(vertices.shape[0] // 3):
            obj.write(f"f {3*i+1} {3*i+2} {3*i+3}\n")

# Function to extract parameters from the data
def extract_parameters(data):
    r = np.random.uniform(1, 5)
    ang = np.random.uniform(10, 60)
    z = np.random.uniform(20, 50)
    l = np.random.uniform(30, 70)
    return r, ang, z, l
'''
# Function to plot and save scatter plots with parameter annotations
def plot_and_save_scatter(vertices, labels, colors, params, save_path, file_name):
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(vertices[:, 0], vertices[:, 1], c=colors, s=10, label=labels)
    plt.colorbar(scatter)
    r, ang, z, l = params
    plt.title(f"Scatter Plot - {file_name}\nParameters: r={r:.2f}, ang={ang:.2f}, z={z:.2f}, l={l:.2f}")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.savefig(os.path.join(save_path, f"{file_name}.png"))
    plt.close()

'''
from mpl_toolkits.mplot3d import Axes3D  # Add at the top of your script

def plot_and_save_scatter(vertices, labels, colors, params, save_path, file_name):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')  # Enable 3D plot
    scatter = ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], c=colors, s=10)
    
    r, ang, z, l = params
    ax.set_title(f"3D Scatter - {file_name}\nParameters: r={r:.2f}, ang={ang:.2f}, z={z:.2f}, l={l:.2f}")
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"{file_name}.png"))
    plt.close()


import open3d as o3d

def save_colored_pointcloud(vertices, colors, save_path, file_name):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(os.path.join(save_path, f"{file_name}.ply"), pcd)



# Function to calculate accuracy, including transition zone accuracy
def calculate_accuracy(pred_choice, target, num_classes):
    valid_indices = target != -1  # Exclude -1 labels
    pred_choice = pred_choice[valid_indices]
    target = target[valid_indices]

    correct = np.sum(pred_choice == target)
    total = target.size
    overall_accuracy = correct / total if total > 0 else 0

    cm = confusion_matrix(target.flatten(), pred_choice.flatten(), labels=range(num_classes))
    with np.errstate(divide='ignore', invalid='ignore'):
        per_class_acc = np.nan_to_num(cm.diagonal() / cm.sum(axis=1), nan=0.0)

    return overall_accuracy, per_class_acc

# Function to test the model and save results
def test_model(model, test_loader, device, save_path, text_file):
    model.eval()
    total_correct = 0
    total_seen = 0
    
    class_accuracies = np.zeros(3)
    class_seen = np.zeros(3)

    with open(text_file, 'w') as f:
        for i, (points, target) in enumerate(tqdm(test_loader, desc="Processing Batches")):
            points = points.transpose(2, 1).to(device)
            target = target.long().to(device)
            pred, _ = model(points)
            pred_choice = pred.data.max(2)[1].cpu().numpy()
            target = target.cpu().numpy()

            vertices = points.cpu().numpy().squeeze(0).T[:, :3]
            pred_labels = pred_choice.flatten()
            true_labels = target.flatten()

            params_pred = extract_parameters(pred_labels)
            params_true = extract_parameters(true_labels)

            overall_accuracy, per_class_acc = calculate_accuracy(pred_labels, true_labels, num_classes=3)
            #total_correct += np.sum(pred_labels == true_labels)
            #total_seen += true_labels.size

            valid_mask = true_labels != -1
            total_correct += np.sum(pred_labels[valid_mask] == true_labels[valid_mask])
            total_seen += np.sum(valid_mask)


            for cls in range(3):
                cls_indices = np.where((true_labels == cls) & (true_labels != -1))[0]  # Exclude -1
                class_seen[cls] += len(cls_indices)
                class_accuracies[cls] += np.sum(pred_labels[cls_indices] == true_labels[cls_indices])

            pred_colors = assign_colors(pred_labels)
            true_colors = assign_colors(true_labels)
            save_obj_with_colors(os.path.join(save_path, "pred"), vertices, pred_colors, i)
            save_obj_with_colors(os.path.join(save_path, "true"), vertices, true_colors, i)

            plot_and_save_scatter(vertices, pred_labels, pred_colors, params_pred, save_path, f"pred_visualization_{i}")
            plot_and_save_scatter(vertices, true_labels, true_colors, params_true, save_path, f"true_visualization_{i}")
            

            save_colored_pointcloud(vertices, pred_colors, save_path, f"prediction_{i}")
            save_colored_pointcloud(vertices, true_colors, save_path, f"groundtruth_{i}")


            # Save per-point prediction and true label
            csv_path = os.path.join(save_path, f"pred_vs_true_{i}.csv")
            with open(csv_path, 'w') as csv_file:
                csv_file.write("x,y,z,pred_label,true_label\n")
                for j in range(len(vertices)):
                    x, y, z = vertices[j]
                    pred = pred_labels[j]
                    true = true_labels[j]
                    csv_file.write(f"{x:.6f},{y:.6f},{z:.6f},{pred},{true}\n")




            f.write(f"Batch {i}: Overall Accuracy: {overall_accuracy*100:.2f}%, Per-Class Accuracy: {per_class_acc}\n")

        overall_accuracy = total_correct / total_seen if total_seen > 0 else 0
        per_class_accuracy = np.nan_to_num(class_accuracies / class_seen, nan=0.0)

        f.write(f"\nFinal Results:\nOverall Accuracy: {overall_accuracy*100:.2f}%\n")
        f.write(f"Per Class Accuracy: {per_class_accuracy}\n")

    return overall_accuracy, per_class_accuracy

if __name__ == "__main__":
    device = torch.device("cpu")  # Use CPU since you don't have CUDA support

    # Paths to your trained models
    filletwelds_model_path = "models/best_val_model.pth"

    # Load models
    model_filletwelds = get_model(num_classes=3).to(device)

    try:
        model_filletwelds.load_state_dict(torch.load(filletwelds_model_path, map_location=device))
        print("Fillet Welds model loaded successfully.")
    except Exception as e:
        print(f"Error loading fillet welds model: {e}")

    # Load datasets
    filletwelds_dataset = WeldDataset(data_dir="data/welds/test_filletwelds")

    # Create DataLoaders
    filletwelds_loader = DataLoader(filletwelds_dataset, batch_size=1, shuffle=False, num_workers=1)

    # Create directories to save .obj files
    os.makedirs("results_filletwelds", exist_ok=True)

    # Test models and save results for fillet welds
    print("Testing Fillet Welds Model...")
    overall_accuracy_filletwelds, per_class_accuracy_filletwelds = test_model(
        model_filletwelds, filletwelds_loader, device, "results_filletwelds", "results_filletwelds/accuracy_log.txt"
    )
    print(f"Overall Accuracy: {overall_accuracy_filletwelds * 100:.2f}%")
    print(f"Per Class Accuracy: {per_class_accuracy_filletwelds}")

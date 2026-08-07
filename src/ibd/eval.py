"""
Model Evaluation functions for graph-based methods.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score

from ibd.config import SEED, set_seed
set_seed()

def reconstruct_adj_matrix(model, z: torch.Tensor) -> np.ndarray:
    """
    Reconstruct the adjacency matrix from the trained GAE model.
    
    Parameters
    ----------
    model: Trained VGAE model.
    z: Latent representations of the nodes (torch.Tensor).
    
    Returns:
    np.ndarray: Reconstructed adjacency matrix.
    """
    model.eval()
    with torch.no_grad():
        adj_recon = model.decoder.forward_all(z)

    print(f"Reconstructed adjacency matrix shape: {adj_recon.shape}")
    return adj_recon.cpu().numpy() # shape: (num_nodes, num_nodes)


# visualise original vs reconstructed adjacency matrix
def plot_adj_matrices(original: np.ndarray, reconstructed: np.ndarray, threshold: float = 0.5) -> None:
    """
    Plot original adjacency matrix, reconstructed probability matrix, and difference between thresholded reconstructed and original adjacency matrices.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # original adjacency matrix binary
    axes[0].imshow(original, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Original Adjacency Matrix")
    plt.colorbar(
        axes[0].imshow(original, cmap='gray', vmin=0, vmax=1), ax=axes[0], 
        label='Original Adjacency', orientation='horizontal', ticks=[0, 1]
    )

    # reconstructed probability matrix
    axes[1].imshow(reconstructed, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title("Reconstructed Probability Matrix")
    plt.colorbar(
        axes[1].imshow(reconstructed, cmap='viridis', vmin=0, vmax=1), ax=axes[1], 
        label='Reconstructed Probability', orientation='horizontal', ticks=[0, 0.5, 1]
    )

    # plot difference between original and reconstructed (thresholded) adjacency matrices
    reconstructed_binary = (reconstructed > threshold).astype(int)
    difference = reconstructed_binary - original  # 0 = correct, +1 = false positive, -1 = false negative

    axes[2].imshow(difference, cmap='RdBu', vmin=-1, vmax=1)
    axes[2].set_title("Difference (0 = correct, +1 = false positive, -1 = false negative)")
    plt.colorbar(axes[2].imshow(difference, cmap='RdBu', vmin=-1, vmax=1), ax=axes[2], 
                label='Difference (0 = correct, +1 = false positive, -1 = false negative)',
                ticks=[-1, 0, 1], orientation='horizontal')
    
    plt.tight_layout()
    plt.show()

# quantifying reconstruction performance using ROC AUC and Average Precision
def reconstruction_metrics(original: np.ndarray, reconstructed: np.ndarray) -> dict:
    """
    Compute reconstruction metrics (ROC AUC and Average Precision) for the reconstructed adjacency matrix.
    
    Parameters
    ----------
    original (np.ndarray): Original adjacency matrix (binary).
    reconstructed (np.ndarray): Reconstructed probability matrix (values between 0 and 1).
    
    Returns
    -------
    dict: Dictionary containing 'roc_auc' and 'average_precision'.
    """
    # Flatten the matrices
    original_flat = original.flatten()
    reconstructed_flat = reconstructed.flatten()

    # Compute ROC AUC
    roc_auc = roc_auc_score(original_flat, reconstructed_flat)

    # Compute Average Precision
    average_precision = average_precision_score(original_flat, reconstructed_flat)

    print(f"ROC AUC: {roc_auc:.4f} | Average Precision: {average_precision:.4f}")
    return {'roc_auc': roc_auc, 'average_precision': average_precision}


# Plot adjacency matrix with nodes ordered by cluster labels
def plot_adj_clustered(original: np.ndarray, reconstructed: np.ndarray, clusters: list, threshold: float = 0.5) -> None:
    """
    Plot original and reconstructed adjacency matrices with nodes ordered by cluster labels.
    
    Parameters
    ----------
    original (np.ndarray): Original adjacency matrix (binary).
    reconstructed (np.ndarray): Reconstructed probability matrix (values between 0 and 1).
    clusters (list): Cluster labels for each node.
    threshold (float): Threshold to binarize the reconstructed adjacency matrix for visualization.
    """
    # Get sorted indices based on cluster labels
    sorted_indices = np.argsort(clusters)
    
    # Sort original and reconstructed matrices
    original_sorted = original[sorted_indices][:, sorted_indices]
    reconstructed_sorted = reconstructed[sorted_indices][:, sorted_indices]

    plt.subplots(1, 2, figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_sorted, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    plt.title("Original Adjacency Matrix (Clustered)")
    plt.colorbar(plt.imshow(original_sorted, cmap='Blues', vmin=0, vmax=1), label='Original Adjacency', orientation='horizontal', ticks=[0, 1])
    boundary_indices = np.where(np.diff(clusters[sorted_indices]) != 0)[0]
    for idx in boundary_indices:
        plt.axhline(idx + 0.5, color='red', linestyle='--', linewidth=0.5)
        plt.axvline(idx + 0.5, color='red', linestyle='--', linewidth=0.5)

    plt.subplot(1, 2, 2)
    plt.imshow(reconstructed_sorted, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    plt.title("Reconstructed Probability Matrix (Clustered)")
    plt.colorbar(plt.imshow(reconstructed_sorted, cmap='Blues', vmin=0, vmax=1), label='Reconstructed Probability', orientation='horizontal', ticks=[0, 0.5, 1])
    boundary_indices = np.where(np.diff(clusters[sorted_indices]) != 0)[0]
    for idx in boundary_indices:
        plt.axhline(idx + 0.5, color='red', linestyle='--', linewidth=0.5)
        plt.axvline(idx + 0.5, color='red', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.show()

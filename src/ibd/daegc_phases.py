from ibd.config import set_seed, get_device, SEED
from ibd.models import DAEGC

# External imports
import numpy as np

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

set_seed()

def target_distribution(q: torch.Tensor) -> torch.Tensor:
    """
    Compute the target distribution P from soft assignments Q.

    p_ij = (q_ij^2 / f_j) / sum_j' (q_ij'^2 / f_j')

    where:
    - q_ij is the soft assignment of node i to cluster j
    - f_j = sum_i q_ij is the frequency of cluster j

    Parameters
    ----------
    q : torch.Tensor
        Soft cluster assignments of shape (num_nodes, n_clusters).

    Returns
    -------
    p : torch.Tensor
        Target distribution of shape (num_nodes, n_clusters).
    """
    weight = q ** 2 / torch.sum(q, dim=0)
    p = (weight.t() / torch.sum(weight, dim=1)).t()
    
    return p

# Phase 1: Pretraining the GAT encoder with reconstruction loss
def pretrain_gat(model: DAEGC, 
                 data: Data, # includes x, edge_index, edge_index_M
                 epochs: int,
                 lr: float,
                 device: torch.device) -> dict:
    """
    Pretrain the GAT encoder using reconstruction loss only.

    No cluster singal - learns embedding for graph structure

    The quality of pretraining detremins the quality of the Kmeans
    centroid initialisation in Phase 2.

    Parameters
    ----------
    model : DAEGC
        The DAEGC model.
    data : Data
        PyG Data object containing x, edge_index, edge_index_M.
    epochs : int
        Number of pretraining epochs.
    lr : float
        Learning rate for the optimizer.
    pretrain_dir : str
        Directory to save the pretrained model.
    
    Returns
    -------
    history : dict
        Dictionary containing reconstruction losses for each epoch.
    """

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_index_M = data.edge_index_M.to(device)
    num_nodes = data.num_nodes

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {'recon_loss': []}

    for epochs in range(epochs):
        model.train()
        optimizer.zero_grad()

        # foward: encoder + decoder only no clustering)
        z = model.encode(x, edge_index, edge_index_M)

        recon_loss = model.recon_loss(z, edge_index, num_nodes)

        recon_loss.backward()
        optimizer.step()

        loss_value = recon_loss.item()
        history['recon_loss'].append(loss_value)

    return model

# Phase 2: Initialize cluster centroids with Kmeans and fine-tune the model with clustering loss
def initialize_centroids(model: DAEGC,
                        data: Data,
                        n_clusters: int,
                        device: torch.device) -> dict:
    """
    Initialize cluster centroids with K-means.

    Parameters
    ----------
    model : DAEGC
        The DAEGC model.
    data : Data
        PyG Data object containing x, edge_index, edge_index_M.
    n_clusters : int
        Number of clusters for K-means initialization.
    device : torch.device
        Device to run the model on.
    random_state : int, optional
        Random state for K-means initialization, by default SEED

    Returns
    -------
    history : dict
        Dictionary containing reconstruction and clustering losses for each epoch.
    """


    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_index_M = data.edge_index_M.to(device)

    model.eval()

    with torch.no_grad():
        z_np = model.encode(x, edge_index, edge_index_M).cpu().numpy()

    kmeans = KMeans(n_clusters=n_clusters,
                    init='k-means++',
                    n_init=20,
                    random_state=SEED)
    
    initial_labels = kmeans.fit_predict(z_np)

    # overwrite cluster centroids in the model with Kmeans centres
    model.cluster_layer.initialise_from_kmeans(kmeans.cluster_centers_)

    sc = silhouette_score(z_np, initial_labels)

    # print(f"K-means centroids set (k={n_clusters})\nInitial Silhouette score: {sc:.4f}")
    # print(f"Cluster sizes: {np.bincount(initial_labels).tolist()}")

    return initial_labels

# Phase 3: Fine-tuning the model with clustering loss
def finetune(model: torch.nn.Module,
                   data: Data,
                    initial_labels: np.ndarray,
                    epochs: int,
                    lr: float,
                    beta: float, # weight for KL divergence loss
                    update_interval: int, # how often to update the target distribution P
                    convergence_delta: float, # threshold for convergence based on label change
                    patience: int,
                   device: torch.device,) -> dict:
    """
    Fine-tune the DAEGC model with clustering loss.

    Joint finetuning: reconstruction loss + clustering loss

    The target distribution P is updated every 'update_interval' epochs rather than every step
    This prevents P from changing too rapidly and allows the model to stabilize.

    Convergence is monitored by two signals:
        1. Change in cluster assignments (labels) between epochs
        2. Patience: If the model does not converge within 'patience' epochs, training stops early.

    Loss function:
        Total Loss = Recon Loss + beta * KL Divergence Loss

    Parameters
    ----------
    model : torch.nn.Module
        The DAEGC model.
    data : Data
        PyG Data object containing x, edge_index, edge_index_M.
    initial_labels : np.ndarray
        Initial cluster labels from K-means.
    epochs : int
        Number of fine-tuning epochs.
    lr : float
        Learning rate for the optimizer.  
    beta : float
        Weight for the KL divergence loss in the total loss.
    update_interval : int
        How often to update the target distribution P (in epochs).
    convergence_delta : float
        Threshold for convergence based on label change.
    patience : int
        Number of epochs to wait for convergence before stopping early.
    device : torch.device
        Device to run the model on.

    Returns
    -------
    history : dict
        Dictionary containing per-epoch reconstruction loss, kl loss, silhouette and delta (label change) for each epoch.
    """
    model.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_index_M = data.edge_index_M.to(device)
    num_nodes = data.num_nodes

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        'loss': [],
        'recon_loss': [],
        'kl_loss': [],
        'silhouette': [],
        'delta': []
    }

    # Initialize target distribution P using initial soft assignments Q
    model.eval()
    with torch.no_grad():
        _, q_init, _ = model(x, edge_index, edge_index_M)

    p = target_distribution(q_init).detach()  # Detach to prevent gradients from flowing through P

    prev_labels = initial_labels.copy()

    best_silhouette = -1.0
    patience_counter = 0
    best_model = None


    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        z, q, _ = model(x, edge_index, edge_index_M)

        # Compute losses
        recon_loss = model.recon_loss(z, edge_index, num_nodes)
        kl_loss = F.kl_div(q.log(), p, reduction='batchmean')  # KL divergence loss

        total_loss = recon_loss + beta * kl_loss

        total_loss.backward()
        optimizer.step()

        history['recon_loss'].append(recon_loss.item())
        history['kl_loss'].append(kl_loss.item())
        history['loss'].append(total_loss.item())

        if epoch ==0 :
            best_model = model  # Initialize best_model with the first model


        # Update target distribution P every 'update_interval' epochs
        if (epoch + 1) % update_interval == 0:
            with torch.no_grad():
                z_eval, q_eval, _ = model(x, edge_index, edge_index_M)

            # Recompute P
            p = target_distribution(q_eval).detach()

            # Hard cluster assignments from current soft assignments Q
            current_labels = q_eval.cpu().numpy().argmax(axis=1)

            # Fraction of nodes that changed since the last update
            delta = np.sum(current_labels != prev_labels) / num_nodes
            prev_labels = current_labels.copy()

            # Silhouette score for monitoring
            z_eval_np = z_eval.cpu().numpy()
            sc = silhouette_score(z_eval_np, current_labels) if len(np.unique(current_labels)) > 1 else -1.0

            history['silhouette'].append(sc)
            history['delta'].append(delta)

            # print(f"Epoch [{epoch + 1}/{epochs}]")
            # print(f"Recon Loss: {recon_loss.item():.4f} | KL Loss: {kl_loss.item():.4f}")
            # print(f"Silhouette: {sc:.4f}, Delta: {delta:.4f}")

            # Early stopping based on convergence criteria
            if delta < convergence_delta:
                # print(f"Convergence reached (delta < {convergence_delta}). Stopping training.")
                break

            # Early stopping based on patience
            if sc > best_silhouette:
                best_silhouette = sc
                patience_counter = 0

                # Save best model checkpoint
                best_model = model
                # print(f"Best model saved with silhouette score: {best_silhouette:.4f}")
            else:
                patience_counter += 1
                # print(f"No improvement in silhouette score. Patience counter: {patience_counter}/{patience}")

                if patience_counter >= patience:
                    # print(f"Early stopping triggered after {patience} epochs without improvement.")
                    break

        else:
            # On non-update epochs, carry forward last recorded values for logging
            history['silhouette'].append(history['silhouette'][-1] if history['silhouette'] else -1.0)
            history['delta'].append(history['delta'][-1] if history['delta'] else 1.0)

    return best_model

# Phase 4: Extract final cluster assignments and latent embeddings
def get_clusters(
        model: torch.nn.Module,
        data: Data) -> tuple:
    
    """
    Final foward pass to extract cluster assignments and latent space

    Hard labels = argmax(Q) from the final soft assignments Q

    Each node assigned to the cluster with highest Q probability

    Parameters
    ----------
    model : torch.nn.Module
        The DAEGC model.
    data : Data
        PyG Data object containing x, edge_index, edge_index_M.
    
    Returns
    -------
    labels : np.ndarray
        Hard cluster assignments of shape (num_nodes,).
    z_np : np.ndarray
        Latent embeddings of shape (num_nodes, latent_dim).
    q_np : np.ndarray
        Soft cluster assignments of shape (num_nodes, n_clusters).
    """

    # print("="*50)
    # print("Phase 4: Extracting final cluster assignments and latent embeddings")
    # print("="*50)


    x = data.x.to(get_device())
    edge_index = data.edge_index.to(get_device())
    edge_index_M = data.edge_index_M.to(get_device())

    model.eval()
    with torch.no_grad():
        z, q, _ = model(x, edge_index, edge_index_M)

    z_np = z.cpu().numpy()
    q_np = q.cpu().numpy()
    labels = q_np.argmax(axis=1)

    sc = silhouette_score(z_np, labels) if len(np.unique(labels)) > 1 else -1.0

    # print(f"Final Silhouette score: {sc:.4f}")
    # print(f"Final cluster sizes: {np.bincount(labels).tolist()}")


    return labels, z_np, q_np


# Full pipeline for DAEGC clustering
def run_daegc_pipeline(
        model: torch.nn.Module,
        data: Data,
        n_clusters: int,

        # Pretraining
        pretrain_epochs: int,
        pretrain_lr: float,

        # Fine-tuning
        finetune_epochs: int,
        finetune_lr: float,
        beta: float,
        update_interval: int,
        convergence_delta: float,
        patience: int,

        # Other
        device: torch.device = get_device()) -> tuple:
    
    """
    Full pipeline for DAEGC clustering, including pretraining, fine-tuning, and extracting final cluster assignments.

        Phase 1 saves pretrained GAT model to pretrain_path

        Phase 2 initializes cluster centroids with K-means using the pretrained embeddings

        Phase 3 fine-tunes the model with clustering loss and saves the best model to finetune_path

        Phase 4 extracts final cluster assignments and latent embeddings from the fine-tuned model

    Parameters
    ----------
    model : torch.nn.Module
        The DAEGC model.
    data : Data
        PyG Data object containing x, edge_index, edge_index_M
    n_clusters : int
        Number of clusters for K-means initialization.
    
    pretrain_epochs : int
        Number of pretraining epochs.
    pretrain_lr : float
        Learning rate for the pretraining optimizer.
    pretrain_path : str
        Path to save the pretrained model.

    finetune_epochs : int
        Number of fine-tuning epochs.
    finetune_lr : float
        Learning rate for the fine-tuning optimizer.
    beta : float
        Weight for the KL divergence loss in the total loss.
    update_interval : int
        How often to update the target distribution P (in epochs).
    convergence_delta : float
        Threshold for convergence based on label change.
    patience : int
        Number of epochs to wait for convergence before stopping early.
    finetune_path : str
        Path to save the best fine-tuned model.

    device : torch.device, optional
        Device to run the model on. Default is the device returned by get_device().
    random_state : int, optional
        Random state for K-means initialization, by default SEED
    """

    # Phase 1: Pretraining
    pretrain_model = pretrain_gat(model, 
                                     data, 
                                     epochs=pretrain_epochs, 
                                     lr=pretrain_lr, 
                                     device=device)

    model = pretrain_model  # Use the pretrained model for the next phases

    # Phase 2: Initialize cluster centroids with K-means
    initial_labels = initialize_centroids(model=model,
                                          data=data,
                                        n_clusters=n_clusters,
                                        device=device)    
    

    # Phase 3: Fine-tuning
    finetune_model = finetune(model=model,
                                      data=data,
                                      initial_labels=initial_labels,
                                      epochs=finetune_epochs,
                                      lr=finetune_lr,
                                      beta=beta,
                                      update_interval=update_interval,
                                      convergence_delta=convergence_delta,
                                      patience=patience,
                                      device=device)
    
    model = finetune_model  # Use the fine-tuned model for the next phase

    # Phase 4: Extract final cluster assignments and latent embeddings
    final_labels, z_np, q_np = get_clusters(model=model, data=data)

    print("DAEGC pipeline completed successfully.")

    return final_labels, z_np, q_np


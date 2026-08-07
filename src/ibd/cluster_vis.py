# internal imports
from ibd.config import SEED, set_seed

# plotting
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# decomposition latent space clusters to 2D for visualisation
from sklearn.decomposition import PCA
from umap import UMAP

import numpy as np
import os

set_seed()

def visualise_model_labels(latent_spaces, labels, projection, dataset, disease, save_dir=None):
    """
    Visualise all model latent spaces in 2D using PCA or UMAP, colored by their respective clustering labels.

    Parameters
    ----------
    latent_spaces : dict
        A dictionary where keys are model names and values are their corresponding latent space representations (numpy arrays).
    labels : dict
        A dictionary where keys are model names and values are their corresponding clustering labels (numpy arrays).
    projection : str
        The dimensionality reduction technique to use for visualization. Must be either 'pca' or 'umap'.
    dataset : str
        The name of the dataset (e.g., 'ukbb' or 'ibdome').
    disease : str
        The name of the disease (e.g., 'CD' or 'UC').
    save_dir : str, optional
        Directory to save the plots. If None, plots will not be saved.
    """

    dataset_map = {
        "ukbb": "UK Biobank",
        "ibdome": "IBDome"
    }

    colour_map = {
        -1: sns.color_palette("Set2")[2],  # noise points in HDBSCAN
        0: sns.color_palette("Set2")[0],
        1: sns.color_palette("Set2")[1],
        2: sns.color_palette("Set2")[3],
        3: sns.color_palette("Set2")[4],
        4: sns.color_palette("Set2")[5],
        5: sns.color_palette("Set2")[6],
    }

    fig = plt.figure(figsize=(20, 8.5))

    gs = gridspec.GridSpec(2, 6, 
                           figure=fig, 
                           hspace=0.45, # vertical space between subplots
                           wspace=0.35 # horizontal space between subplots
                           )
    
    ax1 = fig.add_subplot(gs[0, 0:2])  # VGAE KMeans
    ax2 = fig.add_subplot(gs[0, 2:4])  # DAEGC KMeans
    ax3 = fig.add_subplot(gs[0, 4:6])  # ARVGA KMeans
    ax4 = fig.add_subplot(gs[1, 1:3])  # VGAE HDBSCAN (excluding noise)
    ax5 = fig.add_subplot(gs[1, 3:5])  # ARVGA HDBSCAN (excluding noise)

    axes = [ax1, ax2, ax3, ax4, ax5]
    model_names = list(latent_spaces.keys())

    for i, (ax, model_name) in enumerate(zip(axes, model_names)):
        z = latent_spaces[model_name]
        model_labels = labels[model_name]

        z_2d = True if z.shape[1] == 2 else False

        if projection == 'pca':
            reducer = PCA(n_components=2)
        elif projection == 'umap':
            from umap import UMAP
            reducer = UMAP(n_components=2, random_state=SEED, n_jobs=1)
        else:
            raise ValueError("Projection must be either 'pca' or 'umap'")

        z_reduced = reducer.fit_transform(z) if z.shape[1] > 2 else z


        sns.scatterplot(x=z_reduced[:, 0] if not z_2d else z[:, 0],
                        y=z_reduced[:, 1] if not z_2d else z[:, 1],
                        hue=model_labels.flatten(), 
                        ax=ax, 
                        palette=colour_map,
                        s=40)
        ax.set_title(f"{model_name}", fontsize=14, fontweight='bold')

        if z_2d:
            ax.set_xlabel(f"Latent Dimension 1", fontsize=12)
            ax.set_ylabel(f"Latent Dimension 2", fontsize=12)
        else:

            if projection == 'pca':
                ax.set_xlabel(f"PC1 ({reducer.explained_variance_ratio_[0]:.2%})", fontsize=12)
                ax.set_ylabel(f"PC2 ({reducer.explained_variance_ratio_[1]:.2%})", fontsize=12)
            else:
                ax.set_xlabel(f"UMAP Component 1", fontsize=12)
                ax.set_ylabel(f"UMAP Component 2", fontsize=12)

        ax.tick_params(axis='both', labelsize=10)
        ax.legend(title="Cluster", loc='best', fontsize=10, title_fontsize=11)

    fig.suptitle(f"{projection.upper()} of Model Latent Representations Colored by Model Labels\n"
                 f"({dataset_map[dataset]} - {disease})",
                 fontsize=14, fontweight='bold')
    
    if save_dir:
        pdfs_dir = os.path.join(save_dir, "pdfs")
        os.makedirs(pdfs_dir, exist_ok=True)
        plt.savefig(os.path.join(pdfs_dir, f"{dataset}_{disease}_{projection}_model_labels.pdf"), 
                    bbox_inches='tight', 
                    facecolor='white',
                    backend='pdf')
        
        pngs_dir = os.path.join(save_dir, "pngs")
        os.makedirs(pngs_dir, exist_ok=True)
        plt.savefig(os.path.join(pngs_dir, f"{dataset}_{disease}_{projection}_model_labels.png"), 
                    dpi=300)

def visualise_consensus_labels(latent_spaces, consensus_labels, projection, dataset, disease, save_dir=None):
    """
    Visualise all model latent spaces in 2D using PCA or UMAP, colored by their respective consensus clustering labels.
    
    Works in similar way to visualise_model_labels, but uses consensus labels instead of model-specific labels.
    
    Parameters
    ----------
    latent_spaces : dict
        A dictionary where keys are model names and values are their corresponding latent space representations (numpy arrays).
    consensus_labels : np.array
        A numpy array of consensus clustering labels for all models.
    projection : str
        The dimensionality reduction technique to use for visualization. Must be either 'pca' or 'umap'.
    dataset : str
        The name of the dataset (e.g., 'ukbb' or 'ibdome).
    disease : str
        The name of the disease (e.g., 'CD' or 'UC').
    save_dir : str, optional
        Directory to save the plots. If None, plots will not be saved.
    """

    dataset_map = {
        "ukbb": "UK Biobank",
        "ibdome": "IBDome"
    }

    # use sns set 2 for consistent colours for clusters
    colour_map = {
        1: sns.color_palette("Set2")[0],
        2: sns.color_palette("Set2")[1],
        3: sns.color_palette("Set2")[2]
    }

    fig, axs = plt.subplots(1, len(latent_spaces), 
                            figsize=(13, 4.2), 
                            constrained_layout=True)
    
    for i, (model_name, z) in enumerate(latent_spaces.items()):
        z_2d = True if z.shape[1] == 2 else False

        if projection == 'pca':
            reducer = PCA(n_components=2)
        elif projection == 'umap':
            from umap import UMAP
            reducer = UMAP(n_components=2, random_state=SEED, n_jobs=1)
        else:
            raise ValueError("Projection must be either 'pca' or 'umap'")
        
        z_reduced = reducer.fit_transform(z) if z.shape[1] > 2 else z
        
        sns.scatterplot(x=z_reduced[:, 0] if not z_2d else z[:, 0], 
                        y=z_reduced[:, 1] if not z_2d else z[:, 1], 
                        hue=consensus_labels.flatten(), 
                        ax=axs[i], 
                        palette=colour_map,
                        s=40)
        
        axs[i].set_title(f"{model_name}", fontsize=14, fontweight='bold')

        if z_2d:
            axs[i].set_xlabel(f"Latent Dimension 1", fontsize=12)
            axs[i].set_ylabel(f"Latent Dimension 2", fontsize=12)
        else:
            if projection == 'pca':
                axs[i].set_xlabel(f"PC1 ({reducer.explained_variance_ratio_[0]:.2%})", fontsize=12)
                axs[i].set_ylabel(f"PC2 ({reducer.explained_variance_ratio_[1]:.2%})", fontsize=12)
            else:
                axs[i].set_xlabel(f"UMAP Component 1", fontsize=12)
                axs[i].set_ylabel(f"UMAP Component 2", fontsize=12)
            axs[i].tick_params(axis='both', labelsize=10)

        axs[i].legend(title="Cluster", 
                      loc='best',
                      fontsize=10,
                      title_fontsize=11)

    fig.suptitle(f"{projection.upper()} of Model Latent Representations Colored by Consensus Labels\n"
                 f"({dataset_map[dataset]} - {disease})", 
                 fontsize=14, fontweight='bold')
    
    if save_dir:
        pdfs_dir = os.path.join(save_dir, "pdfs")
        os.makedirs(pdfs_dir, exist_ok=True)
        plt.savefig(os.path.join(pdfs_dir, f"{dataset}_{disease}_{projection}_consensus_labels.pdf"), 
                    bbox_inches='tight', 
                    facecolor='white',
                    backend='pdf')
        
        pngs_dir = os.path.join(save_dir, "pngs")
        os.makedirs(pngs_dir, exist_ok=True)
        plt.savefig(os.path.join(pngs_dir, f"{dataset}_{disease}_{projection}_consensus_labels.png"), 
                    dpi=300)

# plot PCA and UMAP visualisations of clusters
def visualise_clusters(latent_space: np.array, labels: np.array, title: str = "Cluster Visualisation"):
    """
    Visualise clusters in 2D PCA and 2D UMAP spaces for a single latent space and its corresponding clustering labels.

    Latent space is reduced to 2D using PCA and UMAP respectively
    """
    fig, ax = plt.subplots(1,2,figsize=(12, 5))
    pca = PCA(n_components=2, random_state=SEED)
    z_pca = pca.fit_transform(latent_space)

    # pca
    sns.scatterplot(x=z_pca[:, 0], y=z_pca[:, 1], hue=labels, palette='Set2', s=50, ax=ax[0])
    ax[0].set_title(f'PCA\n{title}')
    ax[0].set_xlabel(f'PC 1 ({pca.explained_variance_ratio_[0]:.2%})')
    ax[0].set_ylabel(f'PC 2 ({pca.explained_variance_ratio_[1]:.2%})')
    ax[0].legend(title='Cluster')

    # umap
    umap = UMAP(n_components=2, random_state=SEED, n_jobs=1)
    z_umap = umap.fit_transform(latent_space)
    sns.scatterplot(x=z_umap[:, 0], y=z_umap[:, 1], hue=labels, palette='Set2', s=50, ax=ax[1])
    ax[1].set_title(f'UMAP\n{title}')
    ax[1].set_xlabel('UMAP 1')
    ax[1].set_ylabel('UMAP 2')
    ax[1].legend(title='Cluster')
    plt.tight_layout()
    plt.show()

def hdbscan_vis(plot_type: str, latent_space: np.array, labels: np.array, soft_labels: np.array):
    """
    Visualise HDBSCAN clusters in 2D using PCA or UMAP, with three subplots:
    1. All points including noise points
    2. Only non-noise points
    3. Soft labels (probabilistic cluster membership)
    """
    
    if plot_type == "pca":
        pca = PCA(n_components=2, random_state=SEED)
        z_transformed = pca.fit_transform(latent_space)
    elif plot_type == "umap":
        umap = UMAP(n_components=2, random_state=SEED, n_jobs=1)
        z_transformed = umap.fit_transform(latent_space)
    else:
        raise ValueError("plot_type must be either 'pca' or 'umap'")

    title = f"PCA of Latent Space Clusters" if plot_type == "pca" else "UMAP of Latent Space Clusters"
    x_label = f'PC 1 ({pca.explained_variance_ratio_[0]:.2%})' if plot_type == "pca" else 'UMAP Dimension 1'
    y_label = f'PC 2 ({pca.explained_variance_ratio_[1]:.2%})' if plot_type == "pca" else 'UMAP Dimension 2'

    # left: with noise, middle: only non-noise points, right: with soft labels
    nrows = 1
    ncols = 3
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5))
    sns.scatterplot(x=z_transformed[:, 0], y=z_transformed[:, 1], hue=labels, palette='Set2', s=50, ax=axes[0])
    axes[0].set_title(f'{title} (HDBSCAN with Noise)')
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(y_label)
    axes[0].legend(title='Cluster')

    mask = labels != -1
    sns.scatterplot(x=z_transformed[mask, 0], y=z_transformed[mask, 1], hue=labels[mask], palette='Set2', s=50, ax=axes[1])
    axes[1].set_title(f'{title} (HDBSCAN without Noise)')
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel(y_label)
    axes[1].legend(title='Cluster')

    # with soft labels
    sns.scatterplot(x=z_transformed[:, 0], y=z_transformed[:, 1], hue=soft_labels, palette='viridis', s=50, ax=axes[2])
    axes[2].set_title(f'{title} (HDBSCAN Soft Labels)')
    axes[2].set_xlabel(x_label)
    axes[2].set_ylabel(y_label)
    axes[2].legend(title='Cluster')
    plt.show()

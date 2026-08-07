# internal imports
from ibd.config import SEED, set_seed

# external
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

from sklearn.preprocessing import StandardScaler

set_seed()

def plot_correlation_matrix(data: pd.DataFrame, target: str = "samples", both: bool = False) -> None:
    """
    Plot the correlation matrix of the data
    Parameters:    
    data (pd.DataFrame): Input data: samples x features
    target (str): Whether to plot the correlation matrix of samples or features
    """
    corr_matrix = None
    if target == "samples":
        title = "Correlation Matrix of Samples"
        corr_matrix = data.T.corr() # compute correlation between samples (rows)
    elif target == "features":
        title = "Correlation Matrix of Features"
        corr_matrix = data.corr() # compute correlation between features (columns)
    else:
        raise ValueError("Invalid target. Choose 'samples' or 'features'.")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title(title)
    plt.show()



# Compute PCA and visualise clusters in score plot
def pca_visualisation(data: pd.DataFrame, cluster_labels: list, is_scaled: False) -> None:
    if not is_scaled:
        print(f"Scaling data before PCA visualisation...")
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
    
    pca = PCA(n_components=2, random_state=SEED)
    pca_result = pca.fit_transform(data)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=pca_result[:, 0], y=pca_result[:, 1], hue=cluster_labels, palette='Set2')
    plt.title("PCA Visualization of Clusters")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.legend(title='Cluster')
    plt.show()


# visualise clusters using pca, tsne and umap in a single plot assumes data is already scaled.
def visualize_clusters(data: pd.DataFrame, cluster_labels: list, is_scaled: bool = False) -> None:
    if not is_scaled:
        print(f"Scaling data before visualisation...")
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
        
    # using pca, tsne and umap to visualize clusters
    pca = PCA(n_components=2, random_state=SEED)
    tsne = TSNE(n_components=2, random_state=SEED) # using default perplexity of 30
    # n_jobs = 1 - to avoid warning 
    umap = UMAP(n_components=2, n_jobs= 1, random_state=SEED) # using default n_neighbors of 15

    pca_result = pca.fit_transform(data)
    tsne_result = tsne.fit_transform(data)
    umap_result = umap.fit_transform(data)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.scatterplot(x=pca_result[:, 0], y=pca_result[:, 1], hue=cluster_labels, palette='Set2', ax=axes[0])
    axes[0].set_title('PCA Visualization')
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    axes[0].legend(title='Cluster')

    sns.scatterplot(x=tsne_result[:, 0], y=tsne_result[:, 1], hue=cluster_labels, palette='Set2', ax=axes[1])
    axes[1].set_title('t-SNE Visualization')
    axes[1].set_xlabel(f"t-SNE 1")
    axes[1].set_ylabel(f"t-SNE 2")
    axes[1].legend(title='Cluster')

    sns.scatterplot(x=umap_result[:, 0], y=umap_result[:, 1], hue=cluster_labels, palette='Set2', ax=axes[2])
    axes[2].set_title('UMAP Visualization')
    axes[2].set_xlabel(f"UMAP 1")
    axes[2].set_ylabel(f"UMAP 2")
    axes[2].legend(title='Cluster')
    plt.show()  

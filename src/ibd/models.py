import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

# torch geometric imports
from torch_geometric.nn import VGAE, GAE, InnerProductDecoder
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data

# imports for computing M (2-hop adjacency matrix) for DAEGC
from torch_geometric.utils import to_scipy_sparse_matrix, to_undirected, negative_sampling

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score, average_precision_score

from typing import Optional

# internal imports
from ibd.config import set_seed, SEED

set_seed()

EPS = 1e-15 # small constant to prevent numerical instability in log and division operations
MAX_LOGSTD = 10.0 # maximum value for logstd to prevent numerical instability in exp(logstd)

def to_pyg_data(adj: np.ndarray, features: pd.DataFrame, compute_M: bool = False) -> Data:
    """
    Convert adjacency matrix and feature dataframe to PyTorch Geometric Data object.
    
    Parameters:
    adj (np.ndarray): Adjacency matrix of the graph.
    features (pd.DataFrame): Feature dataframe (samples x features).
    
    Returns:
    Data: PyTorch Geometric Data object containing edge_index and x.

    Edge weights are not used in this implementation, but can be added as needed.
    """
    # Convert adjacency matrix to edge_index format
    # shape of edge_index is [2, num_edges]
    edge_index = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.long)
    
    # Convert features to tensor
    x = torch.tensor(features, dtype=torch.float) 
    num_nodes = adj.shape[0]
    num_features = features.shape[1]
    if compute_M:
        # Compute 2-hop adjacency matrix M
        sparse_adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)

        sparse_adj2 = sparse_adj @ sparse_adj  # A^2
        coo_A2 = sparse_adj2.tocoo()  # Convert to COO 

        # Convert back to edge_index 
        edge_index_M = torch.tensor(np.vstack((coo_A2.row, coo_A2.col)), dtype=torch.long)
        edge_index_M = to_undirected(edge_index_M)  # Ensure undirected edges

        return Data(x=x, edge_index=edge_index, edge_index_M=edge_index_M, num_nodes = num_nodes, num_features = num_features)  # Return both edge_index and edge_index_M
    
    else:
        return Data(x=x, edge_index=edge_index, num_nodes = num_nodes, num_features = num_features)  # Return only edge_index

def get_model(vgae: bool, layer_type: str = 'GCN', in_dim: int = 100, hidden_dim: int = 32, latent_dim: int = 16, heads: int = 1):

    # encoder = Encoder(vgae=vgae, layer_type=layer_type, 
    #                   in_dim=in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, heads=heads)
    if layer_type == 'GCN':
        encoder = GCNEncoder(vgae=vgae, in_dim=in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
    elif layer_type == 'GAT':
        encoder = GATEncoder(vgae=vgae, in_dim=in_dim, hidden_dim=hidden_dim, latent_dim=latent_dim, heads=heads)
    else:
        raise ValueError("Invalid layer type. Choose 'GCN' or 'GAT'.")

    return VGAE(encoder) if vgae else GAE(encoder)


# VGAE using GCNConv layers like original VGAE paper
# https://github.com/tkipf/gae (TF implementation) 
# https://github.com/DaehanKim/vgae_pytorch/blob/master (Pytorch implementation)

# GCNEncoder for VGAE
class GCNEncoder(nn.Module):
    """
    Two-layer GCN encoder for GAE/VGAE

    Note: No need to normalize adjacency matrix as GCNConv in PyG does it internally
    """

    def __init__(self, vgae: bool, in_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.0):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)

        if vgae:
            self.conv_mu = GCNConv(hidden_dim, latent_dim)
            self.conv_logvar = GCNConv(hidden_dim, latent_dim)
        else:
            self.conv2 = GCNConv(hidden_dim, latent_dim)

        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None) -> torch.Tensor:
        x1 = F.relu(self.conv1(x, edge_index, edge_weight))
        x2 = F.dropout(x1, p=self.dropout, training=self.training)

        # for GAE, return z directly; for VGAE, return mu and logvar for reparameterization and sampling in VGAE
        if hasattr(self, 'conv2'):
            z = self.conv2(x2, edge_index, edge_weight)
            return z
        else:
            mu = self.conv_mu(x2, edge_index, edge_weight)
            logvar = self.conv_logvar(x2, edge_index, edge_weight)
            return mu, logvar # VGAE will handle reparameterization and sampling from the latent space

# GATEncoder for GAE
class GATEncoder(nn.Module):
    """
    Two-layer GAT encoder
    """

    def __init__(self, vgae: bool, in_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.0, heads: int = 1):
        super(GATEncoder, self).__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads)

        if vgae:
            self.conv_mu = GATConv(hidden_dim * heads, latent_dim, heads=1)  # output layer has 1 head
            self.conv_logvar = GATConv(hidden_dim * heads, latent_dim, heads=1)  # output layer has 1 head
        else:
            self.conv2 = GATConv(hidden_dim * heads, latent_dim, heads=1)  # output layer has 1 head
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor = None):
        x1 = self.conv1(x, edge_index, edge_weight)
        x1 = F.relu(x1) #

        x2 = F.dropout(x1, p=self.dropout, training=self.training)

        if hasattr(self, 'conv2'):
            z = self.conv2(x2, edge_index, edge_weight)
            return z 

        else:
            mu = self.conv_mu(x2, edge_index, edge_weight)
            logvar = self.conv_logvar(x2, edge_index, edge_weight)
            return mu, logvar # VGAE will handle reparameterization and sampling from the latent space

# Similar to CellVGAE implementation
# Implement VGAE version of using GAT encoder where attention weights are returned for interpretability 
# see cellVGAE - must define own function for VGAE since PyG's VGAE does not support returning attention weights from the encoder
class ProtVGAE(VGAE):
    """
    VGAE model with GAT encoder that returns attention weights for interpretability.
    """
    def __init__(self, encoder: nn.Module, decoder: nn.Module, variational: bool):
        super(ProtVGAE, self).__init__(encoder, decoder= None) # use default inner product decoder for now

        self.encoder = encoder
        self.decoder = decoder if decoder is not None else InnerProductDecoder() # use default inner product decoder for now, can be changed to MLP later
        self.variational = variational

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor):
        if self.variational:
            self.__mu__, self.__logstd__, attn_weights = self.encoder(x, edge_index)
            z = self.reparametrize(self.__mu__, self.__logstd__)
        else:
            z, attn_weights = self.encoder(x, edge_index)
        return z, attn_weights
    
    # def reparameterize(self, mu: torch.Tensor, logstd: torch.Tensor):
    #     if self.training:
    #         return mu + torch.randn_like(logstd) * torch.exp(logstd)
    #     else:
    #         return mu
    
    # def kl_loss(self, mu = None, logstd = None):
    #     mu = self.__mu__ if mu is None else mu
    #     logstd = self.__logstd__ if logstd is None else torch.clamp(logstd, max=MAX_LOGSTD) # clamp logstd to prevent numerical instability

    #     kl_loss = -0.5 * torch.mean(
    #         torch.sum(1 + 2*logstd - mu.pow(2) - logstd.exp()**2, dim=1))
    #     return kl_loss
    
    # def recon_loss(self, z: torch.Tensor, pos_edge_index: torch.Tensor, neg_edge_index: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
    #     pos_loss = -torch.log(
    #         self.decoder(z, pos_edge_index, sigmoid=True) + EPS).mean()

        
    #     if neg_edge_index is None:
    #         neg_edge_index = negative_sampling(pos_edge_index, z.size(0))


    #     neg_loss = -torch.log(
    #         1 - self.decoder(z, neg_edge_index, sigmoid=True) + EPS).mean()
        
    #     return pos_loss + neg_loss

# encoder returning attention weights for interpretability 
class AttEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dims, latent_dim, heads, dropout, concat, variational=True):
        super(AttEncoder, self).__init__()
        # current implementation in model.py only has 1 hidden layer, here we allow for 1 or 2 hidden layers
        if len(hidden_dims) not in [1, 2]:
            raise ValueError("hidden_dims must be a list of 1 or 2 integers.")

        self.in_dim = in_dim
        self.num_hidden_layers = len(hidden_dims)
        self.heads = heads
        self.dropout = dropout
        self.concat = concat
        self.variational = variational

        self.hidden_layer1 = GATConv(in_dim, hidden_dims[0], heads=heads, dropout=dropout, concat=concat)

        if self.num_hidden_layers == 2:
            self.hidden_layer2 = GATConv(hidden_dims[0] * heads if concat else hidden_dims[0], hidden_dims[1], heads=heads, dropout=dropout, concat=concat)
            if variational:
                self.mu_layer = GATConv(hidden_dims[1] * heads if concat else hidden_dims[1], latent_dim, heads=heads, dropout=dropout, concat=False)
                self.logstd_layer = GATConv(hidden_dims[1] * heads if concat else hidden_dims[1], latent_dim, heads=heads, dropout=dropout, concat=False)
            else:
                self.z_layer = GATConv(hidden_dims[1] * heads if concat else hidden_dims[1], latent_dim, heads=heads, dropout=dropout, concat=False)
        else:
            # input to latent layer is from hidden_layer1
            if variational:
                self.mu_layer = GATConv(hidden_dims[0] * heads if concat else hidden_dims[0], latent_dim, heads=heads, dropout=dropout, concat=False)
                self.logstd_layer = GATConv(hidden_dims[0] * heads if concat else hidden_dims[0], latent_dim, heads=heads, dropout=dropout, concat=False)
            else:
                self.z_layer = GATConv(hidden_dims[0] * heads if concat else hidden_dims[0], latent_dim, heads=heads, dropout=dropout, concat=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        x1, attn_weights1= self.hidden_layer1(x, edge_index, return_attention_weights=True)
        x1 = F.relu(x1)
        x1 = F.dropout(x1, p=self.dropout, training=self.training)

        if self.num_hidden_layers == 2:
            x2, attn_weights2 = self.hidden_layer2(x1, edge_index, return_attention_weights=True)
            x2 = F.relu(x2)
            x2 = F.dropout(x2, p=self.dropout, training=self.training)

            if self.variational:
                mu, att_mu = self.mu_layer(x2, edge_index, return_attention_weights=True)
                logstd, att_logstd= self.logstd_layer(x2, edge_index, return_attention_weights=True)
            else:
                z, att_z = self.z_layer(x2, edge_index, return_attention_weights=True)
        else:
            if self.variational:
                mu, att_mu = self.mu_layer(x1, edge_index, return_attention_weights=True)
                logstd, att_logstd = self.logstd_layer(x1, edge_index, return_attention_weights=True)
            else:
                z, att_z = self.z_layer(x1, edge_index, return_attention_weights=True)


        if self.num_hidden_layers == 2:
            if self.variational:
                return mu, logstd, (attn_weights1, attn_weights2, att_mu, att_logstd)
            else:
                return z, (attn_weights1, attn_weights2, att_z)
        else:
            if self.variational:
                return mu, logstd, (attn_weights1, att_mu, att_logstd)
            else:
                return z, (attn_weights1, att_z) 
    

###################################################################################################
# DAEGC model with GAT encoder and 2-hop adjacency matrix M for clustering
class GAT(nn.Module):
    """
    Two-layer GAT encoder 

    Layer 1: Uses M (2-hop adjacency) for attention 

    Layer 2: Uses A (original adjacency) for final embedding
    """

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, heads: int = 1, dropout: float = 0.0):
        super().__init__()
        
        # Layer 1
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)


        # Layer 2 - concat is True from the first layer, so input dimension is hidden_dim * heads
        self.gat2 = GATConv(hidden_dim * heads, latent_dim, heads=1, concat=False, dropout=dropout)

        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape (num_nodes, in_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        edge_index_M : torch.Tensor
            Edge indices of the 2-hop adjacency graph of shape (2, |E_M|).

        Returns
        -------
        z : torch.Tensor
            Output node embeddings of shape (num_nodes, latent_dim).
        """

        # Layer 1: attention over M
        x = self.gat1(x, edge_index_M)
        x = F.elu(x)

        # Layer 2
        z = self.gat2(x, edge_index)

        return z
    
class ClusterLayer(nn.Module):
    """
    Cluster layer for Deep Embedded Clustering (DEC).
    This layer computes soft assignments of the input features to cluster centers.

    Use the Student's t-distribution to compute the soft assignments.

    Centroids are initailised with Xavier uniform and then overwriten with Kmeans centres
    before fine-tuning.
    """

    def __init__(self, n_clusters: int, latent_dim: int, v: int = 1):
        super().__init__()
        self.v = v
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim\
        
        self.centroids = Parameter(torch.Tensor(n_clusters, latent_dim))
        nn.init.xavier_uniform_(self.centroids.data)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute soft cluster assignment Q via Student's t-distribution.

        q_ij = (1 + ||z_i - u_j||^2 / v)^(-(v+1)/2) / sum_j' (1 + ||z_i - u_j'||^2 / v)^(-(v+1)/2)

        where:
        - z_i is the embedding of node i
        - u_j is the cluster center of cluster j
        - v is the degrees of freedom parameter
        - sum_j' is the sum over all clusters

        Parameters
        ----------
        z : torch.Tensor
            Input node embeddings of shape (num_nodes, latent_dim).

        Returns
        -------
        q : torch.Tensor
            Soft assignments of shape (num_nodes, n_clusters).
        """
        # Compute the squared Euclidean distance between each embedding and each cluster center
        # z: (num_nodes, latent_dim)
        # centroids: (n_clusters, latent_dim)
        # We want to compute ||z_i - u_j||^2 for all i, j
        # which can be done efficiently using broadcasting.
        # Expand z to (num_nodes, 1, latent_dim)
        z_expanded = z.unsqueeze(1) # (num_nodes, 1, latent_dim)

        distances = torch.sum(
            (z_expanded - self.centroids) ** 2, dim=2) # (num_nodes, n_clusters)
        
        # Student -t kernel
        q = (1.0 + distances / self.v) ** (-(self.v + 1) / 2)

        # Normalise rows to sum to 1
        q = q / torch.sum(q, dim=1, keepdim=True)

        return q # (num_nodes, n_clusters)
    
    def initialise_from_kmeans(self, centroids: np.ndarray):
        """
        Set centroid parameters from Kmeans cluster centres.
        Called after pretraining before fine-tuning begins.
        """

        self.centroids.data = torch.tensor(centroids, dtype=torch.float)


class DAEGC(nn.Module):
    """
    Deep Attentional Embedded Graph Clustering (DAEGC) model.

    Encoder: GAT with two layers
    Decoder: Inner product decoder for link prediction (reconstruction)
    Cluster: Student's t-distribution based soft assignment layer

    v = degrees of freedom parameter for Student's t-distribution, default 1
    """
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, n_clusters: int, heads: int = 1, dropout: float = 0.0, v: int = 1):
        super().__init__()
        self.encoder = GAT(in_dim, 
                           hidden_dim, 
                           latent_dim, 
                           heads=heads, 
                           dropout=dropout)
        
        self.decoder = InnerProductDecoder()

        self.cluster_layer = ClusterLayer(n_clusters, latent_dim, v=v)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> torch.Tensor:
        """
        Encode the input features into latent embeddings.
        """
        z = self.encoder(x, edge_index, edge_index_M)
        return z

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode the latent embeddings to reconstruct the adjacency matrix.
        """
        return self.decoder(z, edge_index)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> tuple:
        """
        Full forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape (num_nodes, in_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        edge_index_M : torch.Tensor
            Edge indices of the 2-hop adjacency graph of shape (2, |E_M|).

        Returns
        -------
        z : torch.Tensor
            Latent embeddings of shape (num_nodes, latent_dim).
        q : torch.Tensor
            Soft cluster assignments of shape (num_nodes, n_clusters).
        adj_reconstructed : torch.Tensor
            Reconstructed adjacency matrix of shape (num_nodes, num_nodes).
        """
        z = self.encode(x, edge_index, edge_index_M)
        q = self.cluster_layer(z)
        adj_reconstructed = self.decoder(z, edge_index)

        return z, q, adj_reconstructed
    
    def recon_loss(self, z: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute the reconstruction loss using binary cross-entropy.


        Parameters
        ----------
        z : torch.Tensor
            Latent embeddings of shape (num_nodes, latent_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        num_nodes : int
            Number of nodes in the graph for negative sampling.
        """

        # Positive edge logits
        pos_logits = self.decode(z, edge_index)
        pos_labels = torch.ones(pos_logits.size(0), device=z.device)

        # Sample negative edges (non-existing edges)
        neg_edge_index = negative_sampling(edge_index, 
                                           num_nodes=num_nodes, 
                                           num_neg_samples=edge_index.size(1) # match the number of positive edges
                                           ) 

        neg_logits = self.decode(z, neg_edge_index)
        neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

        # BCE with logits over pos + neg edges
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([pos_labels, neg_labels], dim=0)

        return F.binary_cross_entropy_with_logits(logits, labels)
    
    def clustering_loss(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        Compute the clustering loss using KL divergence between soft assignments q and target distribution p.

        KL (P || Q) = sum_i sum_j p_ij * log(p_ij / q_ij)
        
        Parameters
        ----------
        q : torch.Tensor
            Soft cluster assignments of shape (num_nodes, n_clusters).
        p : torch.Tensor
            Target distribution of shape (num_nodes, n_clusters).
        """
        return F.kl_div(q.log(), p, reduction='batchmean')
    
    def initialise_centroids(self,
                             x: torch.Tensor,
                             edge_index: torch.Tensor,
                             edge_index_M: torch.Tensor,
                             n_clusters: int,
                             random_state: int = SEED) -> np.ndarray:
        """
        Kmeans on pretrained Z to initialise cluster centres for DEC.
        Called after pretraining before fine-tuning begins.
        """

        self.eval()
        with torch.no_grad():
            z_np = self.encode(x, edge_index, edge_index_M).cpu().numpy()

        kmeans = KMeans(n_clusters=n_clusters,
                        init='k-means++',
                        n_init=20, 
                        random_state=random_state)
        
        labels = kmeans.fit_predict(z_np)

        self.cluster_layer.initialise_from_kmeans(kmeans.cluster_centers_)

        sc = silhouette_score(z_np, labels)
        print(f"Centrooids initialised from Kmeans. Silhouette score: {sc:.4f}")

        return labels
    

"""
Adversarially Regularized Variational Graph Autoencoder (ARVGA) model 
with GAT encoder and discriminator for adversarial regularization.
"""


class Discriminator(nn.Module):
    """
    MLP discriminator distingshing real prior samples N(0, 1)
    from latent vector generated by the encoder.

    Standard architecture: fully connected layer with decreasing width, 
    ending in a single logit
    """

    def __init__(self, latent_dim: int, hidden_dim: int):
        super().__init__()
        # can modify architecture here since latent_dim is usually small (2, 4, 8, 16)

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # logit - real (prior) or fake (encoder)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(z)
    
class ARGA(nn.Module):
    """
    Adversarially Regularized (Variational) Graph Autoencoder 

    Set variational=False for ARGA, variational=True for ARVGA (probabilistic encoder)
    
    3 main components:
    1. Encoder: GCN encoder to learn latent representation of nodes
    2. Decoder: inner product decoder to reconstruct adjacency matrix from latent representation
    3. Discriminator: MLP discriminator to distinguish between latent representation and samples from prior distribution (N(0, 1))
 
    Training has 3 losses:
    1. Reconstruction loss -> updates encoder and decoder
    2. Discriminator loss -> updates discriminator only
    3. Adversarial loss -> updates encoder only (encoder tries to fool discriminator)
   """

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, 
                 variational: bool, 
                 heads: int,
                 discriminator_hidden_dim: int,
                 dropout: float = 0.0):
        super().__init__()

        self.variational = variational
        self.encoder = GATEncoder(in_dim=in_dim, 
                                  hidden_dim=hidden_dim,
                                  latent_dim=latent_dim,
                                  vgae=variational,
                                  heads=heads,
                                  dropout=dropout)
        
        self.decoder = InnerProductDecoder() # reconstruct features

        self.discriminator = Discriminator(latent_dim=latent_dim, 
                                           hidden_dim=discriminator_hidden_dim)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Encode input features into latent representation
        """
        # if variational, encoder returns mu, logvar; else returns z
        z = self.encoder(x, edge_index)

        return z
    
    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation into reconstructed adjacency matrix
        """

        return self.decoder(z, edge_index) # return reconstructed adjacency matrix
    
    def recon_loss(self, z: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute reconstruction loss between original adjacency matrix and reconstructed adjacency matrix
        """
       
       # postive edge logits
        pos_edge_logits = self.decoder(z, edge_index)
        pos_edge_labels = torch.ones(pos_edge_logits.size(0), device=z.device)

        # negative edge logits
        neg_edge_index = negative_sampling(edge_index=edge_index, 
                                           num_nodes=num_nodes, 
                                           num_neg_samples=edge_index.size(1))
        
        neg_logits = self.decoder(z, neg_edge_index)
        neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

        # bce
        logits = torch.cat([pos_edge_logits, neg_logits], dim=0)
        labels = torch.cat([pos_edge_labels, neg_labels], dim=0)

        return F.binary_cross_entropy_with_logits(logits, labels)

    def discriminator_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute discriminator loss between:
            - latent representation,
            - and samples from prior distribution

        Discriminator tries to distinguish between real samples from prior distribution and fake samples from encoder

        Discriminator should not backpropgate into encoder
        """
        real_z = torch.randn_like(z) # sample from prior distribution N(0, 1)

        real_logits = self.discriminator(real_z)
        fake_logits = self.discriminator(z.detach()) # detach so that gradients do not flow into encoder

        real_labels = torch.ones(real_logits.size(0), device=z.device)
        fake_labels = torch.zeros(fake_logits.size(0), device=z.device)

        real_loss = F.binary_cross_entropy_with_logits(real_logits.squeeze(), real_labels)
        fake_loss = F.binary_cross_entropy_with_logits(fake_logits.squeeze(), fake_labels)

        return real_loss + fake_loss

    def generator_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Encoder adversarial loss:
            encoder tries to fool discriminator into thinking that latent representation
            is from prior distribution
        
        Unlike in discriminator loss, do not detach z here, 
        so that gradients flow into encoder

        Discriminator weights are frozen:
            - handled in training loop by not calling optimizer.step() for discriminator when computing generator loss
        """

        fake_logits = self.discriminator(z)
        real_labels = torch.ones(fake_logits.size(0), device=z.device)

        return F.binary_cross_entropy_with_logits(fake_logits.squeeze(), real_labels)
    
    def test(self, z: torch.Tensor, pos_edge_index: torch.Tensor, neg_edge_index: Optional[torch.Tensor] = None) -> tuple:
        """
        Test model on test set
        """
        pos_logits = self.decoder(z, pos_edge_index)
        pos_labels = torch.ones(pos_logits.size(0), device=z.device)

        if neg_edge_index is not None:
            neg_logits = self.decoder(z, neg_edge_index)
            neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

            logits = torch.cat([pos_logits, neg_logits], dim=0).sigmoid().cpu().numpy()
            labels = torch.cat([pos_labels, neg_labels], dim=0).cpu().numpy()
        else:
            logits = pos_logits.sigmoid().cpu().numpy()
            labels = pos_labels.cpu().numpy()

        auc = roc_auc_score(labels, logits)
        ap = average_precision_score(labels, logits)

        return auc, ap
    
class ARVGA(ARGA):
    """
    Adversarially Regularized Variational Graph Autoencoder

    Inherits from ARGA, but overrides encode() to return mu, logvar instead of z
    """
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, sigma^2) from N(0, 1)
        """
        if self.training:
            return mu + torch.rand_like(logvar) * torch.exp(logvar)
        else:
            return mu

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        Encode input features into latent representation
        """
        mu, logvar = self.encoder(x, edge_index)
        z = self.reparameterize(mu, logvar)
        return z

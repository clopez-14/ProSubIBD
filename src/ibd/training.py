import torch
from torch_geometric.data import Data

from torch_geometric.nn import VGAE

from ibd.config import set_seed, DEVICE, SEED

from ibd.models import ProtVGAE

set_seed()

def train(model: torch.nn.Module,
          beta: float,
          optimizer: torch.optim.Optimizer,
          train_data: Data) -> tuple:
    """
    Single training step (epoch) for GAE/VGAE model.

    Parameters:
    model (torch.nn.Module): GAE or VGAE model to train.
    beta (float): Weight for KL divergence loss (0.0 for GAE).
    optimizer (torch.optim.Optimizer): Optimizer for updating model parameters.
    train_data (Data): PyTorch Geometric Data object containing training edges and node features.

    Returns:
    tuple: Tuple containing total training loss (recon + KL (0.0 for GAE)) and KL divergence loss (0.0 for GAE).
    """

    model = model.to(DEVICE)
    train_data = train_data.to(DEVICE)

    model.train()
    optimizer.zero_grad()

    if isinstance(model, ProtVGAE):
        z, attn_weights = model.encode(train_data.x, train_data.edge_index)
    else:
        z = model.encode(train_data.x, train_data.edge_index)

    # recon_loss = model.recon_loss(z, train_data.pos_edge_label_index)
    recon_loss = model.recon_loss(z, train_data.edge_index)
    if isinstance(model, ProtVGAE):
        # check variational attribute
        if model.variational:
            kl_loss = model.kl_loss()
        else:
            kl_loss = torch.tensor(0.0)
    else:
        kl_loss = model.kl_loss() if isinstance(model, VGAE) else torch.tensor(0.0)

    loss = recon_loss + beta * kl_loss

    loss.backward()
    optimizer.step()

    # returns total loss (recon + kl) and kl loss separately for tracking purposes
    if isinstance(model, ProtVGAE):
        return loss.item(), kl_loss.item(), attn_weights
    else:
        return loss.item(), kl_loss.item() 


def test(model: torch.nn.Module, test_data: Data) -> tuple:
    """
    Evaluate the model on the test set and compute AUC and AP.

    Parameters:
    model (torch.nn.Module): Trained GAE or VGAE model to evaluate.
    test_data (Data): PyTorch Geometric Data object containing test edges and node features.

    Returns:
    tuple: Tuple containing test AUC and test AP.
    """
    model.to(DEVICE)
    test_data = test_data.to(DEVICE)

    model.eval()
    
    with torch.no_grad():
        if isinstance(model, ProtVGAE):
            z, attn_weights = model.encode(test_data.x, test_data.edge_index)
        else:
            z = model.encode(test_data.x, test_data.edge_index)
        
        # had problems with z containing NaN values, so added check for that
        # if z contains NaN values, return 0.0 for both metrics and print warning
        if torch.isnan(z).any():
            # print("Warning: NaN values found in latent representations. Returning 0.0 for both AUC and AP.")
            test_auc, test_ap = 0.0, 0.0
        else:
            test_auc, test_ap = model.test(z, 
                                        test_data.pos_edge_label_index, 
                                        test_data.neg_edge_label_index
                                        )

    if isinstance(model, ProtVGAE):
        return test_auc, test_ap, z, attn_weights
    else: 
        return test_auc, test_ap, z
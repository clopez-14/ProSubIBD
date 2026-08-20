import torch
from torch_geometric.data import Data

from ibd.config import set_seed, DEVICE
from ibd.models import ProtVGAE

set_seed()

def train_vgae(model: torch.nn.Module,
          beta: float,
          optimizer: torch.optim.Optimizer,
          train_data: Data) -> tuple:
    """
    Single training step (epoch)

    Parameters:
    model (torch.nn.Module)
    beta (float): Weight for KL divergence loss (0.0 for GAE / models with no variational component).
    optimizer (torch.optim.Optimizer): Optimizer for updating model parameters.
    train_data (Data): PyTorch Geometric Data object containing training edges and node features.

    Returns:
    tuple: Tuple containing total training loss + loss components (reconstruction loss, KL divergence loss) and attention weights (if applicable).
    """

    model = model.to(DEVICE)
    train_data = train_data.to(DEVICE)

    model.train()
    optimizer.zero_grad()

    if isinstance(model, ProtVGAE):
        z, mu, logstd, attn_weights = model(train_data.x, train_data.edge_index)
    else:
        raise NotImplementedError("Only ProtVGAE is currently supported for training.")

    # below is currently only used for ProtVGAE
    recon_loss = model.recon_loss(z, train_data.edge_index)

    if model.variational:
        kl_loss = model.kl_loss()
    else:
        kl_loss = torch.tensor(0.0, device=DEVICE)

    loss = recon_loss + beta * kl_loss

    loss.backward()
    optimizer.step()

    return loss.item(), kl_loss.item(), attn_weights


def test_vgae(model: torch.nn.Module, test_data: Data) -> tuple:
    """
    Evaluate the model on the test set and compute AUC and AP.

    Parameters:
    model (torch.nn.Module
    test_data (Data): PyTorch Geometric Data object containing test edges and node features.

    Returns:
    tuple: Tuple containing test AUC and test AP.
    """
    model.to(DEVICE)
    test_data = test_data.to(DEVICE)

    model.eval()
    
    with torch.no_grad():
        if isinstance(model, ProtVGAE):
            if model.variational:
                mu, logstd, attn_weights = model.encode(test_data.x, test_data.edge_index)
                z = mu # use deterministic latent representation for evaluation
            else:
                z, attn_weights = model.encode(test_data.x, test_data.edge_index)
        else:
            raise NotImplementedError("Only ProtVGAE is currently supported for testing.")
        
        # had problems with z containing NaN values, so added check for that
        # if z contains NaN values, return 0.0 for both metrics and print warning
        if torch.isnan(z).any():
            # print("Warning: NaN values found in latent representations. Returning 0.0 for both AUC and AP.")
            test_auc, test_ap = 0.0, 0.0
        else:
            test_auc, test_ap = model.test(z, 
                                        test_data.pos_edge_label_index, 
                                        test_data.neg_edge_label_index)

    if isinstance(model, ProtVGAE):
        return test_auc, test_ap, z, attn_weights
    else: 
        return test_auc, test_ap, z
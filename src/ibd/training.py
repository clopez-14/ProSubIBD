import torch
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling

import numpy as np

from ibd.config import set_seed, DEVICE, SEED
from ibd.models import ProtVGAE, AttEncoder, ARVGA, ARGA

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

set_seed()

def get_gnn_model(model_type: str, in_dim: int, hidden_dims: list, latent_dim: int, 
                  heads: int, dropout: float, discriminator_hidden_dim: int) -> torch.nn.Module:

    if model_type == "ProtVGAE":
        encoder = AttEncoder(in_dim=in_dim, hidden_dims=hidden_dims, latent_dim=latent_dim,
                            heads=heads, dropout=dropout, variational=True)
        model = ProtVGAE(encoder=encoder, decoder=None, variational = True)

    elif model_type == "ARVGA":
        model = ARVGA(in_dim=in_dim, hidden_dims=hidden_dims, latent_dim=latent_dim, variational=True,
                      heads=heads, dropout=dropout, discriminator_hidden_dim=discriminator_hidden_dim)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return model


def run_epoch_gnn(model, x, message_edge_index, pos_edge_index, neg_edge_index, 
                  optimizer, disc_optimizer=None, is_training=True, beta=1.0, n_disc_steps=5):

    model.train() if is_training else model.eval()
    num_nodes = x.size(0)

    if isinstance(model, ARGA):
        if is_training:
            if hasattr(model, 'kl_loss'):
                z, mu, logstd = model(x, message_edge_index) 
            else:
                z = model(x, message_edge_index)

            for _ in range(n_disc_steps):
                disc_optimizer.zero_grad()
                model.discriminator_loss(z).backward(retain_graph=True)
                disc_optimizer.step()

            optimizer.zero_grad()
            recon_loss = model.recon_loss(z, pos_edge_index, num_nodes)
            kl_loss = model.kl_loss() if isinstance(model, ARVGA) else torch.tensor(0.0, device=DEVICE)
            loss = recon_loss + beta * kl_loss
            loss += model.generator_loss(z)  # Add generator loss for ARGA
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                z, mu, logstd = model(x, message_edge_index)
                recon_loss = model.recon_loss(z, pos_edge_index, num_nodes)
                kl_loss = model.kl_loss() if isinstance(model, ARVGA) else torch.tensor(0.0, device=DEVICE)
                loss = recon_loss + beta * kl_loss

    elif isinstance(model, ProtVGAE):
        context = torch.enable_grad() if is_training else torch.no_grad()
        with context:
            if is_training:
                optimizer.zero_grad()
            if model.variational:
                z, mu, logstd, attn_weights = model(x, message_edge_index)
            else:
                z, attn_weights = model(x, message_edge_index)
            recon_loss = model.recon_loss(z, pos_edge_index)
            kl_loss = model.kl_loss() if model.variational else torch.tensor(0.0, device=DEVICE)

            loss = recon_loss + beta * kl_loss

            if is_training:
                loss.backward()
                optimizer.step()

    with torch.no_grad():
        if neg_edge_index is None:
            neg_edge_index = negative_sampling(pos_edge_index, num_nodes, num_neg_samples=pos_edge_index.size(1))

    auc, ap = model.test(z.detach(), pos_edge_index, neg_edge_index)

    return loss.item(), recon_loss.item(), kl_loss.item(), auc, ap

def train_model_gnn(model_type, x, fold_splits, in_dim, hidden_dims, latent_dim, heads,
                    dropout, lr, beta, n_disc_steps, discriminator_hidden_dim, disc_lr, 
                    epochs, patience, show_info=False):
    """
    Train a GNN model (ProtVGAE or ARVGA) using the provided data and hyperparameters.

    Parameters
    ----------
        model_type: str, type of GNN model ('ProtVGAE' or 'ARVGA')
        x: torch.Tensor, input node features
        fold_splits: list of tuples, each containing (train_edge_index, val_edge_index, test_edge_index)
        in_dim: int, input feature dimension
        hidden_dims: list of int, hidden layer dimensions
        latent_dim: int, latent space dimension
        heads: int, number of attention heads (for ProtVGAE)
        dropout: float, dropout rate
        lr: float, learning rate
        beta: float, weight for KL divergence loss
        n_disc_steps: int, number of discriminator steps per epoch (for ARGA/ARVGA)
        discriminator_hidden_dim: int, hidden dimension for the discriminator (for ARGA/ARVGA)
        epochs: int, maximum number of training epochs
        patience: int, early stopping patience
        show_info: bool, whether to print training progress

    Returns
    -------
        best_model_params: dict containing the best hyperparameters and their corresponding metrics
    """

    fold_val_losses = []

    for fold_idx, fold in enumerate(fold_splits):
        torch.manual_seed(SEED + fold_idx)  # Ensure reproducibility for each fold
        model = get_gnn_model(model_type, in_dim, hidden_dims, latent_dim, heads, dropout, discriminator_hidden_dim).to(DEVICE)

        if model_type == "ARVGA" or model_type == "ARGA":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=disc_lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            disc_optimizer = None

        patience_counter = 0
        best_val_loss_fold = float('inf')

        for epoch in range(epochs):
            run_epoch_gnn(model, x, fold['train_edge_index'], fold['train_edge_index'], None, optimizer, disc_optimizer, is_training=True, beta=beta, n_disc_steps=n_disc_steps)

            val_loss, *_ = run_epoch_gnn(model, x, fold['train_edge_index'], fold['val_pos_edge_index'], fold['val_neg_edge_index'], optimizer, disc_optimizer, is_training=False, beta=beta, n_disc_steps=n_disc_steps)

            if val_loss < best_val_loss_fold:
                best_val_loss_fold = val_loss
                patience_counter = 0

            else:
                patience_counter += 1

            if patience_counter >= patience:
                if show_info:
                    print(f"Early stopping at epoch {epoch} for fold {fold_idx} with best val loss: {best_val_loss_fold:.4f}")
                break

        fold_val_losses.append(best_val_loss_fold)

    return np.mean(fold_val_losses), np.std(fold_val_losses)

HIDDEN_DIM_OPTIONS = {
    '32_16': [32, 16],
    '16_8': [16, 8],
    '32': [32],
    '16': [16],
    '8': [8]
}

def make_objective_gnn(model_type, data, fold_splits, in_dim, epochs=100, patience=10):
    def objective(trial):
        latent_dim = trial.suggest_categorical('latent_dim', [4, 8])
        hidden_dims_key = trial.suggest_categorical('hidden_dims', list(HIDDEN_DIM_OPTIONS.keys()))
        hidden_dims = HIDDEN_DIM_OPTIONS[hidden_dims_key]
        heads = trial.suggest_categorical('heads', [1, 2, 4])
        dropout = trial.suggest_float('dropout', 0.0, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)


        beta = trial.suggest_float('beta', 1e-3, 10.0, log=True) if model_type in ['ProtVGAE', 'ARVGA'] else -1
        discriminator_hidden_dim = trial.suggest_categorical('discriminator_hidden_dim', [16, 32, 64]) if model_type in ['ARVGA', 'ARGA'] else -1
        disc_lr = trial.suggest_float('disc_lr', 1e-4, 1e-2, log=True) if model_type in ['ARVGA', 'ARGA'] else -1
        n_disc_steps = trial.suggest_int('n_disc_steps', 1, 5) if model_type in ['ARVGA', 'ARGA'] else -1

        mean_val_loss, std_val_loss = train_model_gnn(
            model_type=model_type,
            x=data.x,
            fold_splits=fold_splits,
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            heads=heads,
            dropout=dropout,
            lr=lr,
            beta=beta,
            discriminator_hidden_dim=discriminator_hidden_dim,
            disc_lr=disc_lr,
            n_disc_steps=n_disc_steps,
            epochs=epochs,
            patience=patience,)

        trial.set_user_attr("mean_val_loss", mean_val_loss)
        trial.set_user_attr("std_val_loss", std_val_loss)

        return mean_val_loss

    return objective

def tune_hyperparameters_gnn(model_type, data, fold_splits, in_dim, n_trials=100, n_splits=5, epochs=100, patience=10, show_info=False):
    objective = make_objective_gnn(model_type, data, fold_splits, in_dim, epochs=epochs, patience=patience)
    study = optuna.create_study(study_name=f"{model_type}_hyperparameter_tuning",
                                direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, catch=(ValueError, RuntimeError))

    best_params = dict(study.best_trial.params)
    best_params['hidden_dims'] = HIDDEN_DIM_OPTIONS[best_params['hidden_dims']]

    for k, default in [('beta', -1), ('discriminator_hidden_dim', -1), ('disc_lr', -1), ('n_disc_steps', -1)]:
        best_params.setdefault(k, default)

    print(f"Best hyperparameters for {model_type}: {best_params}")
    print(f"Best mean validation loss: {study.best_trial.value:.4f} ± {study.best_trial.user_attrs['std_val_loss']:.4f}")

    return best_params, study.best_trial.value

def refit_final_gnn(model_type, train_data, in_dim, best_params, epochs=100, patience=10):
    torch.manual_seed(SEED)  # Ensure reproducibility for final training

    model = get_gnn_model(model_type, in_dim, best_params['hidden_dims'], best_params['latent_dim'],
                          best_params['heads'], best_params['dropout'], best_params.get('discriminator_hidden_dim')).to(DEVICE)

    if model_type in ['ARVGA', 'ARGA']:
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'])
        disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=best_params['disc_lr'])

    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'])
        disc_optimizer = None

    all_pos_edges = train_data.pos_edge_label_index

    model.train()

    for epoch in range(epochs):
        run_epoch_gnn(model, train_data.x, all_pos_edges, all_pos_edges, None, 
                      optimizer, disc_optimizer,
                      is_training=True, 
                      beta=best_params.get('beta', 1.0), 
                      n_disc_steps=best_params.get('n_disc_steps', 1))
    return model

def evaluate_test_gnn(model, test_data, beta=None):
    model.eval()
    with torch.no_grad():
        loss, recon_loss, kl_loss, test_auc, test_ap = run_epoch_gnn(model, test_data.x, 
                                                                     test_data.edge_index,
                                                                    test_data.pos_edge_label_index,
                                                                    test_data.neg_edge_label_index,
                                                                    beta = beta,
                                                                    optimizer=None, disc_optimizer=None,
                                                                    is_training=False)
    print(f"Test -- Loss: {loss:.4f} | Recon: {recon_loss:.4f} | KL: {kl_loss:.4f} | AUC: {test_auc:.4f} | AP: {test_ap:.4f}")
    return loss, recon_loss, kl_loss, test_auc, test_ap


def get_gnn_latent_space(model, x, edge_index):
    """
    Deterministic full-cohort embedding
    Use mu (not a stochastic z-sample)
    
    """
    model.eval()
    with torch.no_grad():
        if isinstance(model, ProtVGAE):
            mu, logstd, attn_weights = model.encode(x, edge_index)
            z = mu  # Use deterministic latent representation for evaluation
            return z.cpu().numpy(), attn_weights
        elif isinstance(model, ARVGA):
            mu, logstd = model.encode(x, edge_index)
            z = mu  # Use deterministic latent representation for evaluation
            return z.cpu().numpy(), None
        else:
            raise NotImplementedError(f"Latent space extraction not implemented for model type: {type(model)}")
        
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
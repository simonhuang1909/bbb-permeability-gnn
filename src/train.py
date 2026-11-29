import copy
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from dataset import build_graph_dataset, load_bbbp_splits, normalize_physchem
from model import MolecularGNN

def set_seed(seed: int=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.physchem)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_probs = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.physchem)
        probs = torch.sigmoid(logits)
        y_true.extend(batch.y.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())
    return roc_auc_score(y_true, y_probs)

def run_single_seed(seed, train_graphs, valid_graphs, test_graphs, device, epochs=60):

    set_seed(seed)
    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)

    model = MolecularGNN(node_dim=19, edge_dim=3, physchem_dim=8, hidden_dim=64, num_layers=3, dropout=0.2).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_valid_auc = 0.0
    best_state = None
    train_losses, valid_aucs = [], []

    for _ in range(epochs):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()
        valid_auc = evaluate(model, valid_loader, device)
        train_losses.append(loss)
        valid_aucs.append(valid_auc)
        if valid_auc > best_valid_auc:
            best_valid_auc = valid_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_auc = evaluate(model, test_loader, device)

    return best_valid_auc, test_auc, best_state, train_losses, valid_aucs

def plot_training_curves(all_losses, all_valid_aucs, save_path="assets/training_curves.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = np.arange(1, all_losses.shape[1] + 1)

    loss_mean, loss_std = all_losses.mean(axis=0), all_losses.std(axis=0)
    auc_mean, auc_std = all_valid_aucs.mean(axis=0), all_valid_aucs.std(axis=0)

    fig, axes = plt.subplots(1,2,figsize=(11,4))

    axes[0].plot(epochs, loss_mean, color="#1f77b4", label="Mean Train Loss")
    axes[0].fill_between(epochs, loss_mean - loss_std, loss_mean + loss_std, color="#1f77b4", alpha=0.2)
    axes[0].set_title("Training Loss (5 seeds)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, auc_mean, color="#2ca02c", label="Mean Valid ROC-AUC")
    axes[1].fill_between(epochs, auc_mean - auc_std, auc_mean + auc_std, color="#2ca02c", alpha=0.2)
    axes[1].set_title("Validation ROC-AUC (5 seeds)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to {save_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, valid_df, test_df = load_bbbp_splits()
    train_graphs = build_graph_dataset(train_df)
    valid_graphs = build_graph_dataset(valid_df)
    test_graphs = build_graph_dataset(test_df)
    normalize_physchem(train_graphs, valid_graphs, test_graphs)

    seeds = [42,43,44,45,46]
    valid_scores, test_scores = [], []
    all_losses, all_valid_aucs = [], []

    best_overall_valid = 0.0
    best_overall_state = None

    for seed in seeds:
        valid_auc, test_auc, state, losses, valid_aucs = run_single_seed(
            seed, train_graphs, valid_graphs, test_graphs, device, epochs=60
        )
        valid_scores.append(valid_auc)
        test_scores.append(test_auc)
        all_losses.append(losses)
        all_valid_aucs.append(valid_aucs)
        print(f"Seed {seed} | Best Valid ROC-AUC: {valid_auc:.4f} | Test ROC-AUC: {test_auc:.4f}")
        if valid_auc > best_overall_valid:
            best_overall_valid = valid_auc
            best_overall_state = state

    torch.save(best_overall_state, "best_model.pt")
    plot_training_curves(np.array(all_losses), np.array(all_valid_aucs))

    print(
        f"GNN (5 seeds) | Valid ROC-AUC: {np.mean(valid_scores):.4f} ± {np.std(valid_scores):.4f} | Test ROC-AUC: {np.mean(test_scores):.4f} ± {np.std(test_scores):.4f}"
    )

if __name__ == "__main__":
    main()
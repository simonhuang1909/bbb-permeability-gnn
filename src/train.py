import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from dataset import build_graph_dataset, load_bbbp_splits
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
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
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
        logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        probs = torch.sigmoid(logits)
        y_true.extend(batch.y.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())
    return roc_auc_score(y_true, y_probs)

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, valid_df, test_df = load_bbbp_splits()
    train_graphs = build_graph_dataset(train_df)
    valid_graphs = build_graph_dataset(valid_df)
    test_graphs = build_graph_dataset(test_df)

    train_loader = DataLoader(train_graphs, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_graphs, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=64, shuffle=False)

    model = MolecularGNN(node_dim=5, edge_dim=3, hidden_dim=64, num_layers=3, dropout=0.2).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_valid_auc = 0.0
    epochs = 60

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        valid_auc = evaluate(model, valid_loader, device)
        if valid_auc > best_valid_auc:
            best_valid_auc = valid_auc
            torch.save(model.state_dict(), "best_model.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {loss:.4f} | Valid ROC-AUC: {valid_auc:.4f}")

    model.load_state_dict(torch.load("best_model.pt", weights_only=True))
    test_auc = evaluate(model, test_loader, device)
    print(f"\nGNN | Best Valid ROC-AUC: {best_valid_auc:.4f} | Test ROC-AUC: {test_auc:.4f}")

if __name__ == "__main__":
    main()
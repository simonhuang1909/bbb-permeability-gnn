import io
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch

from dataset import build_graph_dataset, load_bbbp_splits, normalize_physchem
from model import MolecularGNN

@torch.no_grad()
def predict_single_graph(model, graph, device):
    x = graph.x.to(device)
    edge_index = graph.edge_index.to(device)
    edge_attr = graph.edge_attr.to(device)
    physchem = graph.physchem.to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

    logit = model(x, edge_index, edge_attr, batch, physchem)
    return torch.sigmoid(logit).item()

#Measures each atom contribution by masking features one by one
@torch.no_grad()
def compute_atom_occlusion(model, graph, device):
    num_atoms = graph.x.size(0)
    importances = []

    edge_index = graph.edge_index.to(device)
    edge_attr = graph.edge_attr.to(device)
    physchem = graph.physchem.to(device)
    batch = torch.zeros(num_atoms, dtype=torch.long, device=device)

    base_logit = model(graph.x.to(device), edge_index, edge_attr, batch, physchem).item()
    base_prob = torch.sigmoid(torch.tensor(base_logit)).item()

    for i in range(num_atoms):
        x_masked = graph.x.clone().to(device)
        x_masked[i] = 0.0
        masked_logit = model(x_masked, edge_index, edge_attr, batch, physchem).item()
        importances.append(base_logit - masked_logit)

    return base_prob, np.array(importances)

def draw_explained_molecules(smiles: str, importances: np.ndarray, size=(420,300)):
    mol = Chem.MolFromSmiles(smiles)
    max_abs = np.max(np.abs(importances)) + 1e-8
    norm_weights = importances / max_abs

    atom_colors = {}
    for idx, w in enumerate(norm_weights):
        alpha = min(abs(w), 1.0) * 0.8
        if w >= 0:
            #Green for positive contribution
            atom_colors[idx] = (1.0 - 0.85 * alpha, 1.0 - 0.25 * alpha, 1.0 - 0.65 * alpha)
        else:
            #Red for negative contribution
            atom_colors[idx] = (1.0 - 0.15 * alpha, 1.0 - 0.75 * alpha, 1.0 - 0.75 * alpha)

    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    drawer.drawOptions().useBWAtomPalette()
    drawer.DrawMolecule(
        mol,
        highlightAtoms = list(range(mol.GetNumAtoms())),
        highlightAtomColors = atom_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))

PHYSCHEM_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
]

@torch.no_grad()
def compute_physchem_importance(model, test_graphs, device, n_repeats=20, seed=42):
    rng = np.random.default_rng(seed)
    test_batch = Batch.from_data_list(test_graphs).to(device)
    y_true = test_batch.y.cpu().numpy()

    base_probs = torch.sigmoid(
        model(
            test_batch.x,
            test_batch.edge_index,
            test_batch.edge_attr,
            test_batch.batch,
            test_batch.physchem,
        )
    ).cpu().numpy()
    base_auc = roc_auc_score(y_true, base_probs)

    mean_drops, std_drops = [], []
    n_mols = test_batch.physchem.size(0)

    for col_idx in range(len(PHYSCHEM_NAMES)):
        drops = []
        for _ in range(n_repeats):
            physchem_perm = test_batch.physchem.clone()
            perm_idx = torch.tensor(rng.permutation(n_mols), dtype=torch.long, device=device)
            physchem_perm[:, col_idx] = physchem_perm[perm_idx, col_idx]

            perm_probs = torch.sigmoid(
                model(
                    test_batch.x,
                    test_batch.edge_index,
                    test_batch.edge_attr,
                    test_batch.batch,
                    physchem_perm,
                )
            ).cpu().numpy()
            drops.append(base_auc - roc_auc_score(y_true, perm_probs))

        mean_drops.append(np.mean(drops))
        std_drops.append(np.std(drops))

    return base_auc, np.array(mean_drops), np.array(std_drops)

def plot_physchem_importance(mean_drops, std_drops, save_path="assets/physchem_importance.png"):
    order = np.argsort(mean_drops)
    names_sorted = [PHYSCHEM_NAMES[i] for i in order]
    means_sorted = mean_drops[order]
    stds_sorted = std_drops[order]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#2ca02c" if m > 0 else "#d62728" for m in means_sorted]
    ax.barh(names_sorted, means_sorted, xerr=stds_sorted, color=colors, alpha=0.8, capsize=3)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Drop in Test ROC-AUC (20 permutations)")
    ax.set_title("Physicochemical Branch - Permutation Feature Importance")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved physicochemical importance figure to {save_path}")

@torch.no_grad()
def plot_partial_dependence(
    model,
    test_graphs,
    scaler,
    device,
    features_to_plot=("NumHDonors", "MolWt", "MolLogP", "TPSA"),
    save_path="assets/partial_dependence.png"
):
    test_batch = Batch.from_data_list(test_graphs).to(device)
    y_true = test_batch.y.cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    print("\nUnivariate predictive power on Test set (direction & ROC-AUC):")
    for ax, name in zip(axes.flat, features_to_plot):
        col_idx = PHYSCHEM_NAMES.index(name)
        mean_val = scaler.mean_[col_idx]
        std_val = scaler.scale_[col_idx]

        raw_vals = test_batch.physchem[:, col_idx].cpu().numpy() * std_val + mean_val
        raw_auc = roc_auc_score(y_true, raw_vals)
        direction = "+" if raw_auc >= 0.5 else "-"
        uni_auc = max(raw_auc, 1.0 - raw_auc)
        print(f"  {name:12s}: {uni_auc:.4f} (direction: {direction})")

        if name == "NumHDonors":
            max_h = max(6, int(np.percentile(raw_vals, 98)))
            grid_raw = np.arange(0, max_h + 1, dtype=float)
        else:
            low, high = np.percentile(raw_vals, [2,98])
            grid_raw = np.linspace(low, high, 25)

        mean_probs, se_probs = [], []
        for val_raw in grid_raw:
            val_scaled = (val_raw - mean_val) / std_val
            physchem_mod = test_batch.physchem.clone()
            physchem_mod[:, col_idx] = val_scaled

            probs = torch.sigmoid(
                model(
                    test_batch.x,
                    test_batch.edge_index,
                    test_batch.edge_attr,
                    test_batch.batch,
                    physchem_mod,
                )
            ).cpu().numpy()
            mean_probs.append(probs.mean())
            se_probs.append(probs.std() / np.sqrt(len(probs)))

        mean_probs = np.array(mean_probs)
        se_probs = np.array(se_probs)

        ax.plot(grid_raw, mean_probs, color="#1f77b4", linewidth=2, marker="o", markersize=4)
        ax.fill_between(
            grid_raw,
            mean_probs - 1.96 * se_probs,
            mean_probs + 1.96 * se_probs,
            color="#1f77b4",
            alpha=0.2,
            label="95% CI of mean",
        )

        ax.plot(
            raw_vals,
            np.full_like(raw_vals, ax.get_ylim()[0]),
            "|",
            color="black",
            alpha=0.15,
            markersize=8,
        )
        ax.set_title(f"{name} (Univariate AUC: {uni_auc:.2f}, {direction})", fontweight="bold")
        ax.set_xlabel(name)
        ax.set_xlim(grid_raw[0], grid_raw[-1])
        ax.set_ylabel("Mean predicted P(BBB+)")
        ax.grid(alpha=0.3)

    fig.suptitle("Partial Dependence Plots — Physicochemical Branch", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved partial dependence plots to {save_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, valid_df, test_df = load_bbbp_splits()
    train_graphs = build_graph_dataset(train_df)
    valid_graphs = build_graph_dataset(valid_df)
    test_graphs = build_graph_dataset(test_df)
    scaler = normalize_physchem(train_graphs, valid_graphs, test_graphs)

    model = MolecularGNN(
        node_dim=19, edge_dim=3, physchem_dim=8, hidden_dim=64, num_layers=3, dropout=0.2
    ).to(device)
    model.load_state_dict(torch.load("best_model.pt", map_location=device, weights_only=True))
    model.eval()

    records = []
    for g in test_graphs:
        if 10 <= g.x.size(0) <= 35:
            prob = predict_single_graph(model, g, device)
            records.append((g, int(g.y.item()), prob))

    tp = max([r for r in records if r[1] == 1 and r[2] >= 0.5], key=lambda r: r[2])
    tn = min([r for r in records if r[1] == 0 and r[2] < 0.5], key=lambda r: r[2])
    fp = max([r for r in records if r[1] == 0 and r[2] >= 0.5], key=lambda r: r[2])
    fn = min([r for r in records if r[1] == 1 and r[2] < 0.5], key=lambda r: r[2])

    selected = [
        ("True Positive (BBB+)", tp),
        ("True Negative (BBB-)", tn),
        ("False Positive (Error)", fp),
        ("False Negative (Error)", fn),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11,8))
    for ax, (title, (g, true_y, _)) in zip(axes.flat, selected):
        prob, importances = compute_atom_occlusion(model, g, device)
        img = draw_explained_molecules(g.smiles, importances)

        mol = Chem.MolFromSmiles(g.smiles)
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol)
        logp = Descriptors.MolLogP(mol)

        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"{title}\nPred: {prob:.3f} | True: {true_y} - MW: {mw:.0f}, TPSA: {tpsa:.0f}, LogP: {logp:.2f}",
            fontsize=10,
            fontweight="bold",
        )
        print(f"{title:24s} | Pred: {prob:.3f} | True: {true_y} | SMILES: {g.smiles}")

    fig.suptitle(
        "Atom-Level Occlusion Interpretability (Green: pushes towards BBB+ | Red: pushes towards BBB-)",
        fontsize=12,
        y=0.98,
    )

    plt.tight_layout(rect=[0,0,1,0.95])
    os.makedirs("assets", exist_ok=True)
    save_path = "assets/molecule_explanations.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved interpretability figure to {save_path}")

    base_auc, mean_drops, std_drops = compute_physchem_importance(model, test_graphs, device)
    plot_physchem_importance(mean_drops, std_drops)
    print(f"\nPhysicochemical Permutation Importance (Base Test ROC-AUC: {base_auc:.4f}):")
    for name, m, s in sorted(zip(PHYSCHEM_NAMES, mean_drops, std_drops), key=lambda x: -x[1]):
        print(f"  {name:18s}: {m:+.4f} ± {s:.4f}")

    plot_partial_dependence(model, test_graphs, scaler, device)

if __name__ == "__main__":
    main()
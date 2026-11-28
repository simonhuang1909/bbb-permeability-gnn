import torch
from rdkit import Chem
from tdc.single_pred import ADME
from torch_geometric.data import Data

#Téléchargement des données et application d'un Scaffold Split train/valid/test
def load_bbbp_splits():
    data = ADME(name="BBB_Martins")
    splits = data.get_split(method="scaffold")
    return splits["train"], splits["valid"], splits["test"]

#Convertit une molécule SMILES en graphe Pytorch Geometric
def smiles_to_graph(smiles: str, label: float) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    node_features = []
    for atom in mol.GetAtoms():
        node_features.append([
            atom.GetAtomicNum(),
            atom.GetTotalDegree(),
            atom.GetFormalCharge(),
            atom.GetTotalNumHs(),
            int(atom.GetIsAromatic()),
        ])
    x = torch.tensor(node_features, dtype=torch.float)
    edges = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = [
            bond.GetBondTypeAsDouble(),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
        ]
        edges.append([i,j])
        edges.append([j,i])
        edge_features.append(bond_type)
        edge_features.append(bond_type)
    if len(edges) == 0:
        edge_index = torch.empty((2,0), dtype=torch.long)
        edge_attr = torch.empty((0,3), dtype=torch.float)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    y = torch.tensor([float(label)], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, smiles=smiles)

#Transforme un DataFrame TDC (colonnes 'Drug' et 'Y') en liste de graphes
def build_graph_dataset(df):
    graphs = []
    for smiles, label in zip(df["Drug"], df["Y"]):
        g = smiles_to_graph(smiles, label)
        if g is not None:
            graphs.append(g)
    return graphs

if __name__ == "__main__":
    train_df, valid_df, test_df = load_bbbp_splits()
    print(f"Tailles -> Train: {len(train_df)}, Valid : {len(valid_df)}, Test: {len(test_df)}")
    sample = smiles_to_graph(train_df["Drug"].iloc[0], train_df["Y"].iloc[0])
    print("Graph example: ", sample)
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from tdc.single_pred import ADME
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
import numpy as np

ATOM_LIST = [6,7,8,9,15,16,17,35,53] #C,N,O,F,P,S,Cl,Br,I
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]

def one_hot_with_unknown(value, allowed_values):
    encoding = [int(value == v) for v in allowed_values]
    encoding.append(int(value not in allowed_values))
    return encoding

#Downloading data and Scaffold Split
def load_bbbp_splits():
    data = ADME(name="BBB_Martins")
    splits = data.get_split(method="scaffold")
    return splits["train"], splits["valid"], splits["test"]

#SMILES molecule to Torch Geometric Data graph conversion
def smiles_to_graph(smiles: str, label: float) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    node_features = []
    for atom in mol.GetAtoms():
        atom_one_hot = one_hot_with_unknown(atom.GetAtomicNum(), ATOM_LIST)
        hyb_one_hot = one_hot_with_unknown(atom.GetHybridization(), HYBRIDIZATION_LIST)
        node_features.append(
            atom_one_hot
            + hyb_one_hot
            + [
                atom.GetTotalDegree(),
                atom.GetFormalCharge(),
                atom.GetTotalNumHs(),
                int(atom.GetIsAromatic()),
                int(atom.IsInRing()),
            ]
        )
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

    physchem = torch.tensor(
        [[
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.FractionCSP3(mol),
        ]],
        dtype = torch.float,
    )
    
    y = torch.tensor([float(label)], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, physchem=physchem, y=y, smiles=smiles)

#Transform a TDC DataFrame ('Drug' and 'Y' columns) into a graph list
def build_graph_dataset(df):
    graphs = []
    for smiles, label in zip(df["Drug"], df["Y"]):
        g = smiles_to_graph(smiles, label)
        if g is not None:
            graphs.append(g)
    return graphs

def normalize_physchem(train_graphs, valid_graphs, test_graphs):
    scaler = StandardScaler()
    X_train = np.vstack([g.physchem.numpy() for g in train_graphs])
    scaler.fit(X_train)

    for split in (train_graphs, valid_graphs, test_graphs):
        for g in split:
            scaled = scaler.transform(g.physchem.numpy())
            g.physchem = torch.tensor(scaled, dtype=torch.float)
    return scaler

if __name__ == "__main__":
    train_df, valid_df, test_df = load_bbbp_splits()
    print(f"Sizes -> Train: {len(train_df)}, Valid : {len(valid_df)}, Test: {len(test_df)}")
    sample = smiles_to_graph(train_df["Drug"].iloc[0], train_df["Y"].iloc[0])
    print("Graph example: ", sample)
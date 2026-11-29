import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_mean_pool, global_add_pool

class MolecularGNN(nn.Module):
    def __init__(
        self,
        node_dim: int = 19,
        edge_dim: int = 3,
        physchem_dim: int = 8,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim = hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        physchem_hidden = 32
        self.physchem_encoder = nn.Sequential(
            nn.Linear(physchem_dim, physchem_hidden),
            nn.LayerNorm(physchem_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        head_in_dim = 2 * hidden_dim + physchem_hidden
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, physchem):
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = torch.relu(x)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        mean_emb = global_mean_pool(x, batch)
        add_emb = global_add_pool(x, batch)
        phys_emb = self.physchem_encoder(physchem)
        combined = torch.cat([mean_emb, add_emb, phys_emb], dim=1)
        return self.head(combined).view(-1)
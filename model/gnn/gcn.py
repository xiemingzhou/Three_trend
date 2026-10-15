import argparse
import os.path as osp
import time

import torch
import torch.nn.functional as F

import torch_geometric
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.logging import init_wandb, log
from torch_geometric.nn import GCNConv
from torch_geometric.nn import DeepGraphInfomax, GCNConv, SAGEConv, SuperGATConv, GATConv
from torch.nn import Linear
from torch_geometric.nn import GraphMultisetTransformer

class SuperGAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, head):
        super().__init__()

        self.conv1 = SuperGATConv(in_channels, 8, heads=head,
                                  dropout=0.1, attention_type='MX',
                                  edge_sample_ratio=0.8, is_undirected=True)
        self.conv2 = SuperGATConv(8 * head, hidden_channels, heads=head,
                                  concat=False, dropout=0.1,
                                  attention_type='MX', edge_sample_ratio=0.8,
                                  is_undirected=True)

    def forward(self, x, edge_index, batch_size):
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        att_loss = self.conv1.get_attention_loss()
        x = F.dropout(x, p=0.6, training=self.training)
        x = self.conv2(x, edge_index)
        att_loss += self.conv2.get_attention_loss()
        return F.log_softmax(x, dim=-1), att_loss

# Copyright (c) Facebook, Inc. and its affiliates.

from abc import ABCMeta, abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import numpy as np


class UserAttributesModel_final(nn.Module):
    def __init__(self, embedding_dim=10):
        super().__init__()
        self.user_type_emb = nn.Embedding(3, embedding_dim // 2, padding_idx=0)

        self.num_emb = nn.Sequential(
            nn.Linear(2, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, embedding_dim // 2),
            nn.ReLU(),
        )

    def forward(self, user_id, follow_num, user_type):
        follow_num = torch.log10(follow_num + 1)
        follow_emb = self.num_emb(follow_num)

        user_verified = torch.ones_like(user_type).to(user_type) + 1
        user_type2 = torch.where(user_type <= 1, user_type, user_verified)
        user_type2 = user_type2.long()
        user_type_emb = self.user_type_emb(user_type2)
        #
        embed = torch.cat([follow_emb, user_type_emb], dim=-1)

        return embed


class Predictor(nn.Module):
    """ Prediction of next event type. """

    def __init__(self, dim):
        super().__init__()

        self.linear1 = nn.Linear(dim, 2 * dim)
        self.linear2 = nn.Linear(dim * 2, dim)
        self.linear3 = nn.Linear(dim, 1)

    def forward(self, data):
        out1 = F.relu(self.linear1(data))
        out2 = self.linear2(out1)
        out3 = self.linear3(out2)
        out = F.softplus(out3)

        return out


class MLP(nn.Module):

    def __init__(self, dim_in, dim_hidden, dim_out):
        super().__init__()
        self.dim_hidden = dim_hidden
        self.linear1 = nn.Linear(dim_in, dim_hidden)
        self.linear2 = nn.Linear(dim_hidden, dim_out)

    def forward(self, data):
        out1 = self.linear1(data)
        nn.BatchNorm1d(self.dim_hidden),
        nn.PReLU(),
        nn.Dropout(0.2)
        out2 = self.linear2(out1)
        return out2


class MLP2(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)

    def forward(self, data):
        out = F.relu(self.linear1(data))
        return out


class MLP3(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(in_features=in_dim, out_features=hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(hidden_dim, out_dim),
            torch.nn.ReLU(),

        )

    def forward(self, data):
        out = self.layers(data)
        return out


class CrossModalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=2, batch_first=True, dropout=0.8)

    def forward(self, mm_feature, mm_mask):
        attn_output, _ = self.attention(mm_feature, mm_feature, mm_feature, key_padding_mask=mm_mask)

        return attn_output


class SpatiotemporalModel(nn.Module, metaclass=ABCMeta):

    @abstractmethod
    def forward(self, cascade_local_data, cascade_global_data, mask, cascade_time_data, cascade_user_data,
                cascade_text_data, \
                cascade_image_data, mask_image_data, \
                cascade_label_data, cascade_id_data, cascade_pyG_data, t0, t1):
        """
        Args:
            event_times: (N, T)
            spatial_events: (N, T, D)
            input_mask: (N, T)
            t0: () or (N,)
            t1: () or (N,)
        """
        pass


def zero_diffeq(t, h):
    return torch.zeros_like(h)


def get_non_pad_mask(seq):
    """ Get the non-padding positions. """
    assert seq.dim() == 2
    return seq.ne(0).type(torch.float).unsqueeze(-1)


class MMCas(SpatiotemporalModel):
    def __init__(self, temporal_model, tweet_gnn, cascade_gnn, x_dim, y_dim,
                 attribute_graph_direction='bidirectional', *, tabpfn_dim=None):
        super().__init__()
        if attribute_graph_direction not in ('outward', 'bidirectional'):
            raise ValueError('Unknown attribute graph direction')
        self.attribute_graph_direction = attribute_graph_direction
        self.temporal_model = temporal_model
        self.tweet_gnn = tweet_gnn
        self.cascade_gnn = cascade_gnn
        self.tabpfn_dim = tabpfn_dim
        if tabpfn_dim is None:
            self.image_mlp1 = MLP2(512, x_dim)
            self.text_mlp1 = MLP2(768, x_dim)
            self.user_extract1 = UserAttributesModel_final(x_dim)
        else:
            self.event_projection = nn.Linear(tabpfn_dim, x_dim)

        self.image_mlp2 = MLP2(512, y_dim)

        self.text_mlp2 = MLP2(768, y_dim)
        self.user_extract2 = UserAttributesModel_final(y_dim)

        if tabpfn_dim is None:
            self.cg = MLP2(40, x_dim)
        self.gg = MLP2(40, x_dim)
        self.cg_back = MLP2(x_dim, x_dim)
        self.gg_back = MLP2(x_dim, x_dim)

        self.x_dim = x_dim
        self.y_dim = y_dim
        self.cross_model = CrossModalAttention(y_dim)
        self.pred = Predictor(dim=self.temporal_model.hdim)

    def _supergat_features(self, cascade_local_data, cascade_global_data, mask, cascade_user_data,
                           cascade_text_data, cascade_image_data, mask_image_data, cascade_pyG_data):
        from torch_geometric.data import Data, Batch
        B, N, L_i = mask_image_data.shape

        mask_tweet = torch.cat([mask_image_data], dim=-1).reshape(B * N, -1).sum(-1)

        cascade_local_feature = self.cg(cascade_local_data.reshape(B * N, -1))
        cascade_global_feature = self.gg(cascade_global_data.reshape(B * N, -1))
        cascade_user_feature = cascade_user_data.reshape(B * N, -1)
        cascade_user_feature_extact = self.user_extract1(cascade_user_feature[:, 0], cascade_user_feature[:, 1:-1],
                                                         cascade_user_feature[:, -1])
        cascade_text_feature = self.text_mlp1(cascade_text_data.reshape(B * N, -1))
        cascade_image_feature = self.image_mlp1(cascade_image_data.reshape(B * N, -1, 512))

        mask_image_data_f = mask_image_data.reshape(B * N, -1)

        mask_f = mask.reshape(B * N)

        all_tweet_graph = []
        for i in range(B * N):
            node_num = int(mask_tweet[i].item() + 4)  #

            if mask_f[i]:
                edge1 = torch.zeros(1, node_num - 1)
                edge2 = torch.arange(1, node_num, 1).unsqueeze(0)
                edge_index_s = torch.cat([edge1, edge2], dim=0).long()
                if self.attribute_graph_direction == 'bidirectional':
                    edge_index_s = torch.cat((edge_index_s, edge_index_s.flip(0)), dim=1)
                x_s = torch.cat([cascade_local_feature[i].unsqueeze(0), cascade_global_feature[i].unsqueeze(0),
                                 cascade_user_feature_extact[i].unsqueeze(0), cascade_text_feature[i].unsqueeze(0)],
                                dim=0)
                for j in range(L_i):
                    if mask_image_data_f[i][j]:
                        x_s = torch.cat([x_s, cascade_image_feature[i][j].unsqueeze(0)], dim=0)

                tweet_graph = Data(x=x_s, edge_index=edge_index_s)
                tweet_graph.validate(raise_on_error=True)
                all_tweet_graph.append(tweet_graph)

        batch_tweet_graph = Batch.from_data_list(all_tweet_graph).to(cascade_local_data.device)
        batch_out, loss_tweet_gnn = self.tweet_gnn(batch_tweet_graph.x, batch_tweet_graph.edge_index,
                                                   batch_tweet_graph.batch)
        new_tweet_feature = torch.zeros((B, N, self.x_dim)).to(cascade_local_feature)
        node_num = 0
        for i in range(B):
            for j in range(N):
                if mask[i][j]:
                    tweet_graph_id = batch_tweet_graph.ptr[node_num]
                    new_tweet_feature[i][j] = batch_out[tweet_graph_id, :]
                    node_num += 1

        all_cascade_graph = []
        for i in range(B):
            py_cascade_graph = cascade_pyG_data[i]
            graph_length = int(mask[i].sum().item())
            py_cascade_graph.x = new_tweet_feature[i, :graph_length, :]
            py_cascade_graph.validate(raise_on_error=True)
            all_cascade_graph.append(py_cascade_graph)
        batch_cascade_graph = Batch.from_data_list(all_cascade_graph).to(cascade_local_data.device)
        batch_out2, loss_cascade_gnn = self.cascade_gnn(batch_cascade_graph.x, batch_cascade_graph.edge_index,
                                                        batch_cascade_graph.batch)

        new_cascade_local_feature = torch.zeros_like(new_tweet_feature).to(cascade_local_data)
        batch_length = batch_cascade_graph.ptr
        for i in range(B):
            start = int(batch_length[i].item())
            graph_length = int(mask[i].sum().item())
            graph_length2 = int((batch_length[i + 1] - batch_length[i]).item())
            if graph_length != graph_length2:
                raise ValueError(graph_length)
            c_l_f = batch_out2[start: start + graph_length]
            new_cascade_local_feature[i, :graph_length, :] = c_l_f
        return new_cascade_local_feature, cascade_global_feature

    def encode_graph(self, cascade_local_data, cascade_global_data, mask, cascade_time_data,
                     cascade_user_data, cascade_text_data, cascade_image_data, mask_image_data,
                     cascade_label_data, cascade_id_data, cascade_pyG_data, t0, t1, *,
                     event_embeddings=None):
        B, N = mask.shape
        if self.tabpfn_dim is None:
            if event_embeddings is not None:
                raise ValueError('SuperGAT does not accept cached event embeddings')
            new_cascade_local_feature, cascade_global_feature = self._supergat_features(
                cascade_local_data, cascade_global_data, mask, cascade_user_data,
                cascade_text_data, cascade_image_data, mask_image_data, cascade_pyG_data)
        else:
            cascade_global_feature = self.gg(cascade_global_data.reshape(B * N, -1))
            if event_embeddings is None or event_embeddings.shape != (B, N, self.tabpfn_dim):
                raise ValueError('Expected TabPFN event embeddings [B,N,D]')
            valid_events = event_embeddings.masked_fill(~mask.bool().unsqueeze(-1), 0)
            new_cascade_local_feature = self.event_projection(valid_events)
        new_cascade_local_feature = self.cg_back(new_cascade_local_feature)
        new_cascade_global_feature = self.gg_back(cascade_global_feature).reshape(B, N, -1)

        mask_text = torch.ones((B, N, 1)).to(mask_image_data)
        mask_atten = torch.cat([mask_text, mask_image_data], dim=-1).reshape(B * N,
                                                                             -1).logical_not()
        cascade_text_feature2 = self.text_mlp2(cascade_text_data.reshape(B * N, -1))
        cascade_image_feature2 = self.image_mlp2(cascade_image_data.reshape(B * N, -1, 512))

        mm_features = torch.cat([cascade_text_feature2.unsqueeze(1), cascade_image_feature2], dim=1)
        mm_atten_features = self.cross_model(mm_features, mask_atten)
        mm_atten_features = mm_atten_features[:, 0, :]
        mm_atten_features = mm_atten_features.reshape(B, N, -1)
        cascade_user_feature = cascade_user_data.reshape(B * N, -1)
        cascade_user_feature_extact2 = self.user_extract2(cascade_user_feature[:, 0], cascade_user_feature[:, 1:-1],
                                                          cascade_user_feature[:, -1])

        spatial_events = torch.cat(
            [new_cascade_local_feature, new_cascade_global_feature, mm_atten_features,
             cascade_user_feature_extact2.reshape(B, N, -1)], dim=-1)

        # Mask again after biased projections; padding is not a graph node.
        valid = mask.bool()
        counts = valid.sum(dim=1, keepdim=True)
        if (counts == 0).any():
            raise ValueError('Each cascade must contain at least the root node')
        graph_z = (new_cascade_local_feature * valid[..., None]).sum(1) / counts.to(new_cascade_local_feature)
        return {'graph_z': graph_z, 'spatial_events': spatial_events,
                'node_mask': valid}

    def encode_observed(self, cascade_local_data, cascade_global_data, mask, cascade_time_data,
                        cascade_user_data, cascade_text_data, cascade_image_data,
                        mask_image_data, cascade_label_data, cascade_id_data,
                        cascade_pyG_data, t0, t1, *, event_embeddings=None):
        encoded = self.encode_graph(
            cascade_local_data, cascade_global_data, mask, cascade_time_data,
            cascade_user_data, cascade_text_data, cascade_image_data, mask_image_data,
            cascade_label_data, cascade_id_data, cascade_pyG_data, t0, t1,
            event_embeddings=event_embeddings)
        temporal_result = self._temporal_logprob(
            cascade_time_data, encoded['spatial_events'], encoded['node_mask'], t0, t1)
        h_obs, integral = temporal_result[:2]
        result = {**encoded, 'h_obs': h_obs, 'interval_integrals': integral[:, None]}
        if len(temporal_result) == 4:
            # Source likelihood includes root and whole-observation graph context.
            # Diagnostic only: not authorized as a causal TPP training objective.
            result['unvalidated_loglik'] = temporal_result[2]
            result['pre_hiddens'] = temporal_result[3]
        elif len(temporal_result) != 3:
            raise ValueError('Expected MMCas three or ConCat four temporal outputs')
        return result

    def forward(self, cascade_local_data, cascade_global_data, mask, cascade_time_data,
                cascade_user_data, cascade_text_data, cascade_image_data,
                mask_image_data, cascade_label_data, cascade_id_data,
                cascade_pyG_data, t0, t1):
        encoded = self.encode_observed(
            cascade_local_data, cascade_global_data, mask, cascade_time_data,
            cascade_user_data, cascade_text_data, cascade_image_data, mask_image_data,
            cascade_label_data, cascade_id_data, cascade_pyG_data, t0, t1)
        time_emb = encoded['h_obs']
        pre_label = self.pred(time_emb)

        return pre_label, torch.zeros(pre_label.shape).to(pre_label)

    def _temporal_logprob(self, event_times, spatial_events, input_mask, t0, t1):
        return self.temporal_model.logprob(event_times, spatial_events, input_mask, t0, t1)

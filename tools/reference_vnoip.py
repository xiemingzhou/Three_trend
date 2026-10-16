import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torchdiffeq import odeint_adjoint
from model.TransformerBlock import TransformerBlock
from model.mlp import MLP
from model.neural import NeuralPointProcess
from model.transformer.Models import Encoder


class Predictor(nn.Module):
    """ Prediction of next event type. """

    def __init__(self, dim, dim_out=1):
        super().__init__()

        self.linear1 = nn.Linear(dim, 2*dim)
        self.linear2 = nn.Linear(dim*2, dim)
        self.linear3 = nn.Linear(dim, dim_out)

    def forward(self, data):
        out1 = F.relu(self.linear1(data))
        out2 = self.linear2(out1)
        out3 = self.linear3(out2)
        out = F.softplus(out3)
        return out


class Classifier(nn.Module):
    """ Prediction of next event type. """

    def __init__(self, dim, num_types):
        super().__init__()

        self.linear = nn.Linear(dim, num_types)
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, data):
        out = self.linear(data)
        return out


def trunc_normal_mean(mu, sigma, lower=0):
    alpha = (lower - mu) / sigma
    # ϕ(alpha): 标准正态密度
    phi = torch.exp(-0.5 * alpha**2) / torch.sqrt(torch.tensor(2 * torch.pi))
    # Φ(alpha): 标准正态分布函数
    Phi = 0.5 * (1 + torch.erf(alpha / torch.sqrt(torch.tensor(2.))))
    mean = mu + sigma * phi / (1 - Phi + 1e-6)
    return mean

class ODEFunc(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.dec_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, 2)  # 输出mu和log_sigma
        )

        self.hidden_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, t, states):

        (x, y) = states
        dx = self.hidden_net(x)
        dy = self.dec_net(x)
        mu = dy[..., 0]
        sigma = 0.1 + 0.9 * torch.sigmoid(dy[..., 1])
        dydt = trunc_normal_mean(mu, sigma, lower=0)

        return (dx, dydt)


class VNOIP(nn.Module):
#   ode_trans_mlp
    def __init__(self, args):
        super().__init__()
        self.args = args

        #self.encoder = encoder_model
        self.temporal_model = NeuralPointProcess(
            cond_dim=args.cg_emb_dim, hidden_dims=args.tpp_hidden_dims, cond=args.tpp_cond, style=args.tpp_style,
            actfn=args.tpp_actfn,
            otreg_strength=args.tpp_otreg_strength, tol=args.tol)

        self.forward_attention = Encoder(d_model=args.cg_emb_dim, d_inner=args.d_inner_hid, n_layers=1,
                                n_head=args.n_head, d_k=args.d_k, d_v=args.d_v, dropout=args.dropout, device=args.device,
                                t_scale=args.t_scale, global_attention=args.global_attention)

        self.backward_attention = Encoder(d_model=args.cg_emb_dim, d_inner=args.d_inner_hid, n_layers=1,
                                         n_head=args.n_head, d_k=args.d_k, d_v=args.d_v, dropout=args.dropout,
                                         device=args.device,
                                         t_scale=args.t_scale, global_attention=args.global_attention)


        num_units = self.args.interval_num + 1
        self.pred = Predictor(dim=self.temporal_model.hdim * 2 + num_units)
        self.seq_feature = nn.Sequential(
                nn.Linear(num_units, num_units*2),
                nn.ReLU(),
                nn.Linear(num_units*2, num_units*2),
                nn.ReLU(),
                nn.Linear(num_units*2, num_units)
        )

        self.layer_norm = nn.LayerNorm(self.temporal_model.hdim)

        self.pop_encoder = MLP(dim_in=2, dim_hidden=self.temporal_model.hdim, dim_out=self.temporal_model.hdim,
                               num_hidden=2, activation=nn.ReLU())

        self.pop_transformer = TransformerBlock(d_q = self.temporal_model.hdim, d_k=self.temporal_model.hdim,
                                                d_v=self.temporal_model.hdim,
                                                n_heads=args.n_head, is_layer_norm=True, attn_dropout=0.1)

        self.tmp_agg_token = nn.Parameter(torch.randn((1, 1, self.temporal_model.hdim)))
        self.spa_agg_token = nn.Parameter(torch.randn((1, 1, self.temporal_model.hdim)))

        self.str_transformer = TransformerBlock(d_q = self.temporal_model.hdim, d_k=self.temporal_model.hdim, d_v=self.temporal_model.hdim,
                                                n_heads=args.n_head, is_layer_norm=True, attn_dropout=0.1)

        self.prior_distribution = MLP(dim_in=self.temporal_model.hdim * 2, dim_hidden=self.temporal_model.hdim * 2, dim_out=self.temporal_model.hdim * 2, num_hidden=2, activation=nn.ReLU())
        self.post_distribution = MLP(dim_in=self.temporal_model.hdim * 2, dim_hidden=self.temporal_model.hdim * 2, dim_out=self.temporal_model.hdim * 2, num_hidden=2, activation=nn.ReLU())

        self.intensity_ode_func = ODEFunc(hidden_dim=self.temporal_model.hdim)

    def prepare_point_data(self, event_times, input_mask, seq, t1):


        if (event_times > t1[0]).any():
            print(event_times, t1[0])
            raise Exception("time error")

        ctx_seq = torch.cumsum(input_mask, dim=1)  # [batch, len]

        ft_seq = torch.cat((ctx_seq[:,[-1]], seq), dim=1)
        ctx_times = event_times.clone()
        ctx_times[~(input_mask.bool())] = t1[0]
        tgt_seq = torch.cumsum(ft_seq, dim=1)
        tgt_seq = torch.cat([ctx_seq, tgt_seq], dim=1)
        tgt_times = torch.cat([ctx_times, t1.repeat(event_times.shape[0],1)], dim=1)

        ctx_seq = torch.log2( ctx_seq.clamp(min=1e-6) + 1.)
        tgt_seq = torch.log2( tgt_seq.clamp(min=1e-6) + 1.)

        return ctx_seq, tgt_seq, ctx_times, tgt_times


    def get_normal_distribution(self, mu, sigma):
        z_sigma = 0.1 + 0.9 * torch.sigmoid(sigma)
        z_normal = Normal(mu, z_sigma)

        return z_normal

    def forward(self, event_times, spatial_events, input_mask, t0, t1, label, seq, cum_seq, is_train = True):

        event_times = event_times * float(self.args.observation_time) / float(self.args.prediction_time)

        forward_spatial_events = self.forward_attention(spatial_events, event_times, input_mask, is_forward=True)
        backward_spatial_events = self.backward_attention(spatial_events, event_times, input_mask, is_forward=False)

        hidden_states = self.temporal_model(event_times, forward_spatial_events, backward_spatial_events, input_mask, t0, t1)

        hidden_states = self.layer_norm(hidden_states)

        ctx_seq, tgt_seq, ctx_times, tgt_times = self.prepare_point_data(event_times, input_mask,
                                                                         torch.pow(2, cum_seq) - 1, t1)

        if is_train:

            ctx_seq_time = torch.cat((ctx_seq.unsqueeze(-1), ctx_times.unsqueeze(-1)), dim=-1)
            ctx_seq_emb = self.pop_encoder(ctx_seq_time)

            tgt_seq_time = torch.cat((tgt_seq.unsqueeze(-1), tgt_times.unsqueeze(-1)), dim=-1)
            tgt_seq_emb = self.pop_encoder(tgt_seq_time)

            tmp_agg_emb =  self.tmp_agg_token.repeat(ctx_seq_emb.shape[0], 1, 1)
            spa_agg_emb = self.spa_agg_token.repeat(ctx_seq_emb.shape[0], 1, 1)

            ctx_z1 = self.pop_transformer(tmp_agg_emb, ctx_seq_emb, ctx_seq_emb)[:, -1]
            ctx_z2 = self.str_transformer(spa_agg_emb, hidden_states, hidden_states)[:, -1]

            tgt_z1 = self.pop_transformer(tmp_agg_emb, tgt_seq_emb, tgt_seq_emb)[:, -1]
            tgt_z2 = self.str_transformer(spa_agg_emb, hidden_states, hidden_states)[:, -1]

            ctx_z = self.prior_distribution(torch.cat((ctx_z1, ctx_z2), dim=-1))
            tgt_z = self.post_distribution(torch.cat((tgt_z1, tgt_z2), dim=-1))

            ctx_z_normal = self.get_normal_distribution(ctx_z[:, :self.temporal_model.hdim], ctx_z[:, self.temporal_model.hdim:])
            tgt_z_normal = self.get_normal_distribution(tgt_z[:, :self.temporal_model.hdim], tgt_z[:, self.temporal_model.hdim:])

            kl_loss = torch.distributions.kl_divergence(tgt_z_normal, ctx_z_normal).sum() / ctx_z.shape[0]

            z = tgt_z_normal.rsample()
            z_ = ctx_z_normal.rsample()

            y0 = torch.zeros([ctx_z.shape[0], 1]).to(spatial_events.device)
            states = (z, y0)
            prior_states = (z_, y0.clone())
            (next_z, next_y) = odeint_adjoint(self.intensity_ode_func, states,
                                              t=torch.cat((t0, t1)).to(spatial_events.device), method='dopri5',
                                              atol=1e-4, rtol=1e-3)

            (prior_next_z, prior_next_y) = odeint_adjoint(self.intensity_ode_func, prior_states,
                                              t=torch.cat((t0, t1)).to(spatial_events.device), method='dopri5',
                                              atol=1e-4, rtol=1e-3)

            def compute_kl(p, q):

                p_loss = F.kl_div(
                    F.log_softmax(p + 1e-8, dim=-1), F.softmax(q + 1e-8, dim=-1), reduction="sum"
                )
                q_loss = F.kl_div(
                    F.log_softmax(q + 1e-8, dim=-1), F.softmax(p + 1e-8, dim=-1), reduction="sum"
                )

                loss = (p_loss + q_loss) / 2
                return loss

            kl_loss_2 = compute_kl(next_z[-1], prior_next_z[-1]) / ctx_z.shape[0]

            prior_next_y = prior_next_y.squeeze(dim=-1).permute(1, 0)
            prior_pred_future = prior_next_y[:, - (self.args.interval_num + 1):]

            next_y = next_y.squeeze(dim=-1).permute(1, 0)
            pred_future = next_y[:, - (self.args.interval_num + 1):]

            pred_label = self.pred(torch.cat((hidden_states[:, -1], hidden_states[:, 0], self.seq_feature(pred_future)), dim=-1))

            process_loss = torch.mean((pred_future - tgt_seq[:, - (self.args.interval_num + 1):]) ** 2)
            prior_process_loss = torch.mean(( prior_pred_future - tgt_seq[:, - (self.args.interval_num + 1):]) ** 2)
            return pred_label, (self.args.kl_beta * (kl_loss + kl_loss_2) + self.args.mse_beta * (process_loss+prior_process_loss)) # loss * self.args.loss_scale #+ 0.1 * prior_process_loss

        else:

            ctx_seq_time = torch.cat((ctx_seq.unsqueeze(-1), ctx_times.unsqueeze(-1)), dim=-1)
            ctx_seq_emb = self.pop_encoder(ctx_seq_time)

            tmp_agg_emb = self.tmp_agg_token.repeat(ctx_seq_emb.shape[0], 1, 1)
            spa_agg_emb = self.spa_agg_token.repeat(ctx_seq_emb.shape[0], 1, 1)

            ctx_z1 = self.pop_transformer(tmp_agg_emb, ctx_seq_emb, ctx_seq_emb)[:, -1]
            ctx_z2 = self.str_transformer(spa_agg_emb, hidden_states, hidden_states)[:, -1]

            ctx_z = self.prior_distribution(torch.cat((ctx_z1, ctx_z2), dim=-1))

            ctx_z_normal = self.get_normal_distribution(ctx_z[:, :self.temporal_model.hdim],
                                                        ctx_z[:, self.temporal_model.hdim:])

            z = ctx_z_normal.rsample()
            y0 = torch.zeros([ctx_z.shape[0], 1]).to(spatial_events.device)
            states = (z, y0)

            (next_z, next_y) = odeint_adjoint(self.intensity_ode_func, states,
                                              t=torch.cat((t0, t1)).to(spatial_events.device), method='dopri5',
                                              atol=1e-4, rtol=1e-3)
            next_y = next_y.squeeze(dim=-1).permute(1, 0)
            pred_future = next_y[:, - (self.args.interval_num + 1):]

            pred_label = self.pred(torch.cat((hidden_states[:, -1], hidden_states[:, 0], self.seq_feature(pred_future)), dim=-1))

            return pred_label, torch.tensor(0.)



def zero_diffeq(t, h):
    return torch.zeros_like(h)


def get_non_pad_mask(seq):
    assert seq.dim() == 2
    return seq.ne(0).type(torch.float).unsqueeze(-1)


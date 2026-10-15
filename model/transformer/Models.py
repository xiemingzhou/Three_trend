import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import model.transformer.Constants as Constants
from model.transformer.Layers import EncoderLayer



def get_non_pad_mask(seq):
    """ Get the non-padding positions. """

    assert seq.dim() == 2
    return seq.ne(Constants.PAD).type(torch.float).unsqueeze(-1)


def get_attn_key_pad_mask(seq_k, seq_q):
    """ For masking out the padding part of key sequence. """
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(Constants.PAD)
    padding_mask = padding_mask.unsqueeze(1).expand(-1, len_q, -1)  # b x lq x lk
    return padding_mask


def get_subsequent_mask(seq):
    """ For masking out the subsequent info, i.e., masked self-attention. """
    sz_b, len_s = seq.size()
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls
    return subsequent_mask


class Encoder(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout, device, t_scale, global_attention):
        super().__init__()

        self.d_model = d_model
        self.t_scale = t_scale
        self.global_attention = global_attention

        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)],
            device=device)

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec * self.t_scale
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, enc_output, event_time, non_pad_mask):
        """ Encode event sequences via masked self-attention. """


        if self.global_attention:
            slf_attn_mask = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
        else:
            slf_attn_mask_subseq = get_subsequent_mask(non_pad_mask)
            slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
            slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)
            slf_attn_mask = (slf_attn_mask_keypad + slf_attn_mask_subseq).gt(0)

        non_pad_mask = torch.unsqueeze(non_pad_mask, dim=-1)
        tem_enc = self.temporal_enc(event_time, non_pad_mask)
        enc_output = enc_output + tem_enc

        for enc_layer in self.layer_stack:
            enc_output, _ = enc_layer(
                enc_output,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        return enc_output


class Encoder2(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout, device, t_scale, global_attention):
        super().__init__()

        self.d_model = d_model
        self.t_scale = t_scale
        self.global_attention = global_attention

        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / (d_model//2)) for i in range(d_model//2)],
            device=device)

        self.layer_stack1 = nn.ModuleList([
            EncoderLayer(d_model//2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

        self.layer_stack2 = nn.ModuleList([
            EncoderLayer(d_model//2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec * self.t_scale
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, enc_output, event_time, non_pad_mask):
        """ Encode event sequences via masked self-attention. """


        if self.global_attention:
            slf_attn_mask = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
        else:
            slf_attn_mask_subseq = get_subsequent_mask(non_pad_mask)
            slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
            slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)
            slf_attn_mask = (slf_attn_mask_keypad + slf_attn_mask_subseq).gt(0)

        non_pad_mask = torch.unsqueeze(non_pad_mask, dim=-1)
        tem_enc = self.temporal_enc(event_time, non_pad_mask)

        enc_output1 = enc_output[:, :, :self.d_model//2] + tem_enc
        enc_output2 = enc_output[:, :, self.d_model//2:]

        for enc_layer in self.layer_stack1:
            enc_output1, _ = enc_layer(
                enc_output1,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        for enc_layer in self.layer_stack2:
            enc_output2, _ = enc_layer(
                enc_output2,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        enc_output = torch.cat([enc_output1, enc_output2], dim=-1)

        return enc_output


class Encoder3(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout, device, t_scale, global_attention):
        super().__init__()

        self.d_model = d_model
        self.t_scale = t_scale
        self.global_attention = global_attention

        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / (d_model//2)) for i in range(d_model//2)],
            device=device)

        self.layer_stack1 = nn.ModuleList([
            EncoderLayer(d_model//2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

        self.layer_stack2 = nn.ModuleList([
            EncoderLayer(d_model//2, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec * self.t_scale
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, enc_output, event_time, non_pad_mask):
        """ Encode event sequences via masked self-attention. """
        if self.global_attention:
            slf_attn_mask = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
        else:
            slf_attn_mask_subseq = get_subsequent_mask(non_pad_mask)
            slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
            slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)
            slf_attn_mask = (slf_attn_mask_keypad + slf_attn_mask_subseq).gt(0)

        non_pad_mask = torch.unsqueeze(non_pad_mask, dim=-1)

        enc_output1 = enc_output[:, :, :self.d_model//2]
        enc_output2 = enc_output[:, :, self.d_model//2:]

        for enc_layer in self.layer_stack1:
            enc_output1, _ = enc_layer(
                enc_output1,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        for enc_layer in self.layer_stack2:
            enc_output2, _ = enc_layer(
                enc_output2,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        enc_output = torch.cat([enc_output1, enc_output2], dim=-1)

        return enc_output


class Encoder4(nn.Module):
    """ A encoder model with self attention mechanism. """

    def __init__(
            self,
            d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout, device, t_scale, global_attention):
        super().__init__()

        self.d_model = d_model
        self.t_scale = t_scale
        self.global_attention = global_attention

        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)],
            device=device)

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])

    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """

        result = time.unsqueeze(-1) / self.position_vec * self.t_scale
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask

    def forward(self, enc_output, event_time, non_pad_mask):
        """ Encode event sequences via masked self-attention. """

        if self.global_attention:
            slf_attn_mask = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
        else:
            slf_attn_mask_subseq = get_subsequent_mask(non_pad_mask)
            slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=non_pad_mask, seq_q=non_pad_mask)
            slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)
            slf_attn_mask = (slf_attn_mask_keypad + slf_attn_mask_subseq).gt(0)

        non_pad_mask = torch.unsqueeze(non_pad_mask, dim=-1)

        for enc_layer in self.layer_stack:
            enc_output, _ = enc_layer(
                enc_output,
                non_pad_mask=non_pad_mask,
                slf_attn_mask=slf_attn_mask)

        return enc_output


class RNN_layers(nn.Module):
    """
    Optional recurrent layers. This is inspired by the fact that adding
    recurrent layers on top of the Transformer helps language modeling.
    """

    def __init__(self, d_model, d_rnn):
        super().__init__()

        self.rnn = nn.LSTM(d_model, d_rnn, num_layers=1, batch_first=True)
        self.projection = nn.Linear(d_rnn, d_model)

    def forward(self, data, non_pad_mask):
        lengths = non_pad_mask.squeeze(2).long().sum(1).cpu()
        pack_enc_output = nn.utils.rnn.pack_padded_sequence(
            data, lengths, batch_first=True, enforce_sorted=False)
        temp = self.rnn(pack_enc_output)[0]
        out = nn.utils.rnn.pad_packed_sequence(temp, batch_first=True)[0]

        out = self.projection(out)
        return out


class Transformer(nn.Module):
    """ A sequence to sequence model with attention mechanism. """

    def __init__(
            self, opt, d_model=256, d_inner=1024,
            n_layers=4, n_head=4, d_k=64, d_v=64, dropout=0.1):
        super().__init__()

        self.encoder = Encoder(
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            device=opt.device,
            opt=opt
        )


    def forward(self, event_type, event_time):
        """
        Return the hidden representations and predictions.
        For a sequence (l_1, l_2, ..., l_N), we predict (l_2, ..., l_N, l_{N+1}).
        Input: event_type: batch*seq_len;
               event_time: batch*seq_len.
        Output: enc_output: batch*seq_len*model_dim;
                type_prediction: batch*seq_len*num_classes (not normalized);
                time_prediction: batch*seq_len.
        """

        non_pad_mask = get_non_pad_mask(event_type)
        # print(non_pad_mask)
        enc_output = self.encoder(event_type, event_time, non_pad_mask)

        return enc_output



if __name__ == "__main__" :
    parser = argparse.ArgumentParser()

    parser.add_argument('-data', type=str, default='data/tpp_data_popularity/')
    parser.add_argument("--experiment_dir", type=str, default="experiments")

    parser.add_argument('-epoch', type=int, default=30)
    parser.add_argument('-batch_size', type=int, default=4)

    parser.add_argument('-d_model', type=int, default=2)
    parser.add_argument('-d_rnn', type=int, default=256)
    parser.add_argument('-d_inner_hid', type=int, default=128)
    parser.add_argument('-d_k', type=int, default=16)
    parser.add_argument('-d_v', type=int, default=16)

    parser.add_argument('-n_head', type=int, default=4)
    parser.add_argument('-n_layers', type=int, default=4)

    parser.add_argument('-dropout', type=float, default=0.1)
    parser.add_argument('-lr', type=float, default=1e-3)
    parser.add_argument('-smooth', type=float, default=0.1)

    parser.add_argument('-cuda', type=str, default='cuda:1')

    parser.add_argument('-pre_time', type=bool, default=False)
    parser.add_argument('-pre_type', type=bool, default=False)
    parser.add_argument('-pre_log', type=bool, default=True)
    parser.add_argument('-type_embed', type=bool, default=True)
    parser.add_argument('-add_lam', type=bool, default=True)
    opt = parser.parse_args()

    # default device is CUDA
    opt.device = torch.device('cpu')

    model = Transformer(
        d_model=opt.d_model,
        d_inner=opt.d_inner_hid,
        n_layers=opt.n_layers,
        n_head=opt.n_head,
        d_k=opt.d_k,
        d_v=opt.d_v,
        dropout=opt.dropout,
        opt=opt
    )

    type = torch.tensor([[[1,2],[1,3]],
                         [[1,4]]])
    time = torch.tensor([[0, 2],[1, -1]])
    enc_out = model.forward(type, time)

    a = 1

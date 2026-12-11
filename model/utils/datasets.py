# Copyright (c) Facebook, Inc. and its affiliates.
from pathlib import Path
import pickle
import re
import numpy as np
import torch
import random



class CascadeData(torch.utils.data.Dataset):

    def __init__(self, args, split="train", observation_time="1800", seq_len=100, x_dim=40, *,
                 joint_content_enabled=False):
        assert split in ["train", "valid", "test"]
        self.split = split
        data = Path('data') / args.data
        with (data / f'{split}_t{observation_time}_s{seq_len}.pkl').open('rb') as ftrain:
            cascade_global_data, cascade_local_data, cascade_pyG_data, cascade_time_data, cascade_user_data, \
            cascade_text_data, cascade_image_data, cascade_id_data, cascade_label_data, \
            max_photos, user_num, mask_image_data = pickle.load(ftrain)

        s_offset = torch.ones(1, x_dim)
        self.cascade_global_data = [torch.tensor(seq) + s_offset for seq in cascade_global_data]
        self.cascade_local_data = [torch.tensor(seq) for seq in cascade_local_data]
        self.cascade_pyG_data = cascade_pyG_data
        self.cascade_time_data = [torch.tensor(seq).unsqueeze(-1) for seq in cascade_time_data]
        s_offset = torch.tensor([0, 0, 0, 1])       # id, follow_num, type
        self.cascade_user_data = [torch.tensor(seq) + s_offset for seq in cascade_user_data]

        self.cascade_text_data = (None if joint_content_enabled else
                                  [torch.tensor(seq).squeeze(-2) for seq in cascade_text_data])
        self.cascade_image_data = (None if joint_content_enabled else
                                   [torch.tensor(seq).squeeze(-2) for seq in cascade_image_data])


        self.cascade_id_data = torch.tensor(cascade_id_data)
        self.cascade_label_data = torch.tensor(cascade_label_data)

        self.mask_image_data = [torch.tensor(seq) for seq in mask_image_data]


        self.user_num = user_num

    def extra_repr(self):
        return f"Split: {self.split}"

    def __len__(self):
        return len(self.cascade_local_data)

    def ordered_indices(self):
        lengths = np.array([seq.shape[0] for seq in self.cascade_local_data])
        indices = np.argsort(lengths)
        return indices, lengths[indices]

    def batch_by_size(self, max_events):
        try:
            from data_utils_fast import batch_by_size_fast
        except ImportError:
            raise ImportError('Please run `python setup.py build_ext --inplace`')

        indices, num_tokens = self.ordered_indices()

        if not isinstance(indices, np.ndarray):
            indices = np.fromiter(indices, dtype=np.int64, count=-1)
        num_tokens_fn = lambda i: num_tokens[i]

        return batch_by_size_fast(
            indices, num_tokens_fn, max_tokens=max_events, max_sentences=-1, bsz_mult=1,
        )

    def __getitem__(self, index):
        text = None if self.cascade_text_data is None else self.cascade_text_data[index]
        images = None if self.cascade_image_data is None else self.cascade_image_data[index]
        return (self.cascade_local_data[index], self.cascade_global_data[index], self.cascade_pyG_data[index],
                self.cascade_time_data[index], self.cascade_user_data[index], text,
                images, self.cascade_id_data[index],
                self.cascade_label_data[index], self.mask_image_data[index])


def spatiotemporal_events_collate_fn(data):
    """Input is a list of tensors with shape (T, 1 + D)
        where T may be different for each tensor.

    Returns:
        event_times: (N, max_T)
        spatial_locations: (N, max_T, D)
        mask: (N, max_T)
    """

    cascade_local_data = [d[0] for d in data]
    cascade_global_data = [d[1] for d in data]
    cascade_pyG_data = [d[2] for d in data]
    cascade_time_data = [d[3] for d in data]
    cascade_user_data = [d[4] for d in data]
    cascade_text_data = [d[5] for d in data]
    cascade_image_data = [d[6] for d in data]
    cascade_id_data = [d[7] for d in data]
    cascade_label_data = [d[8] for d in data]
    mask_image_data = [d[9] for d in data]

    cascade_label_data = torch.stack(cascade_label_data, dim=0)
    cascade_id_data = torch.stack(cascade_id_data, dim=0)


    if len(cascade_local_data) == 0:

        return torch.zeros(1, 1), torch.zeros(1, 1, 2), torch.zeros(1, 1)

    lengths = [seq.shape[0] for seq in cascade_local_data]
    max_len = max(lengths)

    def padded_process(data):
        dim = data[0].shape[1]
        padded_seqs = [torch.cat([s, torch.zeros(max_len - s.shape[0], dim).to(s)], 0) if s.shape[0] != max_len else s for s in data]
        data = torch.stack(padded_seqs, dim=0)
        return data

    def padded_image_process(data):
        dim1 = data[0].shape[1]
        dim2 = data[0].shape[2]
        padded_seqs = [torch.cat([s, torch.zeros(max_len - s.shape[0], dim1, dim2).to(s)], 0) if s.shape[0] != max_len else s for s in data]
        data = torch.stack(padded_seqs, dim=0)
        return data

    cascade_local_data = padded_process(cascade_local_data)
    cascade_global_data = padded_process(cascade_global_data)
    cascade_time_data = padded_process(cascade_time_data)
    cascade_time_data = cascade_time_data.squeeze(-1)
    cascade_user_data = padded_process(cascade_user_data)
    if cascade_text_data[0] is None:
        cascade_text_data, cascade_image_data, mask_image_data = None, None, None
    else:
        cascade_text_data = padded_process(cascade_text_data)
        mask_image_data = padded_process(mask_image_data)
        cascade_image_data = padded_image_process(cascade_image_data)


    mask = torch.stack([torch.cat([torch.ones(seq_len), torch.zeros(max_len - seq_len)], dim=0) for seq_len in lengths])


    return cascade_local_data, cascade_global_data, mask, cascade_time_data, cascade_user_data, cascade_text_data, \
           cascade_image_data, mask_image_data, \
           cascade_label_data, cascade_id_data, cascade_pyG_data

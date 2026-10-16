"""Full observed repost curves from the existing audited follower sidecar.

This does not generate future labels (⑫) or read future event attributes.
"""
import math
import torch


def collate_observed_curves(rows, observation_seconds, *, device=None, dtype=torch.float32):
    if not rows or not math.isfinite(observation_seconds) or observation_seconds <= 0:
        raise ValueError('Need nonempty rows and positive observed deadline')
    curves = []
    for row in rows:
        positions = row['observed_positions_seconds']
        if not positions or positions[0] != (0, 0.):
            raise ValueError('Observed sidecar must begin with the root at zero')
        seen = set()
        times = []
        for position, seconds in positions:
            if position in seen or not math.isfinite(seconds) or not 0 <= seconds <= observation_seconds:
                raise ValueError('Duplicate position or invalid observed event time')
            seen.add(position)
            if position != 0:
                times.append(seconds)
        times.sort()
        points = [[0., 0.]]
        # Repeated users/events still count per event; root is context only.
        points.extend([[math.log2(2 + i), t / observation_seconds] for i, t in enumerate(times)])
        if not times or times[-1] < observation_seconds:
            points.append([math.log2(1 + len(times)), 1.])
        curves.append(points)
    length = max(map(len, curves))
    values = torch.zeros(len(rows), length, 2, device=device, dtype=dtype)
    valid = torch.zeros(len(rows), length, device=device, dtype=torch.bool)
    for i, points in enumerate(curves):
        values[i, :len(points)] = torch.tensor(points, device=device, dtype=dtype)
        valid[i, :len(points)] = True
    return values, valid

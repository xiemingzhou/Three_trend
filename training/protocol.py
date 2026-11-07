"""Optimizer protocols and update-indexed source cosine; importable without torch.

The source uses warmup=0, sets LR after backward and before optimizer.step,
and evaluates online parameters. No parameter regrouping, EMA or model changes.
"""
import copy
import math
import numbers

from .config import CHECKPOINT_SCHEMA

COSINE_CHECKPOINT_SCHEMA = 'trend_popularity_training_v3'
PROTOCOLS = ('legacy_fixed', 'vnoip_cosine')


def _real(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


def _integer(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (1 if positive else 0):
        raise ValueError(f'{name} must be a {"positive" if positive else "nonnegative"} integer')


def resolve_protocol(name='legacy_fixed', *, lr=None, clip_norm=None, weight_decay=1e-6):
    if name not in PROTOCOLS:
        raise ValueError('Unknown training protocol')
    cosine = name == 'vnoip_cosine'
    lr = (.002 if cosine else .001) if lr is None else lr
    clip_norm = (0. if cosine else 5.) if clip_norm is None else clip_norm
    _real(lr, 'LR', positive=True)
    _real(clip_norm, 'clip norm')
    _real(weight_decay, 'weight decay')
    return {'name': name, 'optimizer': 'AdamW', 'lr': float(lr),
            'betas': [.9, .98 if cosine else .999], 'eps': 1e-8,
            'weight_decay': float(weight_decay), 'clip_norm': float(clip_norm),
            'schedule': 'source_cosine' if cosine else 'constant',
            'warmup_steps': 0, 'ema': False, 'parameter_groups': 'single'}


def validate_protocol(protocol):
    if (not isinstance(protocol, dict) or protocol != resolve_protocol(
            protocol.get('name'), lr=protocol.get('lr'), clip_norm=protocol.get('clip_norm'),
            weight_decay=protocol.get('weight_decay'))):
        raise ValueError('Unsupported or incomplete resolved training protocol')


def source_cosine_lr(step, total_steps, base_lr):
    """Original cosine_decay with alpha=0 and warmup=0; endpoint T is zero."""
    _integer(step, 'step')
    _integer(total_steps, 'total steps', positive=True)
    _real(base_lr, 'base LR', positive=True)
    return base_lr * (0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))


class UpdateSchedule:
    """Commit the counter only after a successful optimizer update."""
    def __init__(self, protocol, total_steps=None):
        validate_protocol(protocol)
        if protocol['name'] == 'vnoip_cosine':
            _integer(total_steps, 'total steps', positive=True)
        elif total_steps is not None:
            raise ValueError('Legacy constant LR has no frozen cosine budget')
        self.protocol = copy.deepcopy(protocol)
        self.total_steps = total_steps
        self.completed_steps = 0
        self.last_lr = None

    def _rate(self, step):
        return (self.protocol['lr'] if self.total_steps is None else
                source_cosine_lr(step, self.total_steps, self.protocol['lr']))

    def next_lr(self):
        if self.total_steps is not None and self.completed_steps >= self.total_steps:
            raise ValueError('Cosine update budget is exhausted')
        return self._rate(self.completed_steps)

    def before_step(self, optimizer):
        lr = self.next_lr()
        for group in optimizer.param_groups:
            group['lr'] = lr
        return lr

    def after_step(self):
        self.last_lr = self.next_lr()
        self.completed_steps += 1

    def state_dict(self):
        return {'schema': 'update_schedule_v1', 'protocol': copy.deepcopy(self.protocol),
                'total_steps': self.total_steps, 'completed_steps': self.completed_steps,
                'last_lr': self.last_lr}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('schema') != 'update_schedule_v1'
                or state.get('protocol') != self.protocol or state.get('total_steps') != self.total_steps):
            raise ValueError('Scheduler protocol/total budget differs; start a new run')
        count = state.get('completed_steps')
        _integer(count, 'completed steps')
        if self.total_steps is not None and count > self.total_steps:
            raise ValueError('Completed steps exceed cosine budget')
        expected = self._rate(count - 1) if count else None
        if state.get('last_lr') != expected:
            raise ValueError('Scheduler last LR differs from completed update index')
        self.completed_steps, self.last_lr = count, expected


def checkpoint_protocol(saved):
    """Missing metadata is supported only for historical constant-LR v2."""
    schema = saved.get('checkpoint_schema')
    if schema not in (CHECKPOINT_SCHEMA, COSINE_CHECKPOINT_SCHEMA):
        raise ValueError('Incompatible checkpoint schema: require scalar-popularity v2/v3')
    protocol = saved.get('training_protocol')
    if protocol is None:
        if schema != CHECKPOINT_SCHEMA:
            raise ValueError('Cosine checkpoint is missing its training protocol')
        config = saved.get('training_config', {})
        protocol = resolve_protocol(lr=config.get('lr', .001), clip_norm=config.get('clip_norm', 5.),
                                    weight_decay=config.get('weight_decay', 1e-6))
    validate_protocol(protocol)
    expected_schema = COSINE_CHECKPOINT_SCHEMA if protocol['name'] == 'vnoip_cosine' else CHECKPOINT_SCHEMA
    if schema != expected_schema:
        raise ValueError('Checkpoint schema and training protocol disagree')
    if protocol['name'] == 'vnoip_cosine':
        state = saved.get('scheduler_state')
        if not isinstance(state, dict):
            raise ValueError('Cosine checkpoint is missing scheduler state')
        check = UpdateSchedule(protocol, state.get('total_steps'))
        check.load_state_dict(state)
        _integer(saved.get('global_step'), 'checkpoint global step')
        if saved.get('global_step') != check.completed_steps:
            raise ValueError('Checkpoint global step differs from scheduler state')
    return protocol


def restore_schedule(saved, protocol, schedule, steps_per_epoch):
    if checkpoint_protocol(saved) != protocol:
        raise ValueError('Resume training protocol differs; start a new run/output')
    state = saved.get('scheduler_state')
    if state is None:
        # Historical v2 was fixed LR; its history supplies update count only.
        count = sum(row['optimizer_steps'] for row in saved['history'])
        state = schedule.state_dict()
        state.update(completed_steps=count, last_lr=protocol['lr'] if count else None)
    schedule.load_state_dict(state)
    expected = (saved['epoch'] + 1) * steps_per_epoch
    if (schedule.completed_steps != expected
            or sum(row['optimizer_steps'] for row in saved['history']) != expected
            or saved.get('global_step', expected) != expected):
        raise ValueError('Checkpoint update count/history differs from epoch/loader')


def validate_optimizer(model, optimizer, protocol, *, expected_lr=None):
    validate_protocol(protocol)
    expected = {id(p) for p in model.parameters()}
    actual = [id(p) for group in optimizer.param_groups for p in group['params']]
    if not expected or len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Optimizer parameter coverage has omissions/duplicates/extras')
    if len(optimizer.param_groups) != 1:
        raise ValueError('This protocol requires a single complete parameter group')
    for group in optimizer.param_groups:
        if (list(group['betas']) != protocol['betas'] or group['eps'] != protocol['eps']
                or group['weight_decay'] != protocol['weight_decay']
                or (expected_lr is not None and group['lr'] != expected_lr)):
            raise ValueError('Actual optimizer hyperparameters differ from resolved protocol')
    return {'groups': len(optimizer.param_groups), 'parameter_tensors': len(actual),
            'parameter_elements': sum(p.numel() for p in model.parameters()),
            'self_attns_parameter_tensors': sum('self_attns' in name for name, _ in model.named_parameters()),
            'betas': list(optimizer.param_groups[0]['betas']), 'eps': optimizer.param_groups[0]['eps'],
            'weight_decay': optimizer.param_groups[0]['weight_decay'],
            'current_lr': optimizer.param_groups[0]['lr']}


def build_optimizer(model, protocol):
    import torch
    validate_protocol(protocol)
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol['lr'],
                                  betas=tuple(protocol['betas']), eps=protocol['eps'],
                                  weight_decay=protocol['weight_decay'])
    validate_optimizer(model, optimizer, protocol, expected_lr=protocol['lr'])
    return optimizer

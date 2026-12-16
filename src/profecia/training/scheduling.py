"""Validated neural learning-rate policies; no optional torch import at module load."""
from collections.abc import Mapping
import math


def scheduler_options(value=None):
    """Return effective settings without inserting defaults into legacy model params."""
    if value is None or value == 'none':
        return {'name': 'none'}
    if isinstance(value, str):
        value = {'name': value}
    if not isinstance(value, Mapping):
        raise ValueError('scheduler must be none, plateau, or a scheduler table')
    unknown = set(value) - {'name', 'factor', 'patience', 'min_lr'}
    if unknown:
        raise ValueError(f'Unknown scheduler options: {sorted(unknown)}')
    name = value.get('name', 'plateau')
    if name == 'none':
        if set(value) - {'name'}:
            raise ValueError('A disabled scheduler accepts only name')
        return {'name': 'none'}
    if name != 'plateau':
        raise ValueError('scheduler.name must be none or plateau')
    result = dict(name=name, factor=value.get('factor', .5),
                  patience=value.get('patience', 4), min_lr=value.get('min_lr', 1e-6))
    for key in ['factor', 'min_lr']:
        v = result[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f'scheduler.{key} must be a finite number')
    if not 0 < result['factor'] < 1:
        raise ValueError('scheduler.factor must be between 0 and 1')
    if result['min_lr'] < 0:
        raise ValueError('scheduler.min_lr must be nonnegative')
    v = result['patience']
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError('scheduler.patience must be a nonnegative integer')
    return result


def validate_policy(params):
    """Validate opt-in settings while preserving legacy params and identities."""
    if params.get('monitor', 'mse') not in ['mse', 'mae']:
        raise ValueError('monitor must be mse or mae')
    settings = scheduler_options(params.get('scheduler'))
    if settings['name'] == 'plateau' and settings['min_lr'] > params['learning_rate']:
        raise ValueError('scheduler.min_lr cannot exceed the initial learning_rate')
    if 'lr_schedule' in params:
        schedule = params['lr_schedule']
        if not isinstance(schedule, list) or len(schedule) < params['epochs']:
            raise ValueError('lr_schedule must contain at least one rate per requested epoch')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in schedule):
            raise ValueError('lr_schedule rates must be finite and positive')


def make_scheduler(optimizer, settings):
    if settings['name'] == 'none':
        return None
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    return ReduceLROnPlateau(optimizer, mode='min', factor=settings['factor'],
        patience=settings['patience'], min_lr=settings['min_lr'],
        threshold=0., threshold_mode='abs', cooldown=0)


def schedule_from_history(history, epochs):
    """Extract actual rates used, never rates inferred from TEST or future epochs."""
    rows = history.loc[history.step.between(1, epochs)].sort_values('step')
    if rows.step.tolist() != list(range(1, epochs + 1)) or 'learning_rate' not in rows:
        raise ValueError('Selected learning-rate history is incomplete; retain the source files')
    schedule = rows.learning_rate.astype(float).tolist()
    if any(not math.isfinite(v) or v <= 0 for v in schedule):
        raise ValueError('Selected learning-rate history contains invalid values')
    return schedule

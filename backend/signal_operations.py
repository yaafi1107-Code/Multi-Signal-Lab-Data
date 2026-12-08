import numpy as np
from . import dsp


def signal_operations(rec, channel, params):
    """Pointwise operations on cleaned channels of the same recording."""
    if rec.dataset in ('explosives', 'fruit'):
        raise ValueError('Signal operations unavailable for this dataset in Step 15A')
    op = params.get('operation', 'add')
    if op not in ('add', 'subtract', 'multiply', 'weighted', 'differentiate'):
        raise ValueError('Unknown operation')
    b = int(params.get('channel_b', 0))
    if not 0 <= channel < len(rec.channels) or not 0 <= b < len(rec.channels):
        raise ValueError('Invalid channel')
    axis = np.asarray(rec.axis, float)
    if not np.isfinite(axis).all():
        raise ValueError('Invalid axis')
    sentinel = -5000 if rec.dataset == 'calibration' else None
    a, audit_a = dsp.clean(rec.raw[:, channel], sentinel)
    a = dsp.require(a)
    result = dict(axis=axis, input_a=a, name_a=str(rec.channels[channel]), operation=op, audit_a=audit_a)
    if op == 'differentiate':
        if not rec.regular or rec.dataset == 'calibration':
            raise ValueError('Derivative requires verified regular axis; Calibration is pending verification')
        y = np.gradient(a, axis)
        result['output_unit'] = 'sensor units / ' + rec.unit
    else:
        z, audit_b = dsp.clean(rec.raw[:, b], sentinel)
        z = dsp.require(z)
        alpha = float(params.get('alpha', 0.5))
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError('Weight must be in [0, 1]')
        if op == 'add': y = a + z
        elif op == 'subtract': y = a - z
        elif op == 'multiply': y = a * z
        else: y = alpha*a + (1-alpha)*z
        result.update(input_b=z, name_b=str(rec.channels[b]), audit_b=audit_b, alpha=alpha,
                      output_unit='numeric sensor values; physical unit compatibility not verified')
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite operation result')
    result.update(output=y, metrics=dict(mean=float(np.mean(y)), std=float(np.std(y)),
                  rms=float(np.sqrt(np.mean(y*y))), minimum=float(np.min(y)), maximum=float(np.max(y))))
    return result

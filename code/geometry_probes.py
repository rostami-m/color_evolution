"""Frozen-checkpoint spatial-support and functional chromatic diagnostics.

Every model is evaluated at its own gray for production parity, then at one
common reference gray. The diagnostic subset is declared before training.
These are model responses, not human appearance or neuronal cell identities.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.update(DEVICE='cpu', FORCE_CPU='1', REVISION_THREADS='2',
                  CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0')

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

AMP = .15
AXES = {'BY': np.array([-.5, -.5, 1.]), 'RG': np.array([1., -1., 0.])}
CORE_GEOMETRIES = ((9, 1), (15, 1), (21, 1), (27, 1), (45, 1), (63, 1),
                   (81, 1), (27, 3), (45, 5), (63, 7), (81, 9))
TARGETS = (3, 5, 7, 9, 15, 21)
DIAGNOSTIC_DILATIONS = (1, 3, 5)
OUTER_EXTENTS = (27, 45, 81)
FUNCTIONAL_AXES = {'L': [1., 0., 0.], 'M': [0., 1., 0.], 'S': [0., 0., 1.],
                   'achromatic': [1., 1., 1.], 'RG': [1., -1., 0.], 'BY': [-.5, -.5, 1.]}
FUNCTIONAL_FREQUENCIES = (1, 2, 4, 8)
SCOPES = ('local_target', 'local_boundary', 'local_interior',
          'global_representation', 'output_logits')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise FloatingPointError('Non-finite diagnostic value; undefined calibration must be explicit None.')
    return value


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_geometry(patch_size, target_size, dilation):
    from revision.models import Geometry
    geometry = Geometry(patch_size, target_size)
    if not isinstance(dilation, int) or dilation < 1:
        raise ValueError('Dilation must be a positive integer.')
    if (patch_size-target_size)//2 < dilation:
        raise ValueError('Target calibration must have enough surrounding pixels for the declared support.')
    return geometry


def altered(net, patch_size, target_size, dilation):
    """Change sampling geometry only; preserve all parameters including spatial readouts."""
    geometry = validate_geometry(patch_size, target_size, dilation)
    new = copy.deepcopy(net)
    new.geometry = geometry
    new.center = geometry.center
    new.dilation = int(dilation)
    new.conv1.dilation = (int(dilation), int(dilation))
    new.conv1.padding = (int(dilation), int(dilation))
    # Conv2d caches the F.pad argument used by nonzero padding modes.
    new.conv1._reversed_padding_repeated_twice = (int(dilation),)*4
    new.eval()
    return new


def probe_batch(patch_size, target_size, gray, axis, amplitude=AMP):
    """[neutral, target+, target-, uniform+, uniform-, surround+, surround-]."""
    from revision.models import Geometry
    geometry = Geometry(patch_size, target_size)
    gray, axis = np.asarray(gray, float), np.asarray(axis, float)
    if gray.shape != (3,) or axis.shape != (3,) or not np.isfinite(gray).all() or np.any(gray <= 0):
        raise ValueError('Probe requires finite, positive three-channel gray and three-channel axis.')
    if not np.isfinite(axis).all() or np.max(np.abs(amplitude*axis)) >= 1:
        raise ValueError('Probe contrasts must remain finite and positive in every cone channel.')
    x = np.broadcast_to(gray[None, :, None, None], (7, 3, patch_size, patch_size)).copy()
    c = geometry.center
    for sign, i in ((1, 1), (-1, 2)):
        x[i, :, c, c] = (gray*(1+sign*amplitude*axis))[:, None, None]
    for sign, i in ((1, 3), (-1, 4)):
        x[i] = (gray*(1+sign*amplitude*axis))[:, None, None]
    for sign, i in ((1, 5), (-1, 6)):
        x[i] = (gray*(1+sign*amplitude*axis))[:, None, None]
        x[i, :, c, c] = gray[:, None, None]
    return torch.tensor(x, dtype=torch.float32)


def projected(delta, slope):
    # The slope is computed in float32, preserving production calibration;
    # dot products use float64 exactly as the previous frozen diagnostic.
    delta, slope = np.asarray(delta, np.float64), np.asarray(slope, np.float64)
    if not np.isfinite(delta).all() or not np.isfinite(slope).all():
        raise FloatingPointError('Non-finite response or calibration.')
    denominator, numerator = float(slope@slope), float(delta@slope)
    return dict(raw_signed_projection=numerator,
                normalized_shift=numerator/denominator if denominator > 1e-14 else None,
                calibration_squared_norm=denominator,
                raw_delta=delta.tolist(), calibration_slope=slope.tolist(),
                raw_shift_l2=float(np.linalg.norm(delta)),
                undefined_reason=None if denominator > 1e-14 else 'calibration_squared_norm_not_above_1e-14')


def boundary_masks(geometry, dilation):
    p, c = geometry.patch_size, geometry.center
    target = np.zeros((p, p), bool); target[c, c] = True
    interior = np.zeros_like(target)
    if geometry.target_size > 2*dilation:
        interior[c.start+dilation:c.stop-dilation, c.start+dilation:c.stop-dilation] = True
    return target, target & ~interior, interior


@torch.no_grad()
def probe(net, gray, axis):
    """Published local/global formulas, plus explicit boundary decomposition."""
    p, t, c = net.geometry.patch_size, net.geometry.target_size, net.geometry.center
    x = probe_batch(p, t, gray, axis)
    f = net.features(x).numpy()
    h = net.representation(x).numpy()
    fslope = (f[3, :, p//2, p//2]-f[4, :, p//2, p//2])/(2*AMP)
    hslope = (h[1]-h[2])/(2*AMP)
    delta = (f[5]-f[6])/2
    target, boundary, interior = boundary_masks(net.geometry, net.dilation)
    # Keep the target reduction expression identical to production diagnostics.
    metrics = dict(local_target=projected(delta[:, c, c].mean((1, 2)), fslope),
                   local_boundary=projected(delta[:, boundary].mean(1), fslope),
                   local_interior=(projected(delta[:, c.start+net.dilation:c.stop-net.dilation,
                                                    c.start+net.dilation:c.stop-net.dilation].mean((1, 2)), fslope)
                                   if interior.any() else None),
                   global_representation=projected((h[5]-h[6])/2, hslope),
                   output_logits=None)
    if net.objective == 'classify':
        logits = net(x).numpy()
        metrics['output_logits'] = projected((logits[5]-logits[6])/2, (logits[1]-logits[2])/(2*AMP))
    return metrics


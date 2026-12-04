"""Scientific controls for the only new training-runtime parameter."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from revision.models import make_model


@pytest.fixture(scope='module')
def previous():
    path = Path(__file__).resolve().parent / 'fixtures/models_before_padding.py'
    spec = importlib.util.spec_from_file_location('previous_scientific_models', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('objective', ['classify', 'regress'])
@pytest.mark.parametrize('size,dilation', [(9, 1), (27, 3), (45, 5)])
def test_default_padding_preserves_forward_backward_and_rng(previous, objective, size, dilation):
    config = {'patch_size': size, 'dilation': dilation}
    before = previous.make_model(config, 800061, objective)
    rng_before = torch.get_rng_state().clone()
    after = make_model(config, 800061, objective)
    assert torch.equal(rng_before, torch.get_rng_state())
    for name, weight in before.state_dict().items():
        assert torch.equal(weight, after.state_dict()[name])
    x = torch.as_tensor(np.random.default_rng(803).normal(size=(3, 3, size, size)), dtype=torch.float32)
    y_before, y_after = before(x), after(x)
    assert torch.equal(y_before, y_after)
    y_before.square().sum().backward()
    y_after.square().sum().backward()
    for a, b in zip(before.parameters(), after.parameters()):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize('size,dilation', [(27, 1), (27, 3), (45, 1), (45, 5)])
def test_replicate_changes_only_frame_support(size, dilation):
    cfg = {'patch_size': size, 'dilation': dilation}
    zero = make_model(cfg, 800062)
    replica = make_model(dict(cfg, padding_mode='replicate'), 800062)
    for name, weight in zero.state_dict().items():
        assert torch.equal(weight, replica.state_dict()[name])
    x = torch.full((2, 3, size, size), .1)
    old = zero.conv1(x)
    new = replica.conv1(x)
    explicit = torch.nn.functional.conv2d(
        torch.nn.functional.pad(x, (dilation,) * 4, mode='replicate'),
        replica.conv1.weight, replica.conv1.bias, dilation=dilation)
    assert torch.equal(new, explicit)
    assert torch.equal(old[..., dilation:-dilation, dilation:-dilation],
                       new[..., dilation:-dilation, dilation:-dilation])
    assert not torch.equal(old, new)
    # The unchanged central target is outside the frame's direct influence.
    c = replica.geometry.center
    assert torch.equal(zero.features(x)[:, :, c, c], replica.features(x)[:, :, c, c])


def test_unrecognized_padding_fails():
    with pytest.raises(ValueError, match='padding'):
        make_model({'patch_size': 9, 'padding_mode': 'circular'}, 800063)

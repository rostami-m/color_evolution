"""Isolate global torch mode changed by imported command-line audit functions."""
import pytest
import torch


@pytest.fixture(autouse=True)
def restore_gradient_mode():
    previous = torch.is_grad_enabled()
    try:
        yield
    finally:
        torch.set_grad_enabled(previous)

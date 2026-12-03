"""Check both checkpoint reconstruction paths using trusted in-memory fixtures."""
from functools import partial
import io

import pytest
import pytorch_lightning as pl
import torch
from torch import nn

from generic_neuromotor_interface import networks
from generic_neuromotor_interface.handwriting_utils import CTCGreedyDecoder
from generic_neuromotor_interface.lightning import HandwritingModule


class ScaledBranch(nn.Module):
    stride = 1
    extra_left_context = 0

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs):
        return self.gain * inputs


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("dropout", [0.0, 1.0])
@pytest.mark.parametrize("weight", [0.5, 1.0])
def test_aligned_shortcut_gradient(training, dropout, weight):
    class SlicedTriple(nn.Module):
        stride = 3
        extra_left_context = 2

        def forward(self, inputs):
            return 3 * inputs[:, 2::3]

    inputs = torch.randn(2, 17, 4, requires_grad=True)
    layer = networks.Residual(SlicedTriple(), dropout=dropout, weight=weight).train(training)
    outputs = layer(inputs)
    scale = 1.0 if training and dropout == 1.0 else 1.0 + 3 * weight
    torch.testing.assert_close(outputs, scale * inputs[:, 2::3])
    grad = torch.zeros_like(inputs)
    grad[:, 2::3] = scale
    torch.testing.assert_close(torch.autograd.grad(outputs.sum(), inputs)[0], grad)


@pytest.mark.parametrize("historical", [False, True])
def test_lightning_full_module_and_state_dict_restore(historical, monkeypatch):
    # The fixture includes the actual network object, as in the upstream Lightning checkpoint.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    def make_module():
        return HandwritingModule(networks.Residual(ScaledBranch(), weight=.5),
                                 partial(torch.optim.AdamW, lr=.001), {}, CTCGreedyDecoder())

    previous_anomaly = torch.is_anomaly_enabled()
    try:
        source = make_module()
        with torch.no_grad():
            source.network.child.gain.fill_(3)
        state = {"state_dict": source.state_dict(), "hyper_parameters": dict(source.hparams),
                 "pytorch-lightning_version": pl.__version__}
        if historical:
            del source.network.residual_layout  # Exactly the old serialized attribute set.
        else:
            source.on_save_checkpoint(state)
            assert state["conformer_residual"] == networks.STANDARD_RESIDUAL_LAYOUT
        blob = io.BytesIO()
        torch.save(state, blob)
        blob.seek(0)
        loaded = HandwritingModule.load_from_checkpoint(blob, map_location="cpu")
        inputs = torch.ones(1, 4, 2)
        expected = (3.5 if historical else 2.5) * inputs
        torch.testing.assert_close(loaded(inputs), expected, rtol=0, atol=0)

        fresh = make_module()
        blob.seek(0)
        checkpoint = torch.load(blob, map_location="cpu", weights_only=False)
        fresh.on_load_checkpoint(checkpoint)
        fresh.load_state_dict(checkpoint["state_dict"], strict=True)
        torch.testing.assert_close(fresh(inputs), expected, rtol=0, atol=0)
        checkpoint["conformer_residual"] = "unknown"
        with pytest.raises(ValueError, match="residual layout"):
            fresh.on_load_checkpoint(checkpoint)
    finally:
        torch.autograd.set_detect_anomaly(previous_anomaly)

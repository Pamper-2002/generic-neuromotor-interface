"""Native Lightning checkpoint semantics on synthetic tensors and local test artifacts."""
from functools import partial
from io import BytesIO

import pytest
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader

from generic_neuromotor_interface.handwriting_checkpoint import (
    META_SKIP, RELEASED_LAYOUT, STANDARD, TIME_MAJOR, TRANSPOSED,
)
from generic_neuromotor_interface.lightning import HandwritingModule
from generic_neuromotor_interface.networks import MultiHeadAttention, Residual, SlicedSequential


def new_module(cls=HandwritingModule, **kwargs):
    transform = SlicedSequential(nn.Linear(3, 3, bias=False))
    transform[0].weight.data.zero_()
    attention = MultiHeadAttention(input_dim=3, num_heads=1, window_size=2)
    net = nn.ModuleDict({"ff": Residual(transform, weight=.5), "attn": attention})
    return cls(net, partial(torch.optim.SGD, lr=.01), {}, nn.Identity(), **kwargs)


def state(module):
    return {"pytorch-lightning_version": pl.__version__, "state_dict": module.state_dict(),
            "hyper_parameters": dict(module.hparams)}


def load(checkpoint, **options):
    stream = BytesIO()
    torch.save(checkpoint, stream)
    stream.seek(0)
    return HandwritingModule.load_from_checkpoint(stream, map_location="cpu", **options)


@pytest.mark.parametrize("residual", [META_SKIP, STANDARD])
@pytest.mark.parametrize("kv_layout", [TRANSPOSED, TIME_MAJOR])
def test_tagged_roundtrip_numerics_and_parameter_paths(monkeypatch, residual, kv_layout):
    # Old Lightning delegates to torch.load; only our own in-memory fixture contains full modules.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    original = new_module()
    checkpoint = state(original)
    checkpoint.update(conformer_residual=residual, attention_kv_layout=kv_layout)
    module = load(checkpoint)
    x = torch.ones(1, 2, 3, requires_grad=True)
    y = module.network["ff"](x)
    y.sum().backward()
    gain = .5 if residual == META_SKIP else 1.
    torch.testing.assert_close(y, x * gain)
    torch.testing.assert_close(x.grad, torch.full_like(x, gain))
    windows = torch.arange(12).reshape(1, 2, 2, 3)
    flat = windows.reshape(-1, 2, 3)
    q, k, v = module.network["attn"]._attn_params_op(windows)
    expected = flat.transpose(1, 2).reshape_as(flat) if kv_layout == TRANSPOSED else flat
    assert torch.equal(q, flat[:, -1]) and torch.equal(k, expected) and torch.equal(v, expected)
    saved = state(module)
    module.on_save_checkpoint(saved)
    roundtrip = load(saved)
    assert list(roundtrip.state_dict()) == list(original.state_dict())
    assert roundtrip._handwriting_layout == (residual, kv_layout)


def test_unknown_unmarked_needs_explicit_choice(monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    checkpoint = state(new_module())
    with pytest.raises(ValueError, match="unmarked_layout"):
        load(checkpoint)
    restored = load(checkpoint, unmarked_layout=RELEASED_LAYOUT)
    assert restored._handwriting_layout == RELEASED_LAYOUT
    fresh = HandwritingModule(restored.network, partial(torch.optim.SGD, lr=.01), {}, nn.Identity())
    x = torch.ones(1, 2, 3)
    torch.testing.assert_close(fresh.network["ff"](x), x)
    with pytest.raises(ValueError, match="contradicts"):
        load(dict(checkpoint, attention_kv_layout=TIME_MAJOR), unmarked_layout=RELEASED_LAYOUT)


class ResumeFixture(HandwritingModule):
    def training_step(self, x, batch_idx):
        return self.network["ff"](x).square().mean()

    def configure_optimizers(self):
        return self.optimizer(self.parameters())

    def on_train_epoch_end(self):
        # This fixture tests optimizer restoration with a tensor loss, without CTC metrics.
        pass


def test_trainer_resume_keeps_declared_convention(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    loader = DataLoader(torch.ones(2, 2, 3), batch_size=1)
    def trainer(steps):
        return pl.Trainer(max_steps=steps, accelerator="cpu", logger=False, enable_checkpointing=False,
                          enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
    first = trainer(1)
    first.fit(new_module(ResumeFixture), loader)
    path = tmp_path / "resume.ckpt"
    first.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=False)
    assert (checkpoint.pop("conformer_residual"), checkpoint.pop("attention_kv_layout")) == (STANDARD, TIME_MAJOR)
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="unmarked_layout"):
        trainer(2).fit(new_module(ResumeFixture), loader, ckpt_path=path)
    model = new_module(ResumeFixture, unmarked_layout=RELEASED_LAYOUT)
    second = trainer(2)
    second.fit(model, loader, ckpt_path=path)
    assert second.global_step == 2 and model._handwriting_layout == RELEASED_LAYOUT

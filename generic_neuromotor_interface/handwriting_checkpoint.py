"""Execution conventions for native Lightning handwriting checkpoints."""
import hashlib
import os
from pathlib import Path

from .networks import MultiHeadAttention, Residual


STANDARD = "standard_conformer_v1"
META_SKIP = "meta_scaled_skip_v1"
TIME_MAJOR = "time_major"
TRANSPOSED = "transposed_reshape"
RELEASED_LAYOUT = (META_SKIP, TRANSPOSED)
_OFFICIAL_SIZE = 13_113_622
_OFFICIAL_SHA256 = "b97de4924c62ee8deecde57508058b0c6150cb22a9a70645640a8d069713de28"


def released_checkpoint(path):
    """Only the exact public release selects the legacy convention automatically."""
    if hasattr(path, "seekable") and path.seekable():
        start = path.tell()
        try:
            if path.seek(0, os.SEEK_END) != _OFFICIAL_SIZE:
                return False
            path.seek(0)
            return hashlib.sha256(path.read()).hexdigest() == _OFFICIAL_SHA256
        finally:
            path.seek(start)
    if not isinstance(path, (str, os.PathLike)) or "://" in str(path):
        return False
    path = Path(path)
    return (path.is_file() and path.stat().st_size == _OFFICIAL_SIZE
            and hashlib.sha256(path.read_bytes()).hexdigest() == _OFFICIAL_SHA256)


def resolve_layout(checkpoint, explicit, official=False):
    if explicit is not None:
        if not isinstance(explicit, (tuple, list)) or len(explicit) != 2:
            raise ValueError("unmarked_layout must contain a residual and a K/V layout")
        explicit = tuple(explicit)
    recorded = (checkpoint.get("conformer_residual"), checkpoint.get("attention_kv_layout"))
    fallback = RELEASED_LAYOUT if official else explicit
    if official and explicit is not None and explicit != RELEASED_LAYOUT:
        raise ValueError("Explicit layout contradicts the official handwriting release")
    layout = tuple(value if value is not None else (fallback[i] if fallback else None)
                   for i, value in enumerate(recorded))
    if layout[0] not in (STANDARD, META_SKIP) or layout[1] not in (TIME_MAJOR, TRANSPOSED):
        raise ValueError("Unknown handwriting layout. For an unmarked checkpoint, supply "
                         "unmarked_layout=(conformer_residual, attention_kv_layout) from its training source")
    if fallback is not None and layout != fallback:
        raise ValueError("Explicit or official layout contradicts the checkpoint")
    return layout


class _HistoricalResidual(Residual):
    def forward(self, inputs):
        skip = inputs[:, self.extra_left_context :: self.stride]
        return self.child(inputs) + self.weight * self.dropout(skip)


class _HistoricalAttention(MultiHeadAttention):
    def _attn_params_op(self, windows):
        flat = windows.reshape(-1, self.window_size, self.input_dim)
        kv = flat.transpose(1, 2).reshape_as(flat)
        return flat[:, -1], kv, kv


def apply_layout(network, layout):
    # Preserve parameter objects and module paths, including optimizer references on resume.
    for module in network.modules():
        if type(module) in (Residual, _HistoricalResidual):
            module.__class__ = _HistoricalResidual if layout[0] == META_SKIP else Residual
        elif type(module) in (MultiHeadAttention, _HistoricalAttention):
            module.__class__ = _HistoricalAttention if layout[1] == TRANSPOSED else MultiHeadAttention

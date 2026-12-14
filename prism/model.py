"""Portable NumPy equivalent of the two-branch PyTorch attention head."""

import numpy as np
from .encode import ROOT, softmax


def project(x, params, key):
    return x @ params[key + ".weight"].T + params[key + ".bias"]


def predict(x, params, mask=(True, True)):
    x = np.atleast_2d(x)
    mask = np.asarray(mask, dtype=bool)
    if not np.all(mask.any(axis=-1)):
        raise ValueError("Provide text or an image.")
    t = np.concatenate([x[:, :512] * 10, x[:, 1024:] * 2], axis=1)
    h = np.stack(
        [
            np.tanh(project(t, params, "txt")),
            np.tanh(project(x[:, 512:1024] * 10, params, "img")),
        ],
        1,
    )
    score = project(h, params, "gate").squeeze(-1)
    w = softmax(np.where(mask, score, -1e8))
    z = (h * w[:, :, None]).sum(axis=1)
    out = project(z, params, "decision")
    return (
        softmax(out[:, :3] / params["temperature"][0]),
        softmax(out[:, 3:] / params["temperature"][1]),
        w,
    )


def load_model():
    with np.load(ROOT / "artifacts/fusion.npz", allow_pickle=False) as f:
        return dict(f)

"""Adam optimizer, batching, and the training loop."""

from __future__ import annotations

import math

import numpy as np

from .model import ModelConfig, init_params, loss_and_grad
from .tokenizer import CharTokenizer


class Adam:
    """Adam optimizer over a dict of parameter arrays."""

    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive and finite")
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_count = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, params, grads):
        if set(grads) != set(params):
            raise ValueError("gradient keys do not match parameter keys")
        if set(params) != set(self.m):
            raise ValueError("parameter keys do not match optimizer state")
        checked = {}
        for name, param in params.items():
            if param.shape != self.m[name].shape:
                raise ValueError(f"parameter shape mismatch for {name}")
            grad = np.asarray(grads[name])
            if grad.shape != param.shape:
                raise ValueError(f"gradient shape mismatch for {name}")
            if not np.isfinite(grad).all():
                raise ValueError(f"gradient for {name} is not finite")
            checked[name] = grad
        self.step_count += 1
        for name, param in params.items():
            grad = checked[name]
            self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * grad**2
            m_hat = self.m[name] / (1 - self.beta1**self.step_count)
            v_hat = self.v[name] / (1 - self.beta2**self.step_count)
            params[name] = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def sample_batch(ids, context_length, batch_size, rng):
    """Cut random contiguous windows into (inputs, targets) pairs."""
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError("ids must be a 1-D array")
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError("ids must be integers")
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        raise TypeError("context_length must be an integer")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if len(ids) <= context_length:
        raise ValueError("text is too short for the requested context_length")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    starts = rng.integers(0, len(ids) - context_length, size=batch_size)
    windows = np.stack(
        [ids[start : start + context_length + 1] for start in starts]
    )
    return windows[:, :-1], windows[:, 1:]


def train(
    tokenizer: CharTokenizer,
    text: str,
    config: ModelConfig,
    steps: int = 300,
    batch_size: int = 8,
    lr: float = 3e-3,
    seed: int = 0,
):
    """Train a fresh model on text and return (params, per-step losses)."""
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("config.vocab_size must match tokenizer.vocab_size")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps <= 0:
        raise ValueError("steps must be positive")
    ids = tokenizer.encode(text)
    rng = np.random.default_rng(seed)
    params = init_params(config, seed=seed)
    optimizer = Adam(params, lr=lr)
    losses = []
    for _ in range(steps):
        inputs, targets = sample_batch(
            ids, config.context_length, batch_size, rng
        )
        loss, grads = loss_and_grad(params, config, inputs, targets)
        optimizer.step(params, grads)
        losses.append(loss)
    return params, losses

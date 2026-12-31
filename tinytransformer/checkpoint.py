"""Save and load model params, config, and tokenizer as a single .npz file."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .model import ModelConfig, param_shapes
from .tokenizer import CharTokenizer


def save_checkpoint(path, params, config: ModelConfig, tokenizer: CharTokenizer):
    """Write params, config, and tokenizer vocab to an exact path."""
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("config.vocab_size must match tokenizer.vocab_size")
    shapes = param_shapes(config)
    if set(params) != set(shapes):
        raise ValueError("parameter keys do not match the config")
    arrays = {
        "config": np.array(json.dumps(asdict(config))),
        "chars": np.array("".join(tokenizer.chars)),
    }
    for name, shape in shapes.items():
        value = np.asarray(params[name])
        if value.shape != shape:
            raise ValueError(f"parameter shape mismatch for {name}")
        if not np.issubdtype(value.dtype, np.floating):
            raise TypeError(f"parameter {name} must be floating point")
        if not np.isfinite(value).all():
            raise ValueError(f"parameter {name} is not finite")
        arrays[name] = value
    path = Path(path)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.savez(handle, **arrays)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def load_checkpoint(path):
    """Load a checkpoint written by save_checkpoint.

    Returns (params, config, tokenizer).
    """
    with np.load(path, allow_pickle=False) as data:
        if "config" not in data or "chars" not in data:
            raise ValueError("checkpoint is missing config or chars")
        config_raw = data["config"]
        chars_raw = data["chars"]
        if config_raw.shape != () or config_raw.dtype.kind != "U":
            raise ValueError("checkpoint config must be a JSON string")
        if chars_raw.shape != () or chars_raw.dtype.kind != "U":
            raise ValueError("checkpoint chars must be a string")
        config_dict = json.loads(str(config_raw))
        if not isinstance(config_dict, dict):
            raise ValueError("checkpoint config must be a JSON object")
        config = ModelConfig(**config_dict)
        tokenizer = CharTokenizer(str(chars_raw))
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                "checkpoint vocab_size does not match its vocabulary"
            )
        shapes = param_shapes(config)
        names = set(data.files) - {"config", "chars"}
        if names != set(shapes):
            raise ValueError("checkpoint parameter keys do not match the config")
        params = {}
        for name, shape in shapes.items():
            raw = data[name]
            if raw.shape != shape:
                raise ValueError(
                    f"checkpoint parameter shape mismatch for {name}"
                )
            if not np.issubdtype(raw.dtype, np.floating):
                raise TypeError(
                    f"checkpoint parameter {name} must be floating point"
                )
            value = np.array(raw, dtype=np.float64)
            if not np.isfinite(value).all():
                raise ValueError(f"checkpoint parameter {name} is not finite")
            params[name] = value
    return params, config, tokenizer

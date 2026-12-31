import json
from dataclasses import asdict

import numpy as np
import pytest

from tinytransformer import (
    CharTokenizer,
    ModelConfig,
    generate,
    init_params,
    load_checkpoint,
    save_checkpoint,
)


def _setup():
    tokenizer = CharTokenizer.from_text("abcde")
    config = ModelConfig(
        vocab_size=5, context_length=4, d_model=4, n_heads=2, n_layers=2, d_ff=8
    )
    params = init_params(config, seed=3)
    return params, config, tokenizer


def _metadata(config, tokenizer):
    return {
        "config": np.array(json.dumps(asdict(config))),
        "chars": np.array("".join(tokenizer.chars)),
    }


def test_round_trip_restores_model_and_generation(tmp_path):
    params, config, tokenizer = _setup()
    path = tmp_path / "model.npz"

    save_checkpoint(path, params, config, tokenizer)
    loaded_params, loaded_config, loaded_tokenizer = load_checkpoint(path)

    assert loaded_config == config
    assert loaded_tokenizer.chars == tokenizer.chars
    assert set(loaded_params) == set(params)
    for name in params:
        assert np.array_equal(loaded_params[name], params[name])
    assert generate(loaded_params, loaded_config, loaded_tokenizer, "abc", 6) == (
        generate(params, config, tokenizer, "abc", 6)
    )


def test_save_uses_exact_path(tmp_path):
    params, config, tokenizer = _setup()
    path = tmp_path / "checkpoint.bin"

    save_checkpoint(path, params, config, tokenizer)

    assert path.exists()
    assert not (tmp_path / "checkpoint.bin.npz").exists()
    load_checkpoint(path)


def test_failed_save_keeps_existing_checkpoint(tmp_path, monkeypatch):
    params, config, tokenizer = _setup()
    path = tmp_path / "model.npz"
    save_checkpoint(path, params, config, tokenizer)
    before = path.read_bytes()

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("tinytransformer.checkpoint.np.savez", fail_write)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, params, config, tokenizer)

    assert path.read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == ["model.npz"]
    load_checkpoint(path)


def test_save_validation(tmp_path):
    params, config, tokenizer = _setup()
    path = tmp_path / "bad.npz"

    with pytest.raises(ValueError, match="vocab_size"):
        save_checkpoint(path, params, config, CharTokenizer.from_text("abc"))
    with pytest.raises(ValueError, match="keys"):
        save_checkpoint(path, dict(params, extra=np.zeros(1)), config, tokenizer)
    missing = {name: value for name, value in params.items() if name != "head_w"}
    with pytest.raises(ValueError, match="keys"):
        save_checkpoint(path, missing, config, tokenizer)
    with pytest.raises(ValueError, match="shape"):
        save_checkpoint(
            path, dict(params, head_w=np.zeros((4, 4))), config, tokenizer
        )
    with pytest.raises(TypeError, match="floating"):
        save_checkpoint(
            path,
            dict(params, head_w=np.zeros((4, 5), dtype=int)),
            config,
            tokenizer,
        )
    with pytest.raises(ValueError, match="finite"):
        save_checkpoint(
            path, dict(params, ln_f_g=np.full(4, np.nan)), config, tokenizer
        )
    assert not path.exists()


def test_load_rejects_bad_metadata(tmp_path):
    params, config, tokenizer = _setup()
    meta = _metadata(config, tokenizer)

    path = tmp_path / "missing.npz"
    np.savez(path, **params)
    with pytest.raises(ValueError, match="missing"):
        load_checkpoint(path)

    path = tmp_path / "config_number.npz"
    np.savez(path, **params, **dict(meta, config=np.array(3)))
    with pytest.raises(ValueError, match="JSON string"):
        load_checkpoint(path)

    path = tmp_path / "chars_number.npz"
    np.savez(path, **params, **dict(meta, chars=np.array(3)))
    with pytest.raises(ValueError, match="string"):
        load_checkpoint(path)

    path = tmp_path / "config_list.npz"
    np.savez(path, **params, **dict(meta, config=np.array("[]")))
    with pytest.raises(ValueError, match="JSON object"):
        load_checkpoint(path)

    path = tmp_path / "config_keys.npz"
    bad_config = np.array(json.dumps({"vocab_size": 5, "bogus": 1}))
    np.savez(path, **params, **dict(meta, config=bad_config))
    with pytest.raises(TypeError):
        load_checkpoint(path)


def test_load_rejects_vocab_mismatch(tmp_path):
    params, config, tokenizer = _setup()
    meta = _metadata(config, tokenizer)
    meta["chars"] = np.array("abc")
    path = tmp_path / "vocab.npz"
    np.savez(path, **params, **meta)

    with pytest.raises(ValueError, match="vocab_size"):
        load_checkpoint(path)


def test_load_rejects_bad_params(tmp_path):
    params, config, tokenizer = _setup()
    meta = _metadata(config, tokenizer)

    path = tmp_path / "keys.npz"
    np.savez(path, **dict(params, extra=np.zeros(1)), **meta)
    with pytest.raises(ValueError, match="keys"):
        load_checkpoint(path)

    path = tmp_path / "shape.npz"
    np.savez(path, **dict(params, head_w=np.zeros((4, 4))), **meta)
    with pytest.raises(ValueError, match="shape"):
        load_checkpoint(path)

    path = tmp_path / "dtype.npz"
    np.savez(path, **dict(params, head_w=np.zeros((4, 5), dtype=int)), **meta)
    with pytest.raises(TypeError, match="floating"):
        load_checkpoint(path)

    path = tmp_path / "nan.npz"
    np.savez(path, **dict(params, head_w=np.full((4, 5), np.inf)), **meta)
    with pytest.raises(ValueError, match="finite"):
        load_checkpoint(path)

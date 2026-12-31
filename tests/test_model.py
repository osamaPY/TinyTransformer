import numpy as np
import pytest

from tinytransformer import (
    CharTokenizer,
    ModelConfig,
    forward,
    generate,
    init_params,
    loss_and_grad,
)

SMALL = ModelConfig(
    vocab_size=5, context_length=4, d_model=4, n_heads=2, n_layers=2, d_ff=8
)


def _loss(params, config, inputs, targets):
    logits = forward(params, config, inputs)
    b, t = targets.shape
    total = 0.0
    for row in range(b):
        for col in range(t):
            entries = logits[row, col]
            entries = entries - entries.max()
            total -= entries[targets[row, col]] - np.log(np.exp(entries).sum())
    return total / (b * t)


def test_config_validates_fields():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=5, d_model=5, n_heads=2)
    defaults = {
        "vocab_size": 4,
        "context_length": 4,
        "d_model": 4,
        "n_heads": 2,
        "n_layers": 1,
        "d_ff": 8,
    }
    for field in defaults:
        kwargs = dict(defaults)
        kwargs[field] = 0
        with pytest.raises(ValueError, match=field):
            ModelConfig(**kwargs)
    with pytest.raises(TypeError):
        ModelConfig(vocab_size=True)


def test_init_params_shapes_and_determinism():
    params = init_params(SMALL, seed=3)
    again = init_params(SMALL, seed=3)

    assert set(params) == set(again)
    for name in params:
        assert params[name].shape == again[name].shape
        assert np.array_equal(params[name], again[name])
    assert params["tok_emb"].shape == (5, 4)
    assert params["pos_emb"].shape == (4, 4)
    assert params["head_w"].shape == (4, 5)
    assert params["l0.w1"].shape == (4, 8)
    assert params["l1.w2"].shape == (8, 4)
    assert np.array_equal(params["l0.ln1_g"], np.ones(4))


def test_forward_shapes_and_repeatability():
    params = init_params(SMALL, seed=0)
    tokens = np.array([[0, 1, 2], [3, 4, 0]])

    logits = forward(params, SMALL, tokens)

    assert logits.shape == (2, 3, 5)
    assert np.all(np.isfinite(logits))
    assert np.allclose(logits, forward(params, SMALL, tokens))


def test_attention_is_causal():
    params = init_params(SMALL, seed=1)
    first = np.array([[0, 1, 2, 3]])
    second = np.array([[0, 1, 2, 4]])

    out_first = forward(params, SMALL, first)
    out_second = forward(params, SMALL, second)

    assert np.allclose(out_first[:, :3], out_second[:, :3])
    assert not np.allclose(out_first[:, 3], out_second[:, 3])


def test_forward_rejects_bad_tokens():
    params = init_params(SMALL, seed=0)
    bad_inputs = [
        (np.array([0, 1]), ValueError),
        (np.zeros((0, 2), dtype=int), ValueError),
        (np.zeros((1, 0), dtype=int), ValueError),
        (np.array([[0, 5]]), ValueError),
        (np.array([[0, -1]]), ValueError),
        (np.zeros((1, 5), dtype=int), ValueError),
        (np.zeros((1, 2), dtype=float), TypeError),
        (np.array([[True, False]]), TypeError),
    ]
    for tokens, error in bad_inputs:
        with pytest.raises(error):
            forward(params, SMALL, tokens)


def test_loss_matches_manual_cross_entropy():
    rng = np.random.default_rng(0)
    params = init_params(SMALL, seed=0)
    inputs = rng.integers(0, 5, size=(2, 3))
    targets = rng.integers(0, 5, size=(2, 3))

    loss, grads = loss_and_grad(params, SMALL, inputs, targets)

    assert loss == pytest.approx(_loss(params, SMALL, inputs, targets), rel=1e-12)
    assert set(grads) == set(params)
    for name in params:
        assert grads[name].shape == params[name].shape
        assert np.all(np.isfinite(grads[name]))


def test_gradients_match_finite_differences():
    config = ModelConfig(
        vocab_size=5,
        context_length=3,
        d_model=4,
        n_heads=2,
        n_layers=2,
        d_ff=8,
    )
    params = init_params(config, seed=2)
    inputs = np.array([[0, 1, 2], [2, 3, 4]])
    targets = np.array([[1, 2, 3], [3, 4, 0]])

    _, grads = loss_and_grad(params, config, inputs, targets)

    eps = 1e-6
    for name, value in params.items():
        flat = value.reshape(-1)
        grad_flat = grads[name].reshape(-1)
        for index in range(flat.size):
            original = flat[index]
            flat[index] = original + eps
            plus = _loss(params, config, inputs, targets)
            flat[index] = original - eps
            minus = _loss(params, config, inputs, targets)
            flat[index] = original
            numeric = (plus - minus) / (2 * eps)
            tolerance = 1e-6 * (1.0 + abs(grad_flat[index]))
            assert abs(numeric - grad_flat[index]) < tolerance, name


def test_generate_preserves_prompt_and_length():
    tokenizer = CharTokenizer.from_text("abcde")
    params = init_params(SMALL, seed=0)

    out = generate(params, SMALL, tokenizer, "abc", max_new_tokens=4)

    assert out.startswith("abc")
    assert len(out) == 7
    assert set(out) <= set("abcde")


def test_generate_is_deterministic_and_respects_context_window():
    tokenizer = CharTokenizer.from_text("abcde")
    params = init_params(SMALL, seed=4)

    first = generate(params, SMALL, tokenizer, "abcdeab", max_new_tokens=6)
    second = generate(params, SMALL, tokenizer, "abcdeab", max_new_tokens=6)

    assert first == second
    assert len(first) == 13


def test_generate_sampling_is_seeded():
    tokenizer = CharTokenizer.from_text("abcde")
    params = init_params(SMALL, seed=5)

    first = generate(
        params, SMALL, tokenizer, "ab", max_new_tokens=5, temperature=1.0, seed=7
    )
    second = generate(
        params, SMALL, tokenizer, "ab", max_new_tokens=5, temperature=1.0, seed=7
    )

    assert first == second


def test_generate_tiny_temperature_stays_finite():
    tokenizer = CharTokenizer.from_text("abcde")
    params = init_params(SMALL, seed=6)

    out = generate(
        params, SMALL, tokenizer, "ab", max_new_tokens=6, temperature=1e-300
    )

    assert out.startswith("ab")
    assert len(out) == 8
    assert set(out) <= set("abcde")


def test_generate_validation():
    tokenizer = CharTokenizer.from_text("abcde")
    params = init_params(SMALL, seed=0)

    with pytest.raises(ValueError, match="prompt"):
        generate(params, SMALL, tokenizer, "", 1)
    with pytest.raises(ValueError, match="negative"):
        generate(params, SMALL, tokenizer, "a", -1)
    with pytest.raises(ValueError, match="temperature"):
        generate(params, SMALL, tokenizer, "a", 1, temperature=-0.1)
    with pytest.raises(ValueError, match="finite"):
        generate(params, SMALL, tokenizer, "a", 1, temperature=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        generate(params, SMALL, tokenizer, "a", 1, temperature=float("inf"))
    with pytest.raises(TypeError):
        generate(params, SMALL, tokenizer, "a", 1, temperature="1")
    with pytest.raises(TypeError):
        generate(params, SMALL, tokenizer, "a", 1, temperature=True)
    with pytest.raises(TypeError):
        generate(params, SMALL, tokenizer, "a", True)
    with pytest.raises(ValueError, match="vocab_size"):
        generate(params, SMALL, CharTokenizer.from_text("abc"), "a", 1)

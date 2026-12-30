import numpy as np
import pytest

from tinytransformer import (
    Adam,
    CharTokenizer,
    ModelConfig,
    generate,
    sample_batch,
    train,
)


def test_adam_steps_match_formula():
    params = {"w": np.array([1.0, -2.0])}
    lr, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8
    optimizer = Adam(params, lr=lr, beta1=beta1, beta2=beta2, eps=eps)
    first_moment = np.zeros(2)
    second_moment = np.zeros(2)
    expected = np.array([1.0, -2.0])

    for step, gradient in enumerate(
        (np.array([0.5, -1.0]), np.array([-0.25, 0.75])), start=1
    ):
        optimizer.step(params, {"w": gradient})
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient**2
        m_hat = first_moment / (1 - beta1**step)
        v_hat = second_moment / (1 - beta2**step)
        expected = expected - lr * m_hat / (np.sqrt(v_hat) + eps)
        assert params["w"] == pytest.approx(expected)


def test_adam_validation():
    params = {"w": np.zeros(2)}
    with pytest.raises(ValueError):
        Adam(params, lr=0)
    with pytest.raises(ValueError):
        Adam(params, beta1=1.0)
    with pytest.raises(ValueError):
        Adam(params, beta2=-0.1)
    with pytest.raises(ValueError):
        Adam(params, eps=0)
    with pytest.raises(ValueError, match="finite"):
        Adam(params, lr=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        Adam(params, eps=float("inf"))
    optimizer = Adam(params)
    with pytest.raises(ValueError, match="keys"):
        optimizer.step(params, {"x": np.zeros(2)})
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(params, {"w": np.zeros(3)})


def test_adam_validates_before_updating():
    params = {"a": np.array([1.0]), "b": np.array([2.0])}
    optimizer = Adam(params)
    before = {name: value.copy() for name, value in params.items()}

    with pytest.raises(ValueError, match="finite"):
        optimizer.step(params, {"a": np.array([0.5]), "b": np.array([np.nan])})
    with pytest.raises(ValueError, match="shape"):
        optimizer.step(params, {"a": np.array([0.5]), "b": np.zeros(2)})
    with pytest.raises(ValueError, match="optimizer state"):
        optimizer.step(
            {"a": params["a"], "c": np.array([1.0])},
            {"a": np.array([0.5]), "c": np.array([0.5])},
        )
    with pytest.raises(ValueError, match="parameter shape"):
        optimizer.step(
            {"a": np.zeros(2), "b": params["b"]},
            {"a": np.zeros(2), "b": np.zeros(1)},
        )

    assert optimizer.step_count == 0
    for name, value in params.items():
        assert np.array_equal(value, before[name])


def test_sample_batch_windows():
    ids = np.arange(10)
    rng = np.random.default_rng(0)

    inputs, targets = sample_batch(ids, context_length=3, batch_size=4, rng=rng)

    assert inputs.shape == (4, 3)
    assert targets.shape == (4, 3)
    for row in range(4):
        assert np.array_equal(targets[row], inputs[row] + 1)
        assert 0 <= inputs[row, 0] <= len(ids) - 4


def test_sample_batch_validation():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too short"):
        sample_batch(np.arange(3), context_length=3, batch_size=1, rng=rng)
    with pytest.raises(ValueError, match="1-D"):
        sample_batch(np.zeros((2, 3), dtype=int), 2, 1, rng)
    with pytest.raises(ValueError, match="batch_size"):
        sample_batch(np.arange(10), 2, 0, rng)
    with pytest.raises(TypeError, match="integers"):
        sample_batch(np.array([0.0, 1.0, 2.0]), 1, 1, rng)
    with pytest.raises(ValueError, match="context_length"):
        sample_batch(np.arange(10), 0, 1, rng)
    with pytest.raises(TypeError, match="context_length"):
        sample_batch(np.arange(10), 2.0, 1, rng)
    with pytest.raises(TypeError, match="batch_size"):
        sample_batch(np.arange(10), 2, True, rng)


def test_train_decreases_loss_and_is_deterministic():
    text = "abacabadabacaba" * 8
    tokenizer = CharTokenizer.from_text(text)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
    )

    params_a, losses_a = train(
        tokenizer, text, config, steps=80, batch_size=4, lr=3e-3, seed=1
    )
    params_b, losses_b = train(
        tokenizer, text, config, steps=80, batch_size=4, lr=3e-3, seed=1
    )

    assert np.mean(losses_a[-10:]) < 0.7 * losses_a[0]
    assert losses_a == losses_b
    for name in params_a:
        assert np.array_equal(params_a[name], params_b[name])


def test_train_end_to_end_generates():
    text = "the cat sat on the mat. " * 6
    tokenizer = CharTokenizer.from_text(text)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
    )

    params, losses = train(tokenizer, text, config, steps=20, batch_size=4)

    out = generate(params, config, tokenizer, "the ", max_new_tokens=5)
    assert out.startswith("the ")
    assert len(out) == 9
    assert len(losses) == 20


def test_train_validation():
    tokenizer = CharTokenizer.from_text("abc")
    wrong_vocab = ModelConfig(
        vocab_size=4, context_length=2, d_model=4, n_heads=2, d_ff=8
    )
    with pytest.raises(ValueError, match="vocab_size"):
        train(tokenizer, "abcabc", wrong_vocab)
    config = ModelConfig(
        vocab_size=3, context_length=2, d_model=4, n_heads=2, d_ff=8
    )
    with pytest.raises(ValueError, match="too short"):
        train(tokenizer, "ab", config, steps=1)
    with pytest.raises(ValueError, match="steps"):
        train(tokenizer, "abcabc", config, steps=0)
    with pytest.raises(TypeError):
        train(tokenizer, "abcabc", config, steps=True)

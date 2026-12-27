"""Train a tiny character model on a short text and sample from it."""

import numpy as np

from tinytransformer import CharTokenizer, ModelConfig, generate, train

TEXT = (
    "the tiny transformer reads a short text and learns to predict the next character. "
    "it has no prebuilt attention layers, only matrix multiplies and softmax. "
) * 3


def main():
    tokenizer = CharTokenizer.from_text(TEXT)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=24,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
    )
    params, losses = train(
        tokenizer, TEXT, config, steps=300, batch_size=8, lr=3e-3, seed=0
    )
    print(
        f"vocab: {tokenizer.vocab_size}, "
        f"parameters: {sum(p.size for p in params.values())}"
    )
    print(
        f"loss: first {losses[0]:.3f}, "
        f"last-20 mean {np.mean(losses[-20:]):.3f}"
    )
    print("greedy sample:")
    print(generate(params, config, tokenizer, "the tiny ", max_new_tokens=80))
    print("sampled continuation:")
    print(
        generate(
            params,
            config,
            tokenizer,
            "this is a ",
            max_new_tokens=80,
            temperature=0.8,
            seed=1,
        )
    )


if __name__ == "__main__":
    main()

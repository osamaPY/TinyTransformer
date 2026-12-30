# TinyTransformer

Live report: <https://osamapy.github.io/TinyTransformer/>

A small GPT-style transformer language model in NumPy. The forward pass,
backpropagation, Adam optimizer, and sampling are written in this repo, without
PyTorch autograd or prebuilt transformer layers.

## What is included

- `CharTokenizer`: character-level tokenizer over a sorted vocabulary.
- `ModelConfig`, `init_params`, `forward`: token and position embeddings, causal
  multi-head self-attention, layer norm, ReLU MLP blocks, and an output head.
- `loss_and_grad`: next-token cross-entropy loss and analytic gradients for
  every parameter.
- `Adam`, `sample_batch`, `train`: optimizer, random contiguous-window batches,
  and the training loop.
- `generate`: greedy or temperature-sampled autoregressive continuation,
  cropping context to `context_length`.
- `save_checkpoint`, `load_checkpoint`: store params, config, and tokenizer
  vocab in one `.npz` file (plain arrays and JSON strings, no pickle).

## How it works

Input token ids are mapped through a token embedding and a learned position
embedding. Each of the `n_layers` blocks adds two residual branches: causal
multi-head self-attention over layer-normalized inputs, then a two-layer ReLU
MLP over layer-normalized inputs. The final layer norm is followed by a linear
head that produces one logit per vocabulary entry at each position.

Attention for head `h` with query `Q`, key `K`, and value `V` is
`softmax(Q K^T / sqrt(d_head) + M) V`, where `M` is a large negative value
above the diagonal so position `i` only attends to positions `j <= i`. The loss is the mean
cross-entropy over next-token targets. `loss_and_grad` caches the forward
intermediates and walks the graph backwards by hand. The gradient check in
`tests/test_model.py` compares every parameter gradient with centered finite
differences.

## Run

Requires Python 3.10+ and NumPy.

Install the tagged release from GitHub:

```powershell
pip install "tinytransformer @ git+https://github.com/osamaPY/TinyTransformer.git@v0.1.1"
```

For development, work in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

The demo trains the model for 300 steps on a short repeated text (18,880
parameters, seed 0) and samples from it:

```text
vocab: 22, parameters: 18880
loss: first 3.104, last-20 mean 0.200
greedy sample:
the tiny transformer reads a short text and learns to predict the next chararacter. iter.
sampled continuation:
this is a no predil shora short text and learns to predict the next chararacterneracter. i
```

The loss falls to near zero because the demo text repeats; the goal is to show
the full forward, backward, and sampling path working, not general language
modeling quality.

To save a trained model and load it again:

```python
from tinytransformer import (
    CharTokenizer,
    ModelConfig,
    load_checkpoint,
    save_checkpoint,
    train,
)

text = "the tiny transformer reads a short text. " * 3
tokenizer = CharTokenizer.from_text(text)
config = ModelConfig(vocab_size=tokenizer.vocab_size)
params, losses = train(tokenizer, text, config, steps=50)

save_checkpoint("checkpoint.npz", params, config, tokenizer)
params, config, tokenizer = load_checkpoint("checkpoint.npz")
```

## Training report

`docs/index.html` shows training loss curves for four seeded runs (varying
depth and learning rate on the demo text), a greedy continuation from each
model, and the math of the forward and backward passes. It checks the training
path, not language modeling quality: the text repeats and there is no held-out
split.

Regenerate it with:

```powershell
python reports/build_report.py
```

## Tests

```powershell
pytest
```

The suite checks tokenizer round-trip and validation, causal masking (changing
future tokens does not change earlier logits), cross-entropy against a manual
calculation, analytic gradients against finite differences, Adam's first step,
batching, training loss decrease and determinism, generation, checkpoint
round-trip and validation, and the self-contained report output.

## Limitations

- Character-level tokenizer only, one demo text.
- No dropout, weight tying, or learning-rate schedule.
- NumPy float64 on CPU, meant for small models and tests rather than
  large-scale training.

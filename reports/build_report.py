"""Build the self-contained TinyTransformer training report.

Run from the repo root after installing the package:

    python reports/build_report.py

The output is deterministic for the fixed seeds, has no external assets, and is
written to ``docs/index.html``.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import math
from pathlib import Path

import numpy as np

from tinytransformer import CharTokenizer, ModelConfig, generate, train

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"

TEXT = (
    "the tiny transformer reads a short text and learns to predict the next character. "
    "it has no prebuilt attention layers, only matrix multiplies and softmax. "
) * 3
STEPS = 200
BATCH_SIZE = 8
SEED = 0
CHART_COLORS = ("#1f6f8b", "#d17a22", "#4f7d46", "#8a5fa8")


@dataclass(frozen=True)
class RunSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    context_length: int
    lr: float


@dataclass(frozen=True)
class RunResult:
    spec: RunSpec
    parameters: int
    losses: tuple[float, ...]
    sample: str


RUNS = (
    RunSpec("1 layer, d=16", 1, 16, 4, 32, 24, 3e-3),
    RunSpec("2 layers, d=32", 2, 32, 4, 64, 24, 3e-3),
    RunSpec("4 layers, d=32", 4, 32, 4, 64, 24, 3e-3),
    RunSpec("2 layers, d=32, lr=1e-2", 2, 32, 4, 64, 24, 1e-2),
)


def run_training(spec: RunSpec, tokenizer: CharTokenizer, text: str) -> RunResult:
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=spec.context_length,
        d_model=spec.d_model,
        n_heads=spec.n_heads,
        n_layers=spec.n_layers,
        d_ff=spec.d_ff,
    )
    params, losses = train(
        tokenizer,
        text,
        config,
        steps=STEPS,
        batch_size=BATCH_SIZE,
        lr=spec.lr,
        seed=SEED,
    )
    sample = generate(params, config, tokenizer, "the tiny ", max_new_tokens=60)
    return RunResult(
        spec=spec,
        parameters=sum(param.size for param in params.values()),
        losses=tuple(losses),
        sample=sample,
    )


def _line_chart(series, colors, *, aria_label: str) -> str:
    if not series:
        raise ValueError("chart needs at least one series")
    if len(series) != len(colors):
        raise ValueError("every chart series needs a color")
    length = len(series[0][1])
    if length < 2:
        raise ValueError("chart series need at least two points")
    for _, values in series:
        if len(values) != length:
            raise ValueError("chart series must share the same length")
    values = [float(value) for _, run in series for value in run]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("chart data must be finite")
    width, height = 760, 320
    left, right, top, bottom = 62, 18, 16, 34
    plot_width = width - left - right
    plot_height = height - top - bottom
    y_min, y_max = min(values), max(values)
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 0.05
    y_min -= margin
    y_max += margin

    def x_coord(index):
        return left + plot_width * index / (length - 1)

    def y_coord(value):
        return top + plot_height * (1 - (value - y_min) / (y_max - y_min))

    labels = ", ".join(name for name, _ in series)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(aria_label)}: {html.escape(labels)}">'
    ]
    for tick in range(5):
        value = y_min + (y_max - y_min) * tick / 4
        y = y_coord(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" stroke="#e4e4e4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{value:.2f}</text>'
        )
    for tick in range(5):
        index = round((length - 1) * tick / 4)
        x = x_coord(index)
        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" '
            f'class="axis-label">{index}</text>'
        )
    for (_, run), color in zip(series, colors, strict=True):
        points = " ".join(
            f"{x_coord(index):.1f},{y_coord(float(value)):.1f}"
            for index, value in enumerate(run)
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{points}"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _legend(series, colors) -> str:
    items = "".join(
        f'<li><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(name)}</li>"
        for (name, _), color in zip(series, colors, strict=True)
    )
    return f'<ul class="legend">{items}</ul>'


def _runs_table(results) -> str:
    rows = []
    for result in results:
        spec = result.spec
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(spec.name)}</th>'
            f"<td>{spec.n_layers}</td>"
            f"<td>{spec.d_model}</td>"
            f"<td>{result.parameters}</td>"
            f"<td>{result.losses[0]:.3f}</td>"
            f"<td>{np.mean(result.losses[-20:]):.3f}</td>"
            f"<td>{min(result.losses):.3f}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>run</th><th>layers</th><th>d_model</th>"
        "<th>parameters</th><th>first loss</th><th>last-20 mean</th>"
        "<th>min loss</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _samples(results) -> str:
    parts = []
    for result in results:
        parts.append(
            f"<h3>{html.escape(result.spec.name)}</h3>"
            f'<pre class="sample">{html.escape(result.sample)}</pre>'
        )
    return "\n".join(parts)


CSS = """
:root {
  color-scheme: light;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #ffffff;
  color: #111111;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5;
}
main { max-width: 860px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { margin: 0 0 12px; font-size: 26px; line-height: 1.25; }
h2 { margin: 32px 0 8px; font-size: 19px; }
h3 { margin: 22px 0 6px; font-size: 16px; }
p { max-width: 76ch; }
.caption { color: #555555; font-size: 13px; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
.formula-block, .sample {
  margin: 10px 0;
  padding: 8px 10px;
  background: #f4f4f4;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 6px 8px;
  border-bottom: 1px solid #d0d0d0;
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
thead th { font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 14px 0 6px; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: #555555; font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 16px; margin: 6px 0 0; padding: 0; list-style: none; font-size: 13px; }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #d0d0d0; font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 20px; }
  h1 { font-size: 22px; }
}
"""


def build_report(output_path: Path) -> None:
    tokenizer = CharTokenizer.from_text(TEXT)
    results = [run_training(spec, tokenizer, TEXT) for spec in RUNS]
    series = [(result.spec.name, result.losses) for result in results]
    chart = _line_chart(series, CHART_COLORS, aria_label="training loss by step")
    legend = _legend(series, CHART_COLORS)
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TinyTransformer training report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<h1>Training loss curves for a small transformer</h1>
<p>Four seeded training runs of the NumPy transformer in this repo on a fixed
repeated text, plus the math of the forward and backward passes. The runs check
that the training loop, manual backpropagation, and Adam optimizer work; they
are not a measure of language modeling quality.</p>
</header>

<section>
<h2>Setup</h2>
<p>The text is the same short passage used in <code>examples/demo.py</code>,
repeated three times ({tokenizer.vocab_size}-character vocabulary). Each run
trains a fresh model for {STEPS} Adam steps with batch size {BATCH_SIZE} and
seed {SEED}. Every step samples random contiguous windows of
<code>context_length</code> tokens and records the mean cross-entropy loss on
the batch before the update. After training, each model generates a greedy
60-character continuation from the prompt <code>the tiny </code>.</p>
<p>The text repeats, so low training loss mostly means the model fit the
passage. There is no held-out split in this report.</p>
{_runs_table(results)}
</section>

<section>
<h2>Loss curves</h2>
<div class="chart">
{chart}
</div>
{legend}
<p class="caption">Training loss before each Adam step (lower is better). Runs
differ in depth and learning rate; all other settings are shared.</p>
</section>

<section>
<h2>Greedy continuations</h2>
{_samples(results)}
</section>

<section>
<h2>Math</h2>
<p>A sequence of token ids passes through token and position embeddings, then
<code>n_layers</code> blocks of pre-norm causal self-attention and a ReLU MLP,
a final layer norm, and a linear output head:</p>
<div class="formula-block">x[t] = tok_emb[token[t]] + pos_emb[t]

for each layer:
  h = LayerNorm1(x)
  x = x + Attention(h)
  m = LayerNorm2(x)
  x = x + ReLU(m W1) W2

logits = LayerNorm_f(x) W_head</div>
<p>Layer norm normalizes over the model dimension with <code>eps = 1e-5</code>
and learnable gain and bias:</p>
<div class="formula-block">h_hat = (x - mean(x)) / sqrt(var(x) + eps)
h = gamma * h_hat + beta

dx = inv_std * (dh*gamma - mean(dh*gamma) - h_hat * mean(dh*gamma*h_hat))
dgamma = sum(dh * h_hat)
dbeta = sum(dh)</div>
<p>Self-attention projects the normalized input to queries, keys, and values
for each head, with <code>d_head = d_model / n_heads</code>. The mask matrix
<code>M</code> is <code>-1e9</code> above the diagonal, so position <code>i</code>
only attends to positions <code>j &lt;= i</code>:</p>
<div class="formula-block">Q = h Wq,  K = h Wk,  V = h Wv
S = Q K^T / sqrt(d_head) + M
P = softmax(S)          (row-wise)
C = P V
out = concat_heads(C) Wo

dP = dC V^T,  dV = P^T dC
dS = P * (dP - sum(dP * P, axis=-1))
dQ = dS K / sqrt(d_head),  dK = dS^T Q / sqrt(d_head)
dh = dQ Wq^T + dK Wk^T + dV Wv^T
dWq = h^T dQ,  dWk = h^T dK,  dWv = h^T dV,  dWo = C^T dC</div>
<p>The MLP block is a single ReLU hidden layer. Residual connections pass the
incoming gradient straight through:</p>
<div class="formula-block">u = ReLU(m W1)
x = x + u W2

du = dx W2^T,  dW2 = u^T dx
dpre = du * 1[u > 0],  dm = dpre W1^T,  dW1 = m^T dpre</div>
<p>The output head gives one logit per vocabulary entry at each position. For a
batch of <code>B</code> sequences of length <code>T</code>, the loss is the mean
next-token log loss and its gradient is the scaled softmax minus the one-hot
target:</p>
<div class="formula-block">log_probs = logits - logsumexp(logits)
L = -(1 / (B T)) * sum log_probs[b, t, target[b, t]]
dlogits = (softmax(logits) - one_hot(target)) / (B T)</div>
<p>Token embedding gradients are accumulated at every position where a token
appears; position embedding gradients are summed over the batch. Adam keeps
first and second moment estimates with bias correction:</p>
<div class="formula-block">m_t = b1 * m_(t-1) + (1 - b1) * g_t
v_t = b2 * v_(t-1) + (1 - b2) * g_t^2
m_hat = m_t / (1 - b1^t),  v_hat = v_t / (1 - b2^t)
theta_t = theta_(t-1) - lr * m_hat / (sqrt(v_hat) + eps)</div>
<p><code>tests/test_model.py</code> checks every parameter gradient against
centered finite differences with <code>eps = 1e-6</code> and tolerance
<code>1e-6 * (1 + |gradient|)</code>:</p>
<div class="formula-block">dL/dtheta_i ~= (L(theta + eps*e_i) - L(theta - eps*e_i)) / (2 * eps)</div>
</section>

<section>
<h2>Limitations</h2>
<p>Small character-level model, one repeated demo text, training loss only.
No dropout, weight tying, learning-rate schedule, or held-out evaluation. The
report is a check of the implementation and optimization path, not evidence
about model quality.</p>
</section>

<footer>
<p>Generated by <code>reports/build_report.py</code> with seed {SEED}; no external assets.</p>
</footer>
</main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(document)


if __name__ == "__main__":
    build_report(DEFAULT_OUTPUT)
    print(f"wrote {DEFAULT_OUTPUT}")

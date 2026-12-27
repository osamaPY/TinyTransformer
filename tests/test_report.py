from pathlib import Path
import re

import numpy as np
import pytest

from reports.build_report import (
    CHART_COLORS,
    RUNS,
    STEPS,
    TEXT,
    _line_chart,
    build_report,
    run_training,
)
from tinytransformer import CharTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_line_chart_validation():
    with pytest.raises(ValueError, match="at least one"):
        _line_chart([], (), aria_label="loss")
    with pytest.raises(ValueError, match="color"):
        _line_chart([("a", [1.0, 2.0])], (), aria_label="loss")
    with pytest.raises(ValueError, match="two points"):
        _line_chart([("a", [1.0])], CHART_COLORS[:1], aria_label="loss")
    with pytest.raises(ValueError, match="same length"):
        _line_chart(
            [("a", [1.0, 2.0]), ("b", [1.0, 2.0, 3.0])],
            CHART_COLORS[:2],
            aria_label="loss",
        )
    with pytest.raises(ValueError, match="finite"):
        _line_chart(
            [("a", [1.0, float("nan")])], CHART_COLORS[:1], aria_label="loss"
        )


def test_run_training_records_losses_and_sample():
    tokenizer = CharTokenizer.from_text(TEXT)
    result = run_training(RUNS[0], tokenizer, TEXT)

    assert len(result.losses) == STEPS
    assert all(np.isfinite(loss) and loss > 0 for loss in result.losses)
    assert result.parameters > 0
    assert result.sample.startswith("the tiny ")
    assert len(result.sample) == len("the tiny ") + 60


def _formula_blocks(text):
    return re.findall(
        r'<div class="formula-block">(.*?)</div>', text, re.DOTALL
    )


def test_build_report_writes_self_contained_report(generated_report):
    assert generated_report.startswith("<!doctype html>")
    assert "Training loss curves for a small transformer" in generated_report
    assert generated_report.count("<polyline ") == len(RUNS)
    for spec in RUNS:
        assert spec.name in generated_report
    assert (
        "dlogits = (softmax(logits) - one_hot(target)) / (B T)"
        in generated_report
    )
    assert "centered finite differences" in generated_report
    assert len(_formula_blocks(generated_report)) >= 6
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in generated_report
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", generated_report, re.IGNORECASE
    ) is None


def test_committed_report_matches_structure(generated_report):
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")

    assert committed.startswith("<!doctype html>")
    assert committed.count("<polyline ") == len(RUNS)
    for spec in RUNS:
        assert spec.name in committed
    assert _formula_blocks(committed) == _formula_blocks(generated_report)

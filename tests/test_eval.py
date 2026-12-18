"""Tests for the offline evaluation harness (scripts/eval.py)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from app.audio import TARGET_SR
from scripts.eval import (
    compute_ece,
    evaluate_directory,
    normalize_age_bracket,
    normalize_gender,
    normalize_language,
)


def test_label_normalizers_and_ece():
    assert normalize_gender("masculine") == "male"
    assert normalize_gender("F") == "female"
    assert normalize_age_bracket("twenties") == "18-30"
    assert normalize_age_bracket("38") == "31-45"
    assert normalize_age_bracket("sixties") == "60+"
    assert normalize_language("en-US") == "en"

    ece, bins = compute_ece([0.9, 0.9, 0.6], [True, True, False], n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 2


def test_eval_harness_runs_on_manifest(tmp_path: Path):
    has_real = os.path.isfile("samples/male_clean.wav") and os.path.isfile("samples/female_clean.wav")
    if has_real:
        shutil.copy("samples/male_clean.wav", tmp_path / "m.wav")
        shutil.copy("samples/female_clean.wav", tmp_path / "f.wav")
    else:
        silence = np.zeros(TARGET_SR, dtype=np.float32)
        sf.write(tmp_path / "m.wav", silence, TARGET_SR, format="WAV", subtype="PCM_16")
        sf.write(tmp_path / "f.wav", silence, TARGET_SR, format="WAV", subtype="PCM_16")

    manifest = tmp_path / "labels.csv"
    manifest.write_text(
        """path,gender,age_bracket,language
m.wav,male,31-45,en
f.wav,female,31-45,en
""",
        encoding="utf-8",
    )

    summary = evaluate_directory(tmp_path, manifest_path=manifest)
    assert summary["clips"] == 2
    assert summary["latency_ms"]["p50"] >= 0
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"]
    if has_real:
        assert summary["audio_quality"]["good"] == 2
        assert summary["attributes"]["gender"]["acc_overall"] == 1.0
        assert summary["attributes"]["language"]["acc_overall"] == 1.0
    else:
        assert summary["audio_quality"]["insufficient"] == 2

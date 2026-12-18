"""Offline evaluation harness for Caller Attribute Inference.

Runs the in-RAM audio pipeline (load_audio -> analyze_and_prepare -> Predictor.predict)
over a folder of labeled clips and prints:
- Per-attribute accuracy (overall & non-abstained coverage)
- Confidence calibration (Expected Calibration Error + per-bin reliability table)
- Warm latency percentiles (mean, p50, p95, max in ms)

Supported inputs inside --data-dir:
1. A manifest file: labels.csv, manifest.csv, or Common Voice validated.tsv
   Columns: path/file/filename, plus any subset of gender, age/age_bracket, language/locale.
2. Folder/filename fallback (e.g. male_clean.wav, female_clean.wav) when no CSV/TSV exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.audio import AudioDecodeError, analyze_and_prepare, load_audio
from app.inference import MAX_INFERENCE_SECONDS, Predictor

AUDIO_EXTS = {".wav", ".mp3", ".webm", ".ogg", ".flac", ".m4a"}

_GENDER_MAP = {
    "m": "male",
    "male": "male",
    "masculine": "male",
    "man": "male",
    "f": "female",
    "female": "female",
    "feminine": "female",
    "woman": "female",
}

_CV_AGE_MAP = {
    "teens": "18-30",
    "twenties": "18-30",
    "thirties": "31-45",
    "fourties": "46-60",
    "forties": "46-60",
    "fifties": "46-60",
    "sixties": "60+",
    "seventies": "60+",
    "eighties": "60+",
    "nineties": "60+",
}


def normalize_gender(val: str | None) -> str | None:
    if not val:
        return None
    return _GENDER_MAP.get(val.strip().lower())


def normalize_age_bracket(val: str | None) -> str | None:
    if not val:
        return None
    clean = val.strip().lower()
    if clean in {"18-30", "31-45", "46-60", "60+"}:
        return clean
    if clean in _CV_AGE_MAP:
        return _CV_AGE_MAP[clean]
    try:
        age = float(clean)
    except ValueError:
        return None
    if age < 15:
        return None
    if age <= 30:
        return "18-30"
    if age <= 45:
        return "31-45"
    if age <= 60:
        return "46-60"
    return "60+"


def normalize_language(val: str | None) -> str | None:
    if not val:
        return None
    clean = val.strip().lower().replace("_", "-")
    if not clean or clean in {"unknown", "other"}:
        return None
    return clean.split("-")[0]


def compute_ece(
    confidences: list[float], correct_flags: list[bool], n_bins: int = 5
) -> tuple[float, list[dict]]:
    """Compute Expected Calibration Error across non-abstained predictions."""
    total = len(confidences)
    if total == 0:
        return 0.0, []

    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray(correct_flags, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins_out: list[dict] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(confs[mask]))
        emp_acc = float(np.mean(accs[mask]))
        ece += (count / total) * abs(emp_acc - avg_conf)
        bins_out.append(
            {
                "range": f"{lo:.1f}-{hi:.1f}",
                "count": count,
                "avg_conf": round(avg_conf, 3),
                "acc": round(emp_acc, 3),
            }
        )
    return round(ece, 4), bins_out


def discover_labeled_clips(
    data_dir: Path, manifest_path: Path | None = None, limit: int | None = None
) -> list[dict]:
    """Load evaluation items from manifest CSV/TSV or infer labels from filenames."""
    items: list[dict] = []

    if manifest_path is None:
        for candidate in ("labels.csv", "manifest.csv", "validated.tsv", "test.tsv"):
            p = data_dir / candidate
            if p.is_file():
                manifest_path = p
                break

    if manifest_path is not None and manifest_path.is_file():
        delim = chr(9) if manifest_path.suffix.lower() == ".tsv" else ","
        with manifest_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            for row in reader:
                rel = (row.get("path") or row.get("file") or row.get("filename") or "").strip()
                if not rel:
                    continue
                clip = data_dir / rel
                if not clip.is_file() and (data_dir / "clips" / rel).is_file():
                    clip = data_dir / "clips" / rel
                if not clip.is_file():
                    continue
                items.append(
                    {
                        "path": clip,
                        "gender": normalize_gender(row.get("gender")),
                        "age_bracket": normalize_age_bracket(
                            row.get("age_bracket") or row.get("age")
                        ),
                        "language": normalize_language(
                            row.get("language") or row.get("locale")
                        ),
                    }
                )
                if limit and len(items) >= limit:
                    break
        return items

    for clip in sorted(data_dir.rglob("*")):
        if not clip.is_file() or clip.suffix.lower() not in AUDIO_EXTS:
            continue
        stem = clip.stem.lower()
        gender = None
        if stem.startswith("female") or "_female" in stem:
            gender = "female"
        elif stem.startswith("male") or "_male" in stem:
            gender = "male"
        items.append(
            {
                "path": clip,
                "gender": gender,
                "age_bracket": None,
                "language": None,
            }
        )
        if limit and len(items) >= limit:
            break
    return items


def evaluate_directory(
    data_dir: Path,
    manifest_path: Path | None = None,
    limit: int | None = None,
    predictor: Predictor | None = None,
) -> dict:
    clips = discover_labeled_clips(data_dir, manifest_path=manifest_path, limit=limit)
    if not clips:
        raise FileNotFoundError(f"No audio clips found under {data_dir}")

    owns_predictor = predictor is None
    if predictor is None:
        predictor = Predictor()

    # Warm up pipeline once on the first valid clip so latency stats reflect warm runtime.
    for item in clips:
        try:
            w0, sr0 = load_audio(item["path"].read_bytes())
            q0, sw0, _ = analyze_and_prepare(w0, sr0, max_speech_seconds=MAX_INFERENCE_SECONDS)
            if q0 != "insufficient":
                predictor.predict(sw0, sr0, quality=q0)
            break
        except Exception:
            continue

    latencies_ms: list[float] = []
    quality_counts = {"good": 0, "degraded": 0, "insufficient": 0}
    stats = {
        attr: {"total": 0, "correct_all": 0, "predicted": 0, "correct_pred": 0, "confs": [], "flags": []}
        for attr in ("gender", "age_bracket", "language")
    }

    try:
        for item in clips:
            raw = item["path"].read_bytes()
            t0 = time.perf_counter()
            try:
                wave, sr = load_audio(raw)
                quality, speech_wave, _ = analyze_and_prepare(
                    wave, sr, max_speech_seconds=MAX_INFERENCE_SECONDS
                )
                if quality == "insufficient":
                    preds = None
                else:
                    preds = predictor.predict(speech_wave, sr, quality=quality)
            except AudioDecodeError:
                quality = "insufficient"
                preds = None
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)
            quality_counts[quality] = quality_counts.get(quality, 0) + 1

            for attr in ("gender", "age_bracket", "language"):
                truth = item.get(attr)
                if not truth:
                    continue
                st = stats[attr]
                st["total"] += 1
                pred_val = preds[attr].prediction if preds else "unknown"
                pred_conf = preds[attr].confidence if preds else 0.0
                is_correct = pred_val == truth
                if is_correct:
                    st["correct_all"] += 1
                if pred_val != "unknown":
                    st["predicted"] += 1
                    if is_correct:
                        st["correct_pred"] += 1
                    st["confs"].append(pred_conf)
                    st["flags"].append(is_correct)
    finally:
        if owns_predictor:
            predictor.close()

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    summary: dict = {
        "clips": len(clips),
        "audio_quality": quality_counts,
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 1),
            "p50": round(float(np.percentile(lat_arr, 50)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
            "max": round(float(np.max(lat_arr)), 1),
        },
        "attributes": {},
    }

    for attr, st in stats.items():
        if st["total"] == 0:
            continue
        ece, bins = compute_ece(st["confs"], st["flags"])
        summary["attributes"][attr] = {
            "labeled": st["total"],
            "coverage": round(st["predicted"] / st["total"], 3),
            "acc_overall": round(st["correct_all"] / st["total"], 3),
            "acc_predicted": round(st["correct_pred"] / st["predicted"], 3) if st["predicted"] else 0.0,
            "ece": ece,
            "calibration_bins": bins,
        }

    return summary


def _print_report(summary: dict) -> None:
    print(f"Evaluated clips: {summary['clips']}")
    print(f"Audio quality:   {summary['audio_quality']}")
    lat = summary["latency_ms"]
    print(
        f"Latency (ms):    mean={lat['mean']}  p50={lat['p50']}  p95={lat['p95']}  max={lat['max']}"
    )
    if not summary["attributes"]:
        print("No ground-truth attribute labels found (ran quality + latency pass).")
        return

    for attr, m in summary["attributes"].items():
        print()
        print(
            f"[{attr}] labeled={m['labeled']} | coverage={m['coverage']*100:.1f}% | "
            f"acc_overall={m['acc_overall']*100:.1f}% | acc_predicted={m['acc_predicted']*100:.1f}% | "
            f"ECE={m['ece']:.4f}"
        )
        for b in m["calibration_bins"]:
            print(
                f"  conf {b['range']}: n={b['count']:3d} | avg_conf={b['avg_conf']:.3f} | emp_acc={b['acc']:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Caller Attribute Inference on labeled clips.")
    parser.add_argument("--data-dir", type=Path, default=Path("samples"), help="Directory containing audio clips")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional CSV/TSV label manifest")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of clips to evaluate")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    args = parser.parse_args()

    summary = evaluate_directory(args.data_dir, manifest_path=args.manifest, limit=args.limit)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_report(summary)


if __name__ == "__main__":
    main()

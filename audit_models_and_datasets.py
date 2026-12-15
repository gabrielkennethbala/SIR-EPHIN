"""
audit_models_and_datasets.py
Standalone diagnostic & security/integrity checker for the IoT HAR pipeline:
  1. Dataset Audit:
    Discovers public & private dataset folders/files/sheets
    Checks row counts, exact duplicates, missing/NaN feature counts, negative/extreme values
    Summarizes raw activity labels, true motion classes (incl. Motorized_Car_Suspected & Stationary_Error),
    and effort zones
  2. Model & Pipeline Readiness Audit:
    Verifies Ensemble_A_ML (4 models) & Ensemble_B_DL (4 PyTorch architectures) can fit, predict valid
    probability distributions (no NaNs/Infs, rows sum to ~1.0), and return predictions cleanly
    Tests small/extreme splits safely without crashing
  3. Optional Fernet Data-at-Rest & SHA-256 Integrity Check:
    Demonstrates optional Fernet symmetric encryption/decryption (AES-128-CBC + HMAC-SHA256)
    using a key from an environment variable (or an ephemeral session key if none is set)
    and SHA-256 file integrity digests without modifying your model training scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ensemble_dl_model import DLActivityEnsemble
from ensemble_ml_model import (
    FEATURE_COLUMNS,
    MLActivityEnsemble,
    load_strava_dataset,
    run_behavioral_and_telemetry_analysis,
)
from evaluate_ensembles import split_dataset_controlled


def _sha256_bytes(data: bytes) -> str:
    """Compute a hexadecimal SHA-256 digest for payload/file integrity verification."""
    return hashlib.sha256(data).hexdigest()


def audit_dataset(dataset_choice: str, deduplicate: bool = False) -> Dict:
    """Inspect dataset loading, missing/non-finite features, speed/distance bounds, and anomalies."""
    print(f"\n==========================================================")
    print(f"DATASET AUDIT: {dataset_choice.upper()} (deduplicate={deduplicate})")
    print(f"==========================================================")

    # Load raw/standardized rows and run behavioral + telemetry anomaly analysis
    df, meta = load_strava_dataset(dataset_choice=dataset_choice, deduplicate=deduplicate)
    analyzed = run_behavioral_and_telemetry_analysis(df, n_clusters=4)

    print(f"Folder: {meta['folder']}")
    print(f"Files ({len(meta['files'])}): {meta['files']}")
    print(f"Per-file raw row counts: {meta['per_file_rows']}")
    print(f"Total rows loaded: {len(df)} | Exact duplicates flagged: {meta['duplicates_flagged']}")

    # Count missing or non-finite values across each standardized feature column
    present_cols = [c for c in FEATURE_COLUMNS if c in analyzed.columns]
    missing_counts = {
        c: int(pd.to_numeric(analyzed[c], errors="coerce").isna().sum())
        for c in present_cols
    }
    print("Missing / non-finite counts in features:", missing_counts)

    # Check speed and distance distributions as well as high-speed / zero-movement rows
    spd = pd.to_numeric(analyzed["speed_kmh"], errors="coerce")
    dist = pd.to_numeric(analyzed["distance_km"], errors="coerce")
    print(
        f"Speed (km/h): min={spd.min():.2f}, median={spd.median():.2f}, max={spd.max():.2f} | "
        f"Speed > 45 km/h count: {int((spd > 45.0).sum())}"
    )
    print(
        f"Distance (km): min={dist.min():.2f}, median={dist.median():.2f}, max={dist.max():.2f} | "
        f"Zero-distance rows: {int((dist <= 0.001).sum())}"
    )

    # Summarize activity labels, inferred physical motion classes, and overall anomaly rate
    print("Raw activity type counts:", analyzed["raw_activity_type"].value_counts().to_dict())
    print("True motion class counts:", analyzed["true_motion_class"].value_counts().to_dict())
    print(
        f"Flagged anomalies/errors: {int(analyzed['is_anomaly_or_error'].sum())} / {len(analyzed)} "
        f"({100.0 * analyzed['is_anomaly_or_error'].mean():.1f}%)"
    )

    return {"df": df, "analyzed": analyzed, "meta": meta}


def audit_models(dataset_choice: str, test_size: float = 0.25, random_state: int = 42) -> None:
    """Verify that both ML and DL ensembles train and output finite, normalized probability rows."""
    print(f"\n==========================================================")
    print(f"MODEL AUDIT: {dataset_choice.upper()} (test_size={test_size})")
    print(f"==========================================================")

    df, _ = load_strava_dataset(dataset_choice=dataset_choice, deduplicate=False)
    target_col = "raw_activity_type"
    if df[target_col].astype(str).nunique() < 2 or len(df) < 4:
        print(f"[WARN] Insufficient distinct classes or rows in '{dataset_choice}' to run model check.")
        return

    X_tr, X_te, y_tr, y_te = split_dataset_controlled(
        df, target_col=target_col, test_size=test_size, random_state=random_state
    )
    print(f"Split sizes -> train={len(X_tr)}, test={len(X_te)}, train_classes={y_tr.nunique()}, test_classes={y_te.nunique()}")

    # Check Ensemble A (Machine Learning) outputs for finiteness and unit row probability sums
    ml = MLActivityEnsemble(random_state=random_state, n_estimators=50)
    ml.fit(X_tr, y_tr)
    ml_proba = ml.predict_proba(X_te)
    ml_preds = ml.predict(X_te)
    ml_row_sums = np.sum(ml_proba, axis=1)
    ml_ok = bool(np.all(np.isfinite(ml_proba)) and np.allclose(ml_row_sums, 1.0, atol=1e-4))
    print(
        f"Ensemble_A_ML ({len(ml.models)} models): ok={ml_ok} | "
        f"proba_shape={ml_proba.shape} | preds_count={len(ml_preds)} | "
        f"prob_sum_range=[{ml_row_sums.min():.4f}, {ml_row_sums.max():.4f}]"
    )

    # Check Ensemble B (Deep Learning / PyTorch) outputs for finiteness and unit row probability sums
    dl = DLActivityEnsemble(epochs=20, batch_size=16, lr=1e-3, random_state=random_state)
    dl.fit(X_tr, y_tr)
    dl_proba = dl.predict_proba(X_te)
    dl_preds = dl.predict(X_te)
    dl_row_sums = np.sum(dl_proba, axis=1)
    dl_ok = bool(np.all(np.isfinite(dl_proba)) and np.allclose(dl_row_sums, 1.0, atol=1e-4))
    print(
        f"Ensemble_B_DL ({len(dl.models)} PyTorch nets on {dl.device}): ok={dl_ok} | "
        f"proba_shape={dl_proba.shape} | preds_count={len(dl_preds)} | "
        f"prob_sum_range=[{dl_row_sums.min():.4f}, {dl_row_sums.max():.4f}]"
    )


def check_fernet_roundtrip(sample_df: pd.DataFrame) -> None:
    """Optional check for Fernet authenticated encryption/decryption & SHA-256 digest."""
    print(f"\n==========================================================")
    print("OPTIONAL SECURITY CHECK: FERNET & SHA-256 DIGEST")
    print("==========================================================")
    try:
        from cryptography.fernet import Fernet
    except ImportError:
        print("[SKIP] 'cryptography' is not installed. Install with: pip install cryptography")
        return

    # Prefer a key from STRAVA_FERNET_KEY; otherwise use a temporary in-memory key for testing
    env_key = os.environ.get("STRAVA_FERNET_KEY", "").strip()
    if env_key:
        key_bytes = env_key.encode("utf-8")
        key_source = "env:STRAVA_FERNET_KEY"
    else:
        key_bytes = Fernet.generate_key()
        key_source = "ephemeral_in_memory_test_key"

    f = Fernet(key_bytes)
    payload_bytes = sample_df.head(5).to_csv(index=False).encode("utf-8")
    digest_before = _sha256_bytes(payload_bytes)
    # Encrypt and decrypt payload in memory, then verify SHA-256 digest matches
    token = f.encrypt(payload_bytes)
    decrypted_bytes = f.decrypt(token)
    digest_after = _sha256_bytes(decrypted_bytes)

    print(f"Key source: {key_source}")
    print(f"SHA-256 match after Fernet encrypt/decrypt: {digest_before == digest_after} ({digest_before[:16]}...)")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset audit, train/test split size, deduplication, and Fernet check."""
    parser = argparse.ArgumentParser(description="Audit IoT HAR datasets, ML/DL ensembles, and optional Fernet check.")
    parser.add_argument("--dataset", choices=["public", "private", "both"], default="both")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--deduplicate", action="store_true", default=False)
    parser.add_argument("--check-fernet", action="store_true", default=False, help="Run an in-memory Fernet encrypt/decrypt + SHA-256 roundtrip check")
    return parser.parse_args()


def main() -> None:
    """Run dataset and model audits across requested datasets, plus optional Fernet verification."""
    args = parse_args()
    targets = ["public", "private"] if args.dataset == "both" else [args.dataset]
    last_analyzed: Optional[pd.DataFrame] = None

    for ds in targets:
        res = audit_dataset(ds, deduplicate=args.deduplicate)
        last_analyzed = res["analyzed"]
        audit_models(ds, test_size=args.test_size, random_state=args.random_state)

    if args.check_fernet and last_analyzed is not None:
        check_fernet_roundtrip(last_analyzed)


if __name__ == "__main__":
    main()
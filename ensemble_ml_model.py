"""
ensemble_ml_model.py
Ensemble Model A: Combines 4 Machine Learning models into a unified ensemble
for Strava / IoT Human Activity Recognition (HAR) telemetry, with proper
dataset preprocessing, dataset loading (public or combined private/named folder),
and telemetry analytics.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

# Standardized 9-feature kinematic schema consumed by both ML and DL ensembles
FEATURE_COLUMNS: List[str] = [
    "distance_km",
    "moving_time_min",
    "speed_kmh",
    "max_speed_kmh",
    "elevation_gain_m",
    "pace_min_per_km",
    "vertical_rate_m_per_hr",
    "elev_per_km",
    "elapsed_to_moving_ratio",
]

# Candidate folder names checked automatically when loading 'public' or 'private' data
DEFAULT_PUBLIC_DIRS: List[str] = ["Public dataset", "public_folder", "Public"]
DEFAULT_PRIVATE_DIRS: List[str] = ["Private dataset", "private_folder", "Private"]


def resolve_dataset_folder(choice: str, custom_dir: Optional[str] = None) -> str:
    """Resolve folder path for 'public' or 'private' (case-insensitive fallback included)."""
    if custom_dir and os.path.isdir(custom_dir):
        return custom_dir
    norm = choice.strip().lower()
    candidates = DEFAULT_PUBLIC_DIRS if norm in {"public", "pub"} else DEFAULT_PRIVATE_DIRS
    for c in candidates:
        if os.path.isdir(c):
            return c
    # Fall back to scanning local directories for a partial match
    target_key = "public" if norm in {"public", "pub"} else "private"
    for entry in sorted(os.listdir(".")):
        if os.path.isdir(entry) and target_key in entry.lower():
            return entry
    raise FileNotFoundError(f"Could not find folder for '{choice}'. Tried: {candidates}")


def list_excel_files(folder_path: str) -> List[str]:
    """Return sorted .xlsx, .xls, and .csv files in a folder while skipping Excel temp lock files."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    files = sorted(
        f for f in glob.glob(os.path.join(folder_path, "*"))
        if f.lower().endswith((".xlsx", ".xls", ".csv")) and not os.path.basename(f).startswith("~$")
    )
    if not files:
        raise FileNotFoundError(f"No Excel/CSV files found in '{folder_path}'")
    return files


def parse_pace_to_min_per_km(val) -> float:
    """Convert Strava pace strings like '4:15' (min:sec/km) or numeric values to float min/km."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else np.nan
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "-", "n/a", "inf"}:
        return np.nan
    # Parse 'MM:SS' pace strings into decimal minutes per kilometer
    if ":" in s:
        parts = s.split(":")
        try:
            mins = float(parts[0])
            secs = float(parts[1]) if len(parts) > 1 else 0.0
            total = mins + secs / 60.0
            return total if total > 0 else np.nan
        except ValueError:
            return np.nan
    try:
        v = float(s)
        return v if np.isfinite(v) and v > 0 else np.nan
    except ValueError:
        return np.nan


def normalize_activity_label(label: str) -> str:
    """Standardize whitespace and casing variants of Strava activity labels."""
    cleaned = " ".join(str(label).strip().split())
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        return "Unknown"
    mapping = {
        "run": "Run",
        "walk": "Walk",
        "walking": "Walk",
        "ride": "Ride",
        "virtual ride": "Virtual Ride",
        "virtualride": "Virtual Ride",
        "workout": "Workout",
        "hike": "Hike",
        "tennis": "Tennis",
    }
    return mapping.get(cleaned.lower(), cleaned)


def standardize_strava_dataframe(df: pd.DataFrame, dataset_label: str = "dataset") -> pd.DataFrame:
    """
    Normalize either the Public Strava schema (meters, seconds, m/s) or the
    Named/Private Strava schema (km, min, km/h) into a unified analytical schema
    with proper unit conversions, non-negative bounds, and derived kinematic ratios.
    """
    out = df.copy()
    out["dataset_source"] = dataset_label

    # Parse activity timestamps across public and private date column conventions
    if "start_date_local" in out.columns:
        dt = pd.to_datetime(out["start_date_local"], errors="coerce")
    elif "start_date" in out.columns:
        dt = pd.to_datetime(out["start_date"], errors="coerce")
    elif "Date" in out.columns:
        dt = pd.to_datetime(out["Date"], errors="coerce")
    else:
        dt = pd.Series(pd.NaT, index=out.index)
    out["timestamp"] = dt

    # Normalize raw activity labels (e.g., 'Walking' -> 'Walk', 'VirtualRide' -> 'Virtual Ride')
    if "Activity type" in out.columns:
        raw_type = out["Activity type"].astype(str)
    elif "sport_type" in out.columns:
        raw_type = out["sport_type"].astype(str)
    elif "type" in out.columns:
        raw_type = out["type"].astype(str)
    else:
        raw_type = pd.Series(["Unknown"] * len(out), index=out.index)
    out["raw_activity_type"] = raw_type.apply(normalize_activity_label)

    # Distance (km): convert meters to kilometers when using public API exports
    if "Distance (km)" in out.columns:
        dist_km = pd.to_numeric(out["Distance (km)"], errors="coerce")
    elif "distance" in out.columns:
        dist_km = pd.to_numeric(out["distance"], errors="coerce") / 1000.0
    else:
        dist_km = pd.Series(0.0, index=out.index)
    out["distance_km"] = np.where(np.isfinite(dist_km) & (dist_km >= 0.0), dist_km, np.nan)

    # Moving time (min): convert seconds to minutes when using public API exports
    if "Moving time (min)" in out.columns:
        mov_min = pd.to_numeric(out["Moving time (min)"], errors="coerce")
    elif "moving_time" in out.columns:
        mov_min = pd.to_numeric(out["moving_time"], errors="coerce") / 60.0
    else:
        mov_min = pd.Series(0.0, index=out.index)
    out["moving_time_min"] = np.where(np.isfinite(mov_min) & (mov_min >= 0.0), mov_min, np.nan)

    # Elapsed time (min) & ratio (clamped to >= 1.0 to flag long stationary pauses)
    if "elapsed_time" in out.columns:
        el_min = pd.to_numeric(out["elapsed_time"], errors="coerce") / 60.0
        el_min = np.where(np.isfinite(el_min) & (el_min >= 0.0), el_min, out["moving_time_min"])
    else:
        el_min = out["moving_time_min"].copy()
    out["elapsed_time_min"] = el_min
    out["elapsed_to_moving_ratio"] = np.where(
        out["moving_time_min"] > 0.0,
        np.maximum(1.0, out["elapsed_time_min"] / out["moving_time_min"]),
        1.0,
    )

    # Elevation gain (m)
    if "Elevation gain (m)" in out.columns:
        elev_m = pd.to_numeric(out["Elevation gain (m)"], errors="coerce")
    elif "total_elevation_gain" in out.columns:
        elev_m = pd.to_numeric(out["total_elevation_gain"], errors="coerce")
    else:
        elev_m = pd.Series(0.0, index=out.index)
    out["elevation_gain_m"] = np.where(np.isfinite(elev_m) & (elev_m >= 0.0), elev_m, np.nan)

    # Speed (km/h): convert m/s * 3.6 and backfill missing speeds from distance / time
    if "Speed (km/h)" in out.columns:
        speed_kmh = pd.to_numeric(out["Speed (km/h)"], errors="coerce")
    elif "average_speed" in out.columns:
        speed_kmh = pd.to_numeric(out["average_speed"], errors="coerce") * 3.6
    else:
        speed_kmh = pd.Series(np.nan, index=out.index)
    speed_kmh = pd.Series(np.where(np.isfinite(speed_kmh) & (speed_kmh >= 0.0), speed_kmh, np.nan), index=out.index)

    derived_speed = np.where(
        (out["distance_km"] > 0.0) & (out["moving_time_min"] > 0.0),
        out["distance_km"] / (out["moving_time_min"] / 60.0),
        np.where(out["moving_time_min"] > 0.0, 0.0, np.nan),
    )
    out["speed_kmh"] = speed_kmh.fillna(pd.Series(derived_speed, index=out.index))

    # Max speed (km/h): enforce max_speed >= average speed
    if "max_speed" in out.columns:
        max_spd = pd.to_numeric(out["max_speed"], errors="coerce") * 3.6
        max_spd = pd.Series(np.where(np.isfinite(max_spd) & (max_spd >= 0.0), max_spd, np.nan), index=out.index)
    else:
        max_spd = out["speed_kmh"].copy()
    out["max_speed_kmh"] = np.maximum(max_spd.fillna(out["speed_kmh"]), out["speed_kmh"].fillna(0.0))

    # Pace (min/km): parse string pace or derive moving_time_min / distance_km
    if "Pace (min/km)" in out.columns:
        parsed_pace = out["Pace (min/km)"].apply(parse_pace_to_min_per_km)
    else:
        parsed_pace = pd.Series(np.nan, index=out.index)

    derived_pace = np.where(
        (out["distance_km"] > 0.01) & (out["moving_time_min"] > 0.0),
        out["moving_time_min"] / out["distance_km"],
        np.nan,
    )
    pace_combined = pd.Series(parsed_pace, index=out.index).fillna(pd.Series(derived_pace, index=out.index))
    out["pace_min_per_km"] = np.where(np.isfinite(pace_combined) & (pace_combined > 0.0), pace_combined, np.nan)

    # Derived climbing metrics: vertical ascent rate (m/hr) and gradient density (m/km)
    hours = np.where(out["moving_time_min"] > 0.0, out["moving_time_min"] / 60.0, np.nan)
    out["vertical_rate_m_per_hr"] = np.where(
        np.isfinite(hours) & (hours > 0.0),
        out["elevation_gain_m"].fillna(0.0) / hours,
        0.0,
    )
    out["elev_per_km"] = np.where(
        out["distance_km"] > 0.05,
        out["elevation_gain_m"].fillna(0.0) / out["distance_km"],
        0.0,
    )
    return out


def _read_all_sheets_from_file(filepath: str) -> pd.DataFrame:
    """Read CSV or every non-empty worksheet in an Excel workbook into one DataFrame."""
    if filepath.lower().endswith(".csv"):
        return pd.read_csv(filepath)
    xls = pd.ExcelFile(filepath)
    sheet_frames = []
    for sheet in xls.sheet_names:
        sdf = pd.read_excel(filepath, sheet_name=sheet)
        if not sdf.empty:
            sdf["source_sheet"] = sheet
            sheet_frames.append(sdf)
    if not sheet_frames:
        return pd.DataFrame()
    return pd.concat(sheet_frames, ignore_index=True)


def load_strava_dataset(
    dataset_choice: str = "public",
    custom_folder: Optional[str] = None,
    deduplicate: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Dataset loader handled by the ensemble models:
      - dataset_choice='public': loads all files/sheets from Public dataset/
      - dataset_choice='private': loads and combines all named files/sheets from Private dataset/
      - deduplicate=False by default so 100% of rows from every file flow through unless explicitly enabled.
    Returns (standardized_df, summary_meta).
    """
    folder = resolve_dataset_folder(dataset_choice, custom_folder)
    files = list_excel_files(folder)
    norm_choice = dataset_choice.strip().lower()
    is_private = norm_choice in {"private", "priv", "named"}

    frames: List[pd.DataFrame] = []
    per_file_counts: Dict[str, int] = {}
    for fp in files:
        raw_df = _read_all_sheets_from_file(fp)
        base = os.path.basename(fp)
        per_file_counts[base] = len(raw_df)
        if raw_df.empty:
            continue
        std_df = standardize_strava_dataframe(raw_df, dataset_label="Private_Combined" if is_private else "Public")
        std_df["source_file"] = base
        # Tag each private file with its participant name for provenance tracking
        if is_private:
            lower_b = base.lower()
            for candidate in ["damikah", "kirsten", "ian", "gabriel", "jheirom"]:
                if candidate in lower_b:
                    std_df["participant"] = candidate.capitalize()
                    break
            else:
                std_df["participant"] = os.path.splitext(base)[0]
        frames.append(std_df)

    combined = pd.concat(frames, ignore_index=True)

    # Flag exact duplicate rows across overlapping participant exports
    dup_cols = [
        c for c in ["raw_activity_type", "Date", "distance_km", "moving_time_min", "elevation_gain_m", "speed_kmh"]
        if c in combined.columns
    ]
    combined["is_exact_duplicate_entry"] = combined.duplicated(subset=dup_cols, keep="first")
    dup_count = int(combined["is_exact_duplicate_entry"].sum())

    if deduplicate and dup_count > 0:
        final_df = combined[~combined["is_exact_duplicate_entry"]].copy().reset_index(drop=True)
    else:
        final_df = combined.copy().reset_index(drop=True)

    meta = {
        "dataset_choice": "private" if is_private else "public",
        "folder": folder,
        "files": [os.path.basename(f) for f in files],
        "per_file_rows": per_file_counts,
        "raw_rows": len(combined),
        "duplicates_flagged": dup_count,
        "deduplicated": deduplicate,
        "final_rows": len(final_df),
    }
    return final_df, meta


def classify_true_motion_activity(row: pd.Series) -> str:
    """Infer physical motion class to catch car/motorized logs, zero-movement logs, walks, runs, and rides."""
    spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
    dist = float(row["distance_km"]) if pd.notna(row["distance_km"]) else 0.0
    dur = float(row["moving_time_min"]) if pd.notna(row["moving_time_min"]) else 0.0
    raw_t = str(row.get("raw_activity_type", "")).lower()

    # Zero duration or negligible movement indicates GPS/sensor dropout
    if dur <= 0.0 or (dist <= 0.001 and spd <= 0.05):
        return "Stationary_Error"
    # Vehicle speeds (>= 45 km/h overall or >= 22 km/h on a logged walk) indicate motorized spoofing/accidental drive
    if ("walk" in raw_t and spd >= 22.0) or spd >= 45.0:
        return "Motorized_Car_Suspected"
    if "ride" in raw_t or "bike" in raw_t or "cycling" in raw_t:
        if spd >= 45.0:
            return "Motorized_Car_Suspected"
        return "Virtual_Ride" if "virtual" in raw_t else "Cycling"
    if spd < 7.5:
        return "Walking"
    if spd < 22.0:
        return "Running"
    return "Motorized_Car_Suspected"


@dataclass
class MLActivityEnsemble:
    """
    Ensemble Model A combining 4 distinct Machine Learning models:
      1. RandomForestClassifier (median imputation + RobustScaler)
      2. GradientBoostingClassifier (median imputation)
      3. HistGradientBoostingClassifier (native NaN handling)
      4. MLPClassifier (median imputation + StandardScaler)
    """

    random_state: int = 42
    n_estimators: int = 150

    def __post_init__(self) -> None:
        self.label_encoder = LabelEncoder()
        self.classes_: np.ndarray = np.array([])
        self.models: Dict[str, Pipeline] = {}
        # Equal soft-voting weights across the 4 machine learning classifiers
        self.model_weights: Dict[str, float] = {
            "random_forest": 0.25,
            "gradient_boosting": 0.25,
            "hist_gradient_boosting": 0.25,
            "mlp_classifier": 0.25,
        }
        self._build_models()

    def _build_models(self) -> None:
        """Construct preprocessing + estimator pipelines for all 4 ML models."""
        robust_prep = [("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]
        std_prep = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        self.models = {
            "random_forest": Pipeline(
                robust_prep
                + [
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=self.n_estimators,
                            random_state=self.random_state,
                            class_weight="balanced_subsample",
                        ),
                    )
                ]
            ),
            "gradient_boosting": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        GradientBoostingClassifier(
                            n_estimators=self.n_estimators,
                            learning_rate=0.05,
                            max_depth=3,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            ),
            "hist_gradient_boosting": Pipeline(
                [
                    (
                        "clf",
                        HistGradientBoostingClassifier(
                            max_iter=self.n_estimators,
                            learning_rate=0.05,
                            max_depth=4,
                            random_state=self.random_state,
                        ),
                    )
                ]
            ),
            "mlp_classifier": Pipeline(
                std_prep
                + [
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            alpha=1e-3,
                            max_iter=1000,
                            early_stopping=False,
                            random_state=self.random_state,
                        ),
                    )
                ]
            ),
        }

    def load_dataset(self, dataset_choice: str = "public", custom_folder: Optional[str] = None, deduplicate: bool = False) -> Tuple[pd.DataFrame, Dict]:
        """Load and standardize the selected 'public' or 'private' Strava dataset."""
        return load_strava_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract numeric FEATURE_COLUMNS array and replace +/-inf with NaN."""
        cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(X), X, np.nan)

    def fit(self, df: pd.DataFrame, y_labels: pd.Series) -> "MLActivityEnsemble":
        """Fit all 4 ML pipelines on training features and encoded activity labels."""
        X = self._get_features(df)
        y_enc = self.label_encoder.fit_transform(y_labels.astype(str))
        self.classes_ = self.label_encoder.classes_
        for pipe in self.models.values():
            try:
                pipe.fit(X, y_enc)
            except ValueError:
                # Fallback for extreme small splits where a minority class has < 2 samples
                u_vals, u_cnts = np.unique(y_enc, return_counts=True)
                multi_mask = np.isin(y_enc, u_vals[u_cnts >= 2])
                if np.any(multi_mask) and len(np.unique(y_enc[multi_mask])) >= 2:
                    pipe.fit(X[multi_mask], y_enc[multi_mask])
        return self

    def fit_from_dataset(
        self,
        dataset_choice: str = "public",
        target_col: str = "raw_activity_type",
        custom_folder: Optional[str] = None,
        deduplicate: bool = False,
    ) -> Tuple["MLActivityEnsemble", pd.DataFrame, Dict]:
        """Load a dataset by name and fit the ML ensemble directly on its target column."""
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        self.fit(df, df[target_col])
        return self, df, meta

    def predict_proba_per_model(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return aligned class probability matrices for each individual ML model."""
        X = self._get_features(df)
        n_samples, n_classes = len(df), len(self.classes_)
        out: Dict[str, np.ndarray] = {}
        for name, pipe in self.models.items():
            proba = pipe.predict_proba(X)
            clf_classes = pipe.named_steps["clf"].classes_
            aligned = np.zeros((n_samples, n_classes), dtype=np.float64)
            for idx, cls_idx in enumerate(clf_classes):
                aligned[:, int(cls_idx)] = proba[:, idx]
            row_sums = aligned.sum(axis=1, keepdims=True)
            out[name] = np.where(row_sums > 0, aligned / np.maximum(row_sums, 1e-12), 1.0 / n_classes)
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Compute weighted average class probabilities across all 4 ML models."""
        per_model = self.predict_proba_per_model(df)
        total_w = sum(self.model_weights.values())
        agg = np.zeros((len(df), len(self.classes_)), dtype=np.float64)
        for name, proba in per_model.items():
            agg += (self.model_weights.get(name, 1.0) / total_w) * proba
        return agg

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict activity class labels from the highest ensemble probability."""
        return self.label_encoder.inverse_transform(np.argmax(self.predict_proba(df), axis=1))

    def predict_from_dataset(
        self,
        dataset_choice: str = "private",
        custom_folder: Optional[str] = None,
        deduplicate: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict]:
        """Load a dataset and return predicted labels, probability matrix, dataframe, and metadata."""
        df, meta = self.load_dataset(dataset_choice=dataset_choice, custom_folder=custom_folder, deduplicate=deduplicate)
        proba = self.predict_proba(df)
        preds = self.label_encoder.inverse_transform(np.argmax(proba, axis=1))
        return preds, proba, df, meta


def run_behavioral_and_telemetry_analysis(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """Compute activity clusters, anomalies/errors, effort zones, and time-ordered fatigue/efficiency drift."""
    res = standardize_strava_dataframe(df)
    res["true_motion_class"] = res.apply(classify_true_motion_activity, axis=1)
    res["suspected_car_or_motorized"] = res["true_motion_class"] == "Motorized_Car_Suspected"

    # Unsupervised KMeans segmentation & IsolationForest outlier detection on core kinematic features
    cluster_cols = ["distance_km", "moving_time_min", "speed_kmh", "elevation_gain_m"]
    c_mat = res[cluster_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    c_scaled = RobustScaler().fit_transform(c_mat)
    res["activity_cluster"] = KMeans(n_clusters=min(n_clusters, max(2, len(res))), n_init=10, random_state=42).fit_predict(c_scaled)

    res["ml_outlier_flag"] = IsolationForest(contamination=0.12, random_state=42).fit_predict(c_scaled) == -1

    # Combine statistical outliers with domain-specific kinematic rule checks
    reasons: List[List[str]] = [[] for _ in range(len(res))]
    for i, row in res.iterrows():
        pos = res.index.get_loc(i)
        spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
        dist = float(row["distance_km"]) if pd.notna(row["distance_km"]) else 0.0
        dur = float(row["moving_time_min"]) if pd.notna(row["moving_time_min"]) else 0.0
        ratio = float(row["elapsed_to_moving_ratio"]) if pd.notna(row["elapsed_to_moving_ratio"]) else 1.0
        raw_t = str(row["raw_activity_type"]).lower()

        if dur <= 0.0:
            reasons[pos].append("zero_moving_time")
        if dist <= 0.001 and "workout" not in raw_t:
            reasons[pos].append("zero_distance")
        if spd > 45.0:
            reasons[pos].append("extreme_speed_gt_45kmh_car_suspected")
        elif "walk" in raw_t and spd > 18.0:
            reasons[pos].append("high_speed_for_walk_car_or_vehicle")
        elif "run" in raw_t and spd > 28.0:
            reasons[pos].append("high_speed_for_run")
        if ratio > 2.5:
            reasons[pos].append("long_elapsed_pause_ratio")
        if res.loc[i, "ml_outlier_flag"]:
            reasons[pos].append("isolation_forest_outlier")

    res["anomaly_reasons"] = ["; ".join(r) if r else "normal" for r in reasons]
    res["is_anomaly_or_error"] = res["anomaly_reasons"] != "normal"

    # Map speed + vertical climb rate into 5 physiological/telemetry effort zones
    def map_effort_zone(row: pd.Series) -> Tuple[int, str]:
        spd = float(row["speed_kmh"]) if pd.notna(row["speed_kmh"]) else 0.0
        vrate = float(row["vertical_rate_m_per_hr"]) if pd.notna(row["vertical_rate_m_per_hr"]) else 0.0
        effort_idx = spd + 0.015 * max(vrate, 0.0)
        if spd <= 0.1 and vrate < 50:
            return 1, "Zone 1: Recovery / Stationary"
        if effort_idx < 7.0:
            return 2, "Zone 2: Light / Aerobic Base"
        if effort_idx < 13.0:
            return 3, "Zone 3: Moderate / Tempo"
        if effort_idx < 22.0:
            return 4, "Zone 4: Vigorous / Threshold"
        return 5, "Zone 5: Peak / High-Speed or Motorized"

    zones = res.apply(map_effort_zone, axis=1)
    res["effort_zone"] = [z[0] for z in zones]
    res["effort_zone_label"] = [z[1] for z in zones]

    # Chronological sorting to measure longitudinal efficiency & fatigue drift
    res_sorted = res.sort_values("timestamp", na_position="last").copy()
    elev_factor = 1.0 + res_sorted["elevation_gain_m"].fillna(0.0) / np.maximum(res_sorted["distance_km"].fillna(0.5), 0.5)
    res_sorted["efficiency_index"] = res_sorted["speed_kmh"].fillna(0.0) / elev_factor
    res_sorted["rolling_speed_kmh"] = res_sorted["speed_kmh"].rolling(window=5, min_periods=1).mean()
    res_sorted["rolling_efficiency"] = res_sorted["efficiency_index"].rolling(window=5, min_periods=1).mean()

    valid_eff = res_sorted["efficiency_index"].dropna()
    if len(valid_eff) >= 2:
        slope, _ = np.polyfit(np.arange(len(valid_eff), dtype=np.float64), valid_eff.to_numpy(dtype=np.float64), 1)
    else:
        slope = 0.0
    res_sorted["efficiency_drift_slope_per_session"] = float(slope)

    half = max(1, len(res_sorted) // 2)
    first_half_eff = res_sorted["efficiency_index"].iloc[:half].mean()
    second_half_eff = res_sorted["efficiency_index"].iloc[half:].mean()
    res_sorted["fatigue_drift_pct"] = (
        ((second_half_eff - first_half_eff) / max(abs(first_half_eff), 1e-6)) * 100.0
        if pd.notna(first_half_eff) and pd.notna(second_half_eff)
        else 0.0
    )
    return res_sorted.reindex(res.index)
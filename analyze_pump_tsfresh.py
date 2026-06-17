#!/usr/bin/env python3
"""Analyze pump current data with tsfresh features and visualize trends over time.

Usage:
    python analyze_pump_tsfresh.py "G:/My Drive/Pump_data/2026.06 - Animal1"
    python analyze_pump_tsfresh.py

If the input path is a directory, the script picks the first CSV file in that folder.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram
from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute


DEFAULT_INPUT_PATH = "G:/My Drive/Pump_data/2026.06 - Animal1"
DEFAULT_START_TIME = "2026-06-08 14:00:00"
DEFAULT_END_TIME = "ALL"
DEFAULT_OUTPUT_DIR: str | None = None
DEFAULT_SHOW_PLOTS = True
DEFAULT_SHOW_PROGRESS = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract tsfresh features from Actual current and plot feature trends."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Path to CSV file or a directory containing CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory to write cleaned data, extracted features, and figures. "
            "If omitted, uses the input CSV file directory."
        ),
    )
    parser.add_argument(
        "--start-time",
        type=str,
        default=DEFAULT_START_TIME,
        help=(
            "Inclusive start timestamp (for example: 2026-06-01 12:00:00). "
            "Use ALL/NONE/empty to disable."
        ),
    )
    parser.add_argument(
        "--end-time",
        type=str,
        default=DEFAULT_END_TIME,
        help=(
            "Inclusive end timestamp (for example: 2026-06-02 00:00:00). "
            "Use ALL/NONE/empty to disable."
        ),
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open matplotlib figures interactively.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Do not print progress updates during processing.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=300,
        help="Window size in number of samples for feature extraction.",
    )
    parser.add_argument(
        "--window-step",
        type=int,
        default=60,
        help="Step size in number of samples between windows.",
    )
    # Ignore extra args injected by launchers like Spyder's %runfile.
    args, _unknown = parser.parse_known_args()
    return args


def resolve_csv_path(input_path: Path) -> Path:
    if input_path.is_file():
        return input_path

    if input_path.is_dir():
        csv_files = sorted(input_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in directory: {input_path}")
        return csv_files[0]

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _find_column(candidates: Iterable[str], keywords: list[str]) -> str | None:
    for col in candidates:
        normalized = col.strip().lower()
        if all(k in normalized for k in keywords):
            return col
    return None


def _parse_optional_timestamp(value: str | None, label: str) -> pd.Timestamp | None:
    if value is None:
        return None

    normalized = str(value).strip().lower()
    if normalized in {"", "all", "none", "na", "nan", "null"}:
        return None

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(
            f"Could not parse {label}: {value!r}. Use a valid datetime or ALL/NONE."
        )
    return parsed


def _align_timestamp_to_series_timezone(
    ts: pd.Timestamp | None, series: pd.Series
) -> pd.Timestamp | None:
    if ts is None:
        return None

    series_tz = series.dt.tz
    ts_tz = ts.tzinfo

    if series_tz is not None:
        if ts_tz is None:
            return ts.tz_localize(series_tz)
        return ts.tz_convert(series_tz)

    if ts_tz is not None:
        # If data is timezone-naive, compare using naive wall-clock timestamps.
        return ts.tz_localize(None)

    return ts


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=None, engine="python")
    if df.shape[1] < 3:
        raise ValueError("CSV must contain at least datetime, imei, and current columns.")

    # First column is datetime according to data description.
    datetime_col = df.columns[0]
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
    df = df.dropna(subset=[datetime_col]).copy()

    imei_col = _find_column(df.columns, ["imei"])
    actual_col = _find_column(df.columns, ["actual", "current"])
    displayed_col = _find_column(df.columns, ["display", "current"])

    # Fallback to the first numeric columns after datetime if labels differ.
    if actual_col is None:
        numeric_cols = [
            c
            for c in df.columns
            if c != datetime_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        if not numeric_cols:
            raise ValueError("Could not identify a numeric Actual current column.")
        actual_col = numeric_cols[0]

    if displayed_col is None:
        numeric_cols = [
            c
            for c in df.columns
            if c not in {datetime_col, actual_col} and pd.api.types.is_numeric_dtype(df[c])
        ]
        displayed_col = numeric_cols[0] if numeric_cols else None

    keep_cols = [datetime_col, actual_col]
    if displayed_col is not None:
        keep_cols.append(displayed_col)

    cleaned = df[keep_cols].copy()
    cleaned = cleaned.rename(columns={datetime_col: "datetime", actual_col: "actual_mA"})
    if displayed_col is not None:
        cleaned = cleaned.rename(columns={displayed_col: "displayed_mA"})

    cleaned["actual_mA"] = pd.to_numeric(cleaned["actual_mA"], errors="coerce")
    if "displayed_mA" in cleaned.columns:
        cleaned["displayed_mA"] = pd.to_numeric(cleaned["displayed_mA"], errors="coerce")

    cleaned = cleaned.dropna(subset=["actual_mA"]).sort_values("datetime").reset_index(drop=True)

    if len(cleaned) < 20:
        raise ValueError("Not enough valid rows after cleaning to extract useful features.")

    return cleaned


def apply_time_range(
    cleaned: pd.DataFrame, start_time_raw: str | None, end_time_raw: str | None
) -> pd.DataFrame:
    start_time = _parse_optional_timestamp(start_time_raw, "--start-time")
    end_time = _parse_optional_timestamp(end_time_raw, "--end-time")

    datetime_series = cleaned["datetime"]
    start_time = _align_timestamp_to_series_timezone(start_time, datetime_series)
    end_time = _align_timestamp_to_series_timezone(end_time, datetime_series)

    if start_time is not None and end_time is not None and start_time > end_time:
        raise ValueError("--start-time must be earlier than or equal to --end-time.")

    filtered = cleaned
    if start_time is not None:
        filtered = filtered[filtered["datetime"] >= start_time]
    if end_time is not None:
        filtered = filtered[filtered["datetime"] <= end_time]

    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No rows remain after applying the selected time range.")

    return filtered


def build_windowed_long_df(
    cleaned: pd.DataFrame, window_size: int, window_step: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if window_size < 10:
        raise ValueError("window-size should be at least 10 samples.")
    if window_step < 1:
        raise ValueError("window-step should be at least 1 sample.")
    if len(cleaned) < window_size:
        raise ValueError(
            f"Data length ({len(cleaned)}) is smaller than window-size ({window_size})."
        )

    windows = []
    metadata = []

    window_id = 0
    for start in range(0, len(cleaned) - window_size + 1, window_step):
        end = start + window_size
        chunk = cleaned.iloc[start:end].copy()
        chunk["window_id"] = window_id
        chunk["time_idx"] = range(len(chunk))

        windows.append(chunk[["window_id", "time_idx", "actual_mA"]])
        metadata.append(
            {
                "window_id": window_id,
                "window_start": cleaned.iloc[start]["datetime"],
                "window_end": cleaned.iloc[end - 1]["datetime"],
                "samples": window_size,
            }
        )
        window_id += 1

    long_df = pd.concat(windows, ignore_index=True)
    metadata_df = pd.DataFrame(metadata)
    return long_df, metadata_df


def extract_window_features(long_df: pd.DataFrame, show_progress: bool = True) -> pd.DataFrame:
    fc_params = EfficientFCParameters()
    # Some datasets trigger unstable histogram binning inside this calculator.
    # Removing it avoids "Too many bins for data range" failures.
    fc_params.pop("binned_entropy", None)

    tsfresh_df = long_df.copy()
    tsfresh_df["actual_mA"] = pd.to_numeric(tsfresh_df["actual_mA"], errors="coerce")
    tsfresh_df = tsfresh_df[np.isfinite(tsfresh_df["actual_mA"])].copy()

    # Normalize each window to reduce precision issues when values have huge offsets.
    by_window = tsfresh_df.groupby("window_id")["actual_mA"]
    tsfresh_df["actual_mA"] = tsfresh_df["actual_mA"] - by_window.transform("median")
    window_std = by_window.transform("std")
    scale_mask = np.isfinite(window_std) & (window_std > 0)
    tsfresh_df.loc[scale_mask, "actual_mA"] = (
        tsfresh_df.loc[scale_mask, "actual_mA"] / window_std[scale_mask]
    )

    window_ids = tsfresh_df["window_id"].drop_duplicates().to_numpy()
    if len(window_ids) == 0:
        raise ValueError("No valid windows available for tsfresh feature extraction.")

    n_chunks = min(10, len(window_ids))
    id_chunks = np.array_split(window_ids, n_chunks)
    feature_parts: list[pd.DataFrame] = []

    if show_progress:
        print(f"[Progress] tsfresh extraction started: 0% ({len(window_ids)} windows)")

    for idx, id_chunk in enumerate(id_chunks, start=1):
        chunk_df = tsfresh_df[tsfresh_df["window_id"].isin(id_chunk)]
        chunk_features = extract_features(
            chunk_df,
            column_id="window_id",
            column_sort="time_idx",
            column_value="actual_mA",
            default_fc_parameters=fc_params,
            disable_progressbar=True,
            n_jobs=0,
        )

        impute(chunk_features)
        chunk_features = chunk_features.reset_index().rename(columns={"index": "window_id"})
        feature_parts.append(chunk_features)

        if show_progress:
            percent = int(round((idx / n_chunks) * 100))
            print(f"[Progress] tsfresh extraction: {percent}% ({idx}/{n_chunks} chunks)")

    features = pd.concat(feature_parts, ignore_index=True)
    features = features.sort_values("window_id").reset_index(drop=True)
    return features


def select_health_features(features_df: pd.DataFrame) -> list[str]:
    priority = [
        "actual_mA__mean",
        "actual_mA__standard_deviation",
        "actual_mA__abs_energy",
        "actual_mA__mean_abs_change",
        "actual_mA__kurtosis",
        "actual_mA__skewness",
        "actual_mA__autocorrelation__lag_1",
        "actual_mA__autocorrelation__lag_2",
        "actual_mA__maximum",
        "actual_mA__minimum",
    ]

    selected = [f for f in priority if f in features_df.columns]
    if len(selected) < 5:
        fallback = [c for c in features_df.columns if c.startswith("actual_mA__")]
        selected.extend([c for c in fallback if c not in selected][: 5 - len(selected)])

    return selected[:8]


def plot_results(
    cleaned: pd.DataFrame,
    summary_df: pd.DataFrame,
    selected_features: list[str],
    output_dir: Path,
    show_plots: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Combined view requested: signal on top, spectrogram below.
    fig0, (ax0_top, ax0_bottom) = plt.subplots(
        2,
        1,
        figsize=(14, 7),
        gridspec_kw={"height_ratios": [1.2, 1.8]},
    )

    plot_signal = pd.to_numeric(cleaned["actual_mA"], errors="coerce").to_numpy(dtype=float)
    finite_signal = np.isfinite(plot_signal)
    if finite_signal.any():
        plot_signal = np.where(finite_signal, plot_signal, np.nanmedian(plot_signal[finite_signal]))
    else:
        plot_signal = np.zeros(len(cleaned), dtype=float)

    # Estimate sample rate from datetime spacing; fallback to 1 Hz for irregular/missing timing.
    dt_seconds = cleaned["datetime"].diff().dt.total_seconds().dropna()
    dt_seconds = dt_seconds[dt_seconds > 0]
    fs = float(1.0 / dt_seconds.median()) if not dt_seconds.empty else 1.0

    rel_time_sec = (
        (cleaned["datetime"] - cleaned["datetime"].iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    )
    ax0_top.plot(rel_time_sec, plot_signal, color="tab:blue", linewidth=1)
    ax0_top.set_title("Actual Current and Spectrogram")
    ax0_top.set_ylabel("Current (mA)")
    ax0_top.grid(alpha=0.2)

    nperseg = max(16, min(256, len(plot_signal) // 8 if len(plot_signal) >= 64 else len(plot_signal)))
    if nperseg < 8:
        nperseg = min(len(plot_signal), 8)
    noverlap = max(0, nperseg // 2)

    if len(plot_signal) >= 8:
        f, t, sxx = spectrogram(plot_signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
        pcm = ax0_bottom.pcolormesh(
            t,
            f,
            10 * np.log10(sxx + 1e-12),
            shading="gouraud",
            cmap="viridis",
        )
        fig0.colorbar(pcm, ax=ax0_bottom, label="Power/Frequency (dB/Hz)")
    else:
        ax0_bottom.text(0.5, 0.5, "Not enough samples for spectrogram", ha="center", va="center")

    ax0_bottom.set_xlabel("Time from start (s)")
    ax0_bottom.set_ylabel("Frequency (Hz)")
    ax0_bottom.grid(alpha=0.2)
    fig0.tight_layout()
    fig0.savefig(output_dir / "00_signal_and_spectrogram.png", dpi=150)

    fig1, ax1 = plt.subplots(figsize=(14, 4))
    ax1.plot(cleaned["datetime"], cleaned["actual_mA"], label="Actual current (mA)", linewidth=1)
    if "displayed_mA" in cleaned.columns:
        ax1.plot(
            cleaned["datetime"],
            cleaned["displayed_mA"],
            label="Displayed current (mA)",
            linewidth=1,
            alpha=0.8,
        )
    ax1.set_title("Pump Current Over Time")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Current (mA)")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(output_dir / "01_current_signal.png", dpi=150)

    if not selected_features:
        if show_plots:
            plt.show()
        else:
            plt.close(fig0)
            plt.close(fig1)
        return

    fig, axes = plt.subplots(len(selected_features), 1, figsize=(14, 3 * len(selected_features)), sharex=True)
    if len(selected_features) == 1:
        axes = [axes]

    for ax, feature in zip(axes, selected_features):
        ax.plot(summary_df["window_end"], summary_df[feature], linewidth=1.4)
        ax.set_ylabel(feature.replace("actual_mA__", ""))
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Time")
    fig.suptitle("tsfresh Features for Actual Current (Windowed)", y=0.995)
    fig.tight_layout()
    fig.savefig(output_dir / "02_health_features_over_time.png", dpi=150)

    if show_plots:
        plt.show()
    else:
        plt.close(fig0)
        plt.close(fig1)
        plt.close(fig)

#%%
def main() -> None:
    args = parse_args()
    show_progress = DEFAULT_SHOW_PROGRESS and not args.no_progress

    input_path = Path(args.input_path)

    if show_progress:
        print("[Progress] 10% - Resolving input and loading data")
    csv_path = resolve_csv_path(input_path)
    output_dir = Path(args.output_dir) if args.output_dir else csv_path.parent
    cleaned = load_and_clean_data(csv_path)

    if show_progress:
        print("[Progress] 20% - Applying timestamp range filter")
    cleaned = apply_time_range(
        cleaned=cleaned,
        start_time_raw=args.start_time,
        end_time_raw=args.end_time,
    )

    if show_progress:
        print("[Progress] 30% - Building rolling windows")
    long_df, metadata_df = build_windowed_long_df(
        cleaned=cleaned,
        window_size=args.window_size,
        window_step=args.window_step,
    )

    if show_progress:
        print("[Progress] 40% - Extracting tsfresh features")
    features = extract_window_features(long_df, show_progress=show_progress)

    if show_progress:
        print("[Progress] 85% - Merging features and selecting metrics")
    summary_df = metadata_df.merge(features, on="window_id", how="left")
    selected_features = select_health_features(summary_df)

    output_dir.mkdir(parents=True, exist_ok=True)

    if show_progress:
        print("[Progress] 90% - Saving CSV outputs")
    cleaned.to_csv(output_dir / "cleaned_pump_data.csv", index=False)
    summary_df.to_csv(output_dir / "window_features_tsfresh.csv", index=False)

    if show_progress:
        print("[Progress] 95% - Generating figures")
    plot_results(
        cleaned=cleaned,
        summary_df=summary_df,
        selected_features=selected_features,
        output_dir=output_dir,
        show_plots=(DEFAULT_SHOW_PLOTS and not args.no_show),
    )

    recommendations = [
        "mean: baseline load drift (higher mean can indicate increased mechanical resistance).",
        "standard_deviation: current stability; rising variability may indicate wear or flow instability.",
        "abs_energy: total signal power per window; sustained increase can indicate higher pump effort.",
        "mean_abs_change: short-term fluctuation intensity; spikes may indicate intermittent mechanical issues.",
        "kurtosis/skewness: distribution shape changes; may reveal abnormal transients or asymmetric events.",
        "autocorrelation (lag 1/2): periodic behavior consistency; drop can indicate loss of rhythmic operation.",
    ]
    (output_dir / "feature_recommendations.txt").write_text("\n".join(recommendations), encoding="utf-8")

    if show_progress:
        print("[Progress] 100% - Done")

    print(f"Input CSV used: {csv_path}")
    print(f"Rows after cleaning: {len(cleaned)}")
    print(f"Windows analyzed: {len(metadata_df)}")
    print(f"Selected features plotted: {selected_features}")
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

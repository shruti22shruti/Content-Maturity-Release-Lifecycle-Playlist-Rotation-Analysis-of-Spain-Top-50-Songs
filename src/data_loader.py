"""Data ingestion, validation, and normalization for Atlantic Spain Top 50."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "date",
    "position",
    "song",
    "artist",
    "popularity",
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit",
    "album_cover_url",
]


@dataclass
class ValidationReport:
    """Summary of dataset validation and normalization checks."""

    raw_rows: int
    validated_rows: int
    duplicate_snapshots_removed: int
    unique_dates: int
    calendar_span_days: int
    missing_dates: list[str]
    non_50_dates: dict[str, int]
    raw_unique_tracks: int
    canonical_unique_tracks: int
    zero_popularity_rows: int
    min_date: str
    max_date: str


def normalize_text(value: str) -> str:
    """Fold diacritics, collapse whitespace, and lowercase for canonical track matching."""
    if not isinstance(value, str):
        value = "" if pd.isna(value) else str(value)
    decomposed = unicodedata.normalize("NFKD", value.strip())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    collapsed = re.sub(r"\s+", " ", stripped).strip().lower()
    return collapsed


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.upper().isin({"TRUE", "1", "YES"})


def load_and_validate_data(
    source: Union[str, Path, IO[bytes]]
) -> tuple[pd.DataFrame, ValidationReport]:
    """Load, validate, deduplicate, and normalize the Spain Top 50 dataset."""
    df_raw = pd.read_csv(source)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    raw_rows = len(df_raw)
    df = df_raw.copy()

    # Parse dates cleanly (dataset uses DD-MM-YYYY)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    if df["date"].isna().any():
        fallback = pd.to_datetime(df_raw.loc[df["date"].isna(), "date"], dayfirst=True)
        df.loc[df["date"].isna(), "date"] = fallback

    df["position"] = pd.to_numeric(df["position"], errors="coerce").astype(int)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0).astype(int)
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce").fillna(0).astype(int)
    df["total_tracks"] = pd.to_numeric(df["total_tracks"], errors="coerce").fillna(1).astype(int)
    df["album_type"] = df["album_type"].astype(str).str.strip().str.lower()
    df["is_explicit"] = _coerce_bool(df["is_explicit"])
    df["song_raw"] = df["song"].astype(str).str.strip()
    df["artist_raw"] = df["artist"].astype(str).str.strip()

    raw_unique_tracks = int(
        (df["song_raw"] + "|||" + df["artist_raw"]).nunique()
    )

    # Deduplicate same-day double snapshots (e.g., 01-03-2025) keeping latest snapshot
    df = df.sort_values(["date", "position"], kind="mergesort")
    deduped = df.drop_duplicates(subset=["date", "position"], keep="last").copy()
    duplicate_snapshots_removed = raw_rows - len(deduped)

    # Normalize song & artist naming
    deduped["song_norm"] = deduped["song_raw"].map(normalize_text)
    deduped["artist_norm"] = deduped["artist_raw"].map(normalize_text)
    deduped["track_key"] = deduped["song_norm"] + "|||" + deduped["artist_norm"]

    # Pick canonical display titles (most frequent spelling, tie-broken by latest)
    display_song = (
        deduped.groupby("track_key")["song_raw"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("song")
    )
    display_artist = (
        deduped.groupby("track_key")["artist_raw"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("artist")
    )
    deduped = deduped.drop(columns=["song", "artist"]).merge(
        display_song, on="track_key", how="left"
    ).merge(display_artist, on="track_key", how="left")

    deduped["duration_sec"] = deduped["duration_ms"] / 1000.0
    deduped["popularity_clean"] = deduped["popularity"].where(deduped["popularity"] > 0, np.nan)

    # Date completeness checks
    min_date = deduped["date"].min()
    max_date = deduped["date"].max()
    full_range = pd.date_range(min_date, max_date, freq="D")
    present_dates = set(deduped["date"].unique())
    missing_dates = [d.strftime("%Y-%m-%d") for d in full_range if d not in present_dates]

    counts_per_day = deduped.groupby("date").size()
    non_50 = {
        d.strftime("%Y-%m-%d"): int(cnt)
        for d, cnt in counts_per_day[counts_per_day != 50].items()
    }

    # Assign chart appearance index & first appearance date per song
    deduped = deduped.sort_values(["track_key", "date", "position"]).reset_index(drop=True)
    first_dates = deduped.groupby("track_key")["date"].transform("min")
    deduped["entry_date"] = first_dates
    deduped["days_since_entry"] = (deduped["date"] - deduped["entry_date"]).dt.days + 1
    deduped["appearance_num"] = deduped.groupby("track_key").cumcount() + 1

    report = ValidationReport(
        raw_rows=raw_rows,
        validated_rows=len(deduped),
        duplicate_snapshots_removed=duplicate_snapshots_removed,
        unique_dates=int(deduped["date"].nunique()),
        calendar_span_days=len(full_range),
        missing_dates=missing_dates,
        non_50_dates=non_50,
        raw_unique_tracks=raw_unique_tracks,
        canonical_unique_tracks=int(deduped["track_key"].nunique()),
        zero_popularity_rows=int((deduped["popularity"] == 0).sum()),
        min_date=min_date.strftime("%Y-%m-%d"),
        max_date=max_date.strftime("%Y-%m-%d"),
    )

    deduped = deduped.sort_values(["date", "position"]).reset_index(drop=True)
    return deduped, report

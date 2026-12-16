"""Song lifecycle construction and daily lifecycle stage classification."""

from __future__ import annotations

import numpy as np
import pandas as pd

STAGE_ORDER = [
    "New Entry",
    "Growth Phase",
    "Peak Phase",
    "Mature Phase",
    "Decline Phase",
]


def classify_lifecycle_stages(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each song-day observation into one of five lifecycle stages.

    Stage rules (evaluated in order):
      1. New Entry: within first 7 calendar days of chart entry.
      2. Peak Phase: rank <= 10 (Top 10 stability).
      3. Growth Phase: rank improved >= 1.5 spots vs. prior 3-appearance average.
      4. Decline Phase: rank dropped >= 1.5 spots vs. prior 3-appearance average.
      5. Mature Phase: stable mid-rank (positions 11-50 with |delta| < 1.5).
    """
    out = df.sort_values(["track_key", "date"]).copy()

    # Prior 3-appearance rolling average position (shifted so current row isn't leaked)
    prev_pos_avg = (
        out.groupby("track_key")["position"]
        .transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
    )
    out["prev_3d_avg_position"] = prev_pos_avg
    out["rank_delta_3d"] = out["position"] - out["prev_3d_avg_position"]

    conditions = [
        out["days_since_entry"] <= 7,
        out["position"] <= 10,
        out["rank_delta_3d"] <= -1.5,
        out["rank_delta_3d"] >= 1.5,
    ]
    choices = [
        "New Entry",
        "Peak Phase",
        "Growth Phase",
        "Decline Phase",
    ]
    out["lifecycle_stage"] = np.select(conditions, choices, default="Mature Phase")
    out["lifecycle_stage"] = pd.Categorical(
        out["lifecycle_stage"], categories=STAGE_ORDER, ordered=True
    )
    return out.sort_values(["date", "position"]).reset_index(drop=True)


def build_song_lifecycles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily rows into one lifecycle summary record per canonical track."""
    min_date = df["date"].min()
    max_date = df["date"].max()

    # Map each chart date to sequential index for detecting genuine exits/re-entries
    sorted_dates = sorted(pd.Timestamp(d) for d in df["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}

    records = []
    for track_key, grp in df.groupby("track_key", sort=False):
        g = grp.sort_values("date")
        entry_row = g.iloc[0]
        exit_row = g.iloc[-1]

        peak_pos = int(g["position"].min())
        peak_row = g.loc[g["position"] == peak_pos].iloc[0]

        valid_pop = g.dropna(subset=["popularity_clean"])
        if len(valid_pop) > 0:
            peak_pop = int(valid_pop["popularity_clean"].max())
            peak_pop_date = valid_pop.loc[valid_pop["popularity_clean"] == peak_pop, "date"].iloc[0]
            avg_pop = float(valid_pop["popularity_clean"].mean())
            pop_lag_days = int((peak_pop_date - peak_row["date"]).days)
        else:
            peak_pop = 0
            peak_pop_date = pd.NaT
            avg_pop = np.nan
            pop_lag_days = np.nan

        # Re-entries & consecutive-day rank volatility
        idxs = g["date"].map(lambda d: date_to_idx[pd.Timestamp(d)]).to_numpy()
        pos_arr = g["position"].to_numpy()
        re_entries = 0
        abs_shifts = []
        for i in range(1, len(idxs)):
            if idxs[i] - idxs[i - 1] > 1:
                re_entries += 1
            else:
                abs_shifts.append(abs(int(pos_arr[i]) - int(pos_arr[i - 1])))

        records.append(
            {
                "track_key": track_key,
                "song": entry_row["song"],
                "artist": entry_row["artist"],
                "entry_date": entry_row["date"],
                "exit_date": exit_row["date"],
                "total_days_on_playlist": int(len(g)),
                "calendar_span_days": int((exit_row["date"] - entry_row["date"]).days + 1),
                "re_entries": int(re_entries),
                "entry_position": int(entry_row["position"]),
                "peak_position": peak_pos,
                "peak_date": peak_row["date"],
                "time_to_peak_days": int((peak_row["date"] - entry_row["date"]).days),
                "avg_position": float(g["position"].mean()),
                "avg_popularity": avg_pop,
                "peak_popularity": peak_pop,
                "peak_popularity_date": peak_pop_date,
                "popularity_lag_days": pop_lag_days,
                "duration_sec": float(g["duration_sec"].mean()),
                "album_type": g["album_type"].mode().iloc[0],
                "total_tracks": int(round(g["total_tracks"].mean())),
                "is_explicit": bool(g["is_explicit"].mean() >= 0.5),
                "album_cover_url": exit_row["album_cover_url"],
                "left_truncated": bool(entry_row["date"] == min_date),
                "right_censored": bool(exit_row["date"] == max_date),
                "rank_volatility": float(np.mean(abs_shifts)) if abs_shifts else 0.0,
            }
        )

    lifecycles = pd.DataFrame(records)
    lifecycles["is_complete_lifecycle"] = ~(
        lifecycles["left_truncated"] | lifecycles["right_censored"]
    )
    return lifecycles.sort_values(
        ["total_days_on_playlist", "peak_position"], ascending=[False, True]
    ).reset_index(drop=True)

"""Rotation, churn, attribute comparisons, survival curves, and KPI calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def compute_daily_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Compute day-over-day entries, exits, brand-new vs re-entries, churn %, and rank shift."""
    by_date = {
        pd.Timestamp(d): g.drop_duplicates("track_key")
        .set_index("track_key")["position"]
        .to_dict()
        for d, g in df.groupby("date", sort=True)
    }
    dates = sorted(by_date.keys())
    if len(dates) < 2:
        return pd.DataFrame()

    seen_ever = set(by_date[dates[0]].keys())

    records = []
    for i in range(1, len(dates)):
        prev_d = dates[i - 1]
        cur_d = dates[i]
        prev_map = by_date[prev_d]
        cur_map = by_date[cur_d]

        prev_keys = set(prev_map.keys())
        cur_keys = set(cur_map.keys())
        entered = cur_keys - prev_keys
        exited = prev_keys - cur_keys
        retained = cur_keys & prev_keys

        brand_new = sum(1 for k in entered if k not in seen_ever)
        re_entries = len(entered) - brand_new
        seen_ever.update(entered)

        shifts = [abs(cur_map[k] - prev_map[k]) for k in retained]
        chart_size = max(len(cur_map), 1)
        churn_pct = (len(entered) / chart_size) * 100.0
        retention_pct = 100.0 - churn_pct

        records.append(
            {
                "date": pd.Timestamp(cur_d),
                "prev_date": pd.Timestamp(prev_d),
                "gap_days": int((pd.Timestamp(cur_d) - pd.Timestamp(prev_d)).days),
                "entries": len(entered),
                "exits": len(exited),
                "brand_new_entries": brand_new,
                "re_entries": re_entries,
                "retained": len(retained),
                "churn_rate_pct": churn_pct,
                "retention_rate_pct": retention_pct,
                "mean_abs_rank_shift": float(np.mean(shifts)) if shifts else 0.0,
            }
        )

    churn_df = pd.DataFrame(records)
    churn_df["year_month"] = churn_df["date"].dt.to_period("M").astype(str)
    churn_df["day_of_week"] = churn_df["date"].dt.day_name()
    return churn_df


def compute_monthly_rotation(df: pd.DataFrame, churn_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate playlist rotation and unique song counts by calendar month."""
    if churn_df.empty:
        return pd.DataFrame()
    df_ym = df.assign(year_month=df["date"].dt.to_period("M").astype(str))
    unique_songs = df_ym.groupby("year_month")["track_key"].nunique().rename("unique_songs")
    monthly = (
        churn_df.groupby("year_month", as_index=False)
        .agg(
            avg_churn_pct=("churn_rate_pct", "mean"),
            avg_entries=("entries", "mean"),
            avg_brand_new=("brand_new_entries", "mean"),
            avg_re_entries=("re_entries", "mean"),
            avg_rank_shift=("mean_abs_rank_shift", "mean"),
            observed_days=("date", "count"),
        )
        .merge(unique_songs, on="year_month", how="left")
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    return monthly


def compute_survival_curve(
    lifecycles: pd.DataFrame, group_col: str | None = None, max_day: int = 180
) -> pd.DataFrame:
    """Compute empirical survival curve (% of tracks staying >= N days on playlist)."""
    days = np.arange(1, max_day + 1)
    rows = []
    if group_col is None:
        groups = [("All Tracks", lifecycles)]
    else:
        groups = [(str(k), g) for k, g in lifecycles.groupby(group_col, dropna=False)]

    for label, grp in groups:
        if grp.empty:
            continue
        arr = grp["total_days_on_playlist"].to_numpy()
        n = len(arr)
        for d in days:
            rows.append(
                {
                    "group": label,
                    "day": int(d),
                    "survival_pct": float(np.mean(arr >= d) * 100.0),
                    "n_tracks": n,
                }
            )
    return pd.DataFrame(rows)


def compute_popularity_around_peak(
    df: pd.DataFrame, lifecycles: pd.DataFrame, window_before: int = 14, window_after: int = 30
) -> pd.DataFrame:
    """Align daily rank & popularity relative to each track's peak rank date."""
    merged = df.merge(lifecycles[["track_key", "peak_date"]], on="track_key", how="inner")
    merged["days_from_peak"] = (merged["date"] - merged["peak_date"]).dt.days
    sub = merged[
        (merged["days_from_peak"] >= -window_before)
        & (merged["days_from_peak"] <= window_after)
    ]
    return (
        sub.groupby("days_from_peak", as_index=False)
        .agg(
            mean_position=("position", "mean"),
            mean_popularity=("popularity_clean", "mean"),
            median_popularity=("popularity_clean", "median"),
            observations=("track_key", "count"),
        )
        .sort_values("days_from_peak")
        .reset_index(drop=True)
    )


def compute_attribute_breakdowns(lifecycles: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Summarize lifecycle longevity and peak metrics across content attributes."""
    lc = lifecycles.copy()
    lc["duration_bucket"] = pd.cut(
        lc["duration_sec"],
        bins=[0, 150, 180, 210, 10000],
        labels=["< 2.5 min", "2.5 - 3.0 min", "3.0 - 3.5 min", "> 3.5 min"],
        right=False,
    )
    lc["album_size_bucket"] = pd.cut(
        lc["total_tracks"],
        bins=[0, 1, 5, 15, 1000],
        labels=["1 (Single)", "2-5 (EP/Maxi)", "6-15 (Standard)", "16+ (Large)"],
    )

    def _agg(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        return (
            frame.groupby(col, observed=False, as_index=False)
            .agg(
                tracks=("track_key", "count"),
                mean_days=("total_days_on_playlist", "mean"),
                median_days=("total_days_on_playlist", "median"),
                mean_entry_pos=("entry_position", "mean"),
                mean_peak_pos=("peak_position", "mean"),
                mean_time_to_peak=("time_to_peak_days", "mean"),
                mean_popularity=("avg_popularity", "mean"),
                mean_rank_volatility=("rank_volatility", "mean"),
            )
        )

    return {
        "explicit": _agg(lc, "is_explicit"),
        "album_type": _agg(lc, "album_type"),
        "duration": _agg(lc, "duration_bucket"),
        "album_size": _agg(lc, "album_size_bucket"),
    }


def _content_lifecycle_score(subset: pd.DataFrame) -> float:
    """Bounded 0-100 maturity score combining longevity (40%), peak rank (30%), popularity (30%)."""
    if subset.empty:
        return 0.0
    longevity_comp = min(float(subset["total_days_on_playlist"].mean()) / 60.0, 1.0) * 40.0
    peak_comp = ((51.0 - float(subset["peak_position"].mean())) / 50.0) * 30.0
    pop_mean = subset["avg_popularity"].dropna()
    pop_val = float(pop_mean.mean()) if len(pop_mean) > 0 else 0.0
    pop_comp = (pop_val / 100.0) * 30.0
    return round(longevity_comp + peak_comp + pop_comp, 1)


def compute_kpis(df: pd.DataFrame, lifecycles: pd.DataFrame, churn_df: pd.DataFrame) -> dict[str, float]:
    """Compute the six core executive KPIs for the active filter slice."""
    avg_days = float(lifecycles["total_days_on_playlist"].mean()) if not lifecycles.empty else 0.0
    median_days = float(lifecycles["total_days_on_playlist"].median()) if not lifecycles.empty else 0.0
    entry_to_peak = float(lifecycles["time_to_peak_days"].mean()) if not lifecycles.empty else 0.0

    churn_rate = float(churn_df["churn_rate_pct"].mean()) if not churn_df.empty else 0.0
    retention_pct = 100.0 - churn_rate
    mean_shift = float(churn_df["mean_abs_rank_shift"].mean()) if not churn_df.empty else 0.0
    retention_stability_index = round(
        0.5 * retention_pct + 0.5 * max(0.0, 1.0 - mean_shift / 10.0) * 100.0, 1
    )

    exp_sub = lifecycles[lifecycles["is_explicit"]]
    clean_sub = lifecycles[~lifecycles["is_explicit"]]
    explicit_score = _content_lifecycle_score(exp_sub)
    clean_score = _content_lifecycle_score(clean_sub)

    sin_sub = lifecycles[lifecycles["album_type"] == "single"]
    alb_sub = lifecycles[lifecycles["album_type"] == "album"]
    sin_mean = float(sin_sub["total_days_on_playlist"].mean()) if not sin_sub.empty else 0.0
    alb_mean = float(alb_sub["total_days_on_playlist"].mean()) if not alb_sub.empty else 0.0
    sin_med = float(sin_sub["total_days_on_playlist"].median()) if not sin_sub.empty else 0.0
    alb_med = float(alb_sub["total_days_on_playlist"].median()) if not alb_sub.empty else 0.0

    longevity_ratio_mean = round(sin_mean / alb_mean, 2) if alb_mean > 0 else 0.0
    longevity_ratio_median = round(sin_med / alb_med, 2) if alb_med > 0 else 0.0

    # Non-parametric significance test for Explicit vs Clean total days
    if len(exp_sub) >= 5 and len(clean_sub) >= 5:
        _, mw_p_explicit = stats.mannwhitneyu(
            exp_sub["total_days_on_playlist"],
            clean_sub["total_days_on_playlist"],
            alternative="two-sided",
        )
    else:
        mw_p_explicit = np.nan

    if len(sin_sub) >= 5 and len(alb_sub) >= 5:
        _, mw_p_album_type = stats.mannwhitneyu(
            sin_sub["total_days_on_playlist"],
            alb_sub["total_days_on_playlist"],
            alternative="two-sided",
        )
    else:
        mw_p_album_type = np.nan

    return {
        "unique_songs": float(len(lifecycles)),
        "total_observations": float(len(df)),
        "avg_days_on_playlist": round(avg_days, 2),
        "median_days_on_playlist": round(median_days, 1),
        "entry_to_peak_days": round(entry_to_peak, 2),
        "playlist_churn_rate_pct": round(churn_rate, 2),
        "retention_stability_index": retention_stability_index,
        "explicit_lifecycle_score": explicit_score,
        "clean_lifecycle_score": clean_score,
        "single_vs_album_ratio_mean": longevity_ratio_mean,
        "single_vs_album_ratio_median": longevity_ratio_median,
        "mw_p_explicit": float(mw_p_explicit) if not np.isnan(mw_p_explicit) else 1.0,
        "mw_p_album_type": float(mw_p_album_type) if not np.isnan(mw_p_album_type) else 1.0,
    }

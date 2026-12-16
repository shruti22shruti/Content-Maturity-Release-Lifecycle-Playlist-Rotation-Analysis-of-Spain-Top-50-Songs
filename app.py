"""Streamlit Dashboard: Spain Top 50 Content Maturity, Lifecycle & Rotation Analytics."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_loader import load_and_validate_data
from src.lifecycle import STAGE_ORDER, build_song_lifecycles, classify_lifecycle_stages
from src.metrics import (
    compute_attribute_breakdowns,
    compute_daily_churn,
    compute_kpis,
    compute_monthly_rotation,
    compute_popularity_around_peak,
    compute_survival_curve,
)

DEFAULT_DATA_PATH = Path(__file__).parent / "Atlantic_Spain.csv"

STAGE_COLORS = {
    "New Entry": "#2E86AB",
    "Growth Phase": "#2A9D8F",
    "Peak Phase": "#E9C46A",
    "Mature Phase": "#6C757D",
    "Decline Phase": "#E76F51",
}

st.set_page_config(
    page_title="Atlantic Spain Top 50 | Lifecycle & Rotation Analytics",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Validating and building Spain Top 50 lifecycles...")
def load_pipeline(csv_source: str | bytes):
    source = io.BytesIO(csv_source) if isinstance(csv_source, bytes) else csv_source
    df_clean, report = load_and_validate_data(source)
    df_staged = classify_lifecycle_stages(df_clean)
    return df_staged, report


def render_dataframe(frame: pd.DataFrame) -> None:
    """Render interactive dataframe, falling back to static table if pyarrow ABI mismatches."""
    try:
        st.dataframe(frame, width="stretch", hide_index=True)
    except ImportError:
        st.table(frame)


def main() -> None:
    st.title("Spain Top 50: Content Maturity, Release Lifecycle & Playlist Rotation")
    st.caption(
        "Atlantic Recording Corporation — Daily Chart Intelligence & Release Strategy Dashboard"
    )

    with st.sidebar:
        st.header("Data & Filters")
        uploaded = st.file_uploader("Upload Spain Top 50 CSV (optional)", type=["csv"])
        if uploaded is not None:
            df_full, report = load_pipeline(uploaded.getvalue())
        elif DEFAULT_DATA_PATH.exists():
            df_full, report = load_pipeline(str(DEFAULT_DATA_PATH))
        else:
            st.error("Atlantic_Spain.csv not found. Please upload a dataset CSV.")
            return

        min_d = df_full["date"].min().date()
        max_d = df_full["date"].max().date()
        date_sel = st.date_input(
            "Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        if isinstance(date_sel, tuple) and len(date_sel) == 2:
            start_d, end_d = pd.Timestamp(date_sel[0]), pd.Timestamp(date_sel[1])
        else:
            start_d, end_d = pd.Timestamp(min_d), pd.Timestamp(max_d)

        selected_stages = st.multiselect(
            "Lifecycle Stage",
            options=STAGE_ORDER,
            default=STAGE_ORDER,
        )

        explicit_only_toggle = st.toggle("Explicit Content Only", value=False)
        maturity_filter = st.radio(
            "Content Maturity Filter",
            options=["All", "Explicit Only", "Clean Only"],
            index=1 if explicit_only_toggle else 0,
            horizontal=True,
            disabled=explicit_only_toggle,
        )
        if explicit_only_toggle:
            maturity_filter = "Explicit Only"

        album_filter = st.multiselect(
            "Album Type",
            options=["single", "album"],
            default=["single", "album"],
        )

    df_window = df_full[(df_full["date"] >= start_d) & (df_full["date"] <= end_d)].copy()
    if df_window.empty:
        st.warning("No observations match the selected date range.")
        return

    churn_window = compute_daily_churn(df_window)

    df_attr = df_window.copy()
    if maturity_filter == "Explicit Only":
        df_attr = df_attr[df_attr["is_explicit"]]
    elif maturity_filter == "Clean Only":
        df_attr = df_attr[~df_attr["is_explicit"]]

    if album_filter:
        df_attr = df_attr[df_attr["album_type"].isin(album_filter)]
    else:
        st.warning("Select at least one Album Type.")
        return

    df_view = df_attr[df_attr["lifecycle_stage"].isin(selected_stages)].copy()
    if df_view.empty:
        st.warning("No observations match the active filters.")
        return

    lifecycles_attr = build_song_lifecycles(df_attr)
    kpis = compute_kpis(df_attr, lifecycles_attr, churn_window)

    with st.expander("Data Validation & Normalization Report", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows", f"{report.raw_rows:,}")
        c2.metric("Validated Rows (50/day)", f"{report.validated_rows:,}")
        c3.metric(
            "Canonical Tracks",
            f"{report.canonical_unique_tracks:,}",
            delta=f"{report.canonical_unique_tracks - report.raw_unique_tracks} merged",
        )
        c4.metric(
            "Observed Chart Days",
            f"{report.unique_dates}",
            delta=f"-{len(report.missing_dates)} missing days",
            delta_color="off",
        )
        st.markdown(
            f"- **Span:** `{report.min_date}` to `{report.max_date}` ({report.calendar_span_days} calendar days)\n"
            f"- **Duplicate Snapshots Removed:** `{report.duplicate_snapshots_removed}` rows (deduplicated double snapshot on `2025-03-01`)\n"
            f"- **Missing Calendar Dates:** `{', '.join(report.missing_dates) if report.missing_dates else 'None'}`\n"
            f"- **Zero-Popularity Rows Excluded from Popularity Averages:** `{report.zero_popularity_rows}`"
        )

    st.subheader("Executive KPI Scorecard")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Avg Days on Playlist",
        f"{kpis['avg_days_on_playlist']:.1f} d",
        help=f"Median: {kpis['median_days_on_playlist']:.1f} days across {int(kpis['unique_songs'])} tracks",
    )
    k2.metric(
        "Entry-to-Peak Time",
        f"{kpis['entry_to_peak_days']:.1f} d",
        help="Average calendar days from first chart appearance to peak rank",
    )
    k3.metric(
        "Playlist Churn Rate",
        f"{kpis['playlist_churn_rate_pct']:.2f}%",
        help="Average daily % of Top 50 slots replaced (entries / 50)",
    )
    k4.metric(
        "Retention Stability Index",
        f"{kpis['retention_stability_index']:.1f} / 100",
        help="Composite of daily retention % and rank-shift stability (0-100)",
    )
    k5.metric(
        "Explicit Lifecycle Score",
        f"{kpis['explicit_lifecycle_score']:.1f} / 100",
        delta=f"Clean: {kpis['clean_lifecycle_score']:.1f}",
        delta_color="off",
        help="Composite score combining longevity (40%), peak rank (30%), popularity (30%)",
    )
    k6.metric(
        "Single vs Album Ratio",
        f"{kpis['single_vs_album_ratio_mean']:.2f}x",
        delta=f"Median: {kpis['single_vs_album_ratio_median']:.2f}x",
        delta_color="off",
        help="Mean (and median) lifespan ratio of Singles vs Album tracks",
    )

    tab_song, tab_churn, tab_stage, tab_maturity, tab_popularity = st.tabs(
        [
            "Song Lifecycle Visualizer",
            "Entry/Exit Flow & Churn",
            "Lifecycle Stage Distribution",
            "Content Maturity & Attributes",
            "Popularity & Peak Timing",
        ]
    )

    # 1. Song Lifecycle Timeline Visualizer
    with tab_song:
        st.subheader("Song Lifecycle Timeline Visualizer")
        song_options = lifecycles_attr.assign(
            label=lambda x: x["song"]
            + " — "
            + x["artist"]
            + " ("
            + x["total_days_on_playlist"].astype(str)
            + "d)"
        ).sort_values("total_days_on_playlist", ascending=False)
        selected_label = st.selectbox("Select Song", options=song_options["label"].tolist())
        chosen_row = song_options.loc[song_options["label"] == selected_label].iloc[0]
        chosen_key = chosen_row["track_key"]
        song_hist = df_attr[df_attr["track_key"] == chosen_key].sort_values("date")

        col_art, col_meta = st.columns([1, 4])
        with col_art:
            if (
                isinstance(chosen_row["album_cover_url"], str)
                and chosen_row["album_cover_url"].startswith("http")
            ):
                st.image(chosen_row["album_cover_url"], width=140)
        with col_meta:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Entry Date", chosen_row["entry_date"].strftime("%Y-%m-%d"))
            m2.metric("Exit / Last Date", chosen_row["exit_date"].strftime("%Y-%m-%d"))
            m3.metric("Total Days", int(chosen_row["total_days_on_playlist"]))
            m4.metric("Peak Rank", f"#{int(chosen_row['peak_position'])}")
            m5.metric("Time to Peak", f"{int(chosen_row['time_to_peak_days'])} d")
            st.caption(
                f"Album Type: **{chosen_row['album_type'].title()}** | "
                f"Total Tracks: **{int(chosen_row['total_tracks'])}** | "
                f"Explicit: **{chosen_row['is_explicit']}** | "
                f"Duration: **{chosen_row['duration_sec']:.0f}s** | "
                f"Re-entries: **{int(chosen_row['re_entries'])}**"
            )

        fig_song = make_subplots(specs=[[{"secondary_y": True}]])
        fig_song.add_trace(
            go.Scatter(
                x=song_hist["date"],
                y=song_hist["position"],
                mode="lines+markers",
                name="Chart Rank (1=Top)",
                line=dict(color="#1F4E78", width=2),
                marker=dict(
                    size=7,
                    color=[STAGE_COLORS.get(str(s), "#333") for s in song_hist["lifecycle_stage"]],
                ),
                text=song_hist["lifecycle_stage"].astype(str),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Rank: #%{y}<br>Stage: %{text}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_song.add_trace(
            go.Scatter(
                x=song_hist["date"],
                y=song_hist["popularity_clean"],
                mode="lines",
                name="API Popularity",
                line=dict(color="#E76F51", width=2, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_song.update_yaxes(title_text="Playlist Position", range=[51, 0], secondary_y=False)
        fig_song.update_yaxes(title_text="Popularity Score", range=[0, 105], secondary_y=True)
        fig_song.update_layout(height=420, margin=dict(t=30, b=30), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_song, width="stretch")

        st.markdown("**Top 15 Longest-Running Tracks (Active Filter)**")
        top_tbl = (
            lifecycles_attr[
                [
                    "song",
                    "artist",
                    "album_type",
                    "is_explicit",
                    "entry_date",
                    "exit_date",
                    "total_days_on_playlist",
                    "peak_position",
                    "time_to_peak_days",
                    "re_entries",
                ]
            ]
            .head(15)
            .copy()
        )
        top_tbl["entry_date"] = top_tbl["entry_date"].dt.strftime("%Y-%m-%d")
        top_tbl["exit_date"] = top_tbl["exit_date"].dt.strftime("%Y-%m-%d")
        render_dataframe(top_tbl)

    # 2. Entry vs Exit Flow & Playlist Churn Analytics
    with tab_churn:
        st.subheader("Entry vs. Exit Flow & Playlist Rotation Analytics")
        if churn_window.empty:
            st.info("Need at least two chart dates to compute churn.")
        else:
            churn_plot = churn_window.copy()
            churn_plot["churn_7d_ma"] = churn_plot["churn_rate_pct"].rolling(7, min_periods=1).mean()

            cs1, cs2, cs3 = st.columns(3)
            cs1.metric("Zero-Churn Days", int((churn_plot["entries"] == 0).sum()))
            cs2.metric("Max Daily Entries Spike", int(churn_plot["entries"].max()))
            cs3.metric("Mean Daily Rank Shift", f"{churn_plot['mean_abs_rank_shift'].mean():.2f} pos")

            fig_flow = make_subplots(specs=[[{"secondary_y": True}]])
            fig_flow.add_trace(
                go.Bar(
                    x=churn_plot["date"],
                    y=churn_plot["brand_new_entries"],
                    name="Brand-New Entries",
                    marker_color="#2E86AB",
                ),
                secondary_y=False,
            )
            fig_flow.add_trace(
                go.Bar(
                    x=churn_plot["date"],
                    y=churn_plot["re_entries"],
                    name="Re-entries",
                    marker_color="#A8DADC",
                ),
                secondary_y=False,
            )
            fig_flow.add_trace(
                go.Scatter(
                    x=churn_plot["date"],
                    y=churn_plot["churn_7d_ma"],
                    name="7-Day Avg Churn %",
                    line=dict(color="#E76F51", width=2.5),
                ),
                secondary_y=True,
            )
            fig_flow.update_layout(
                barmode="stack",
                height=400,
                title="Daily Chart Entries (= Exits): Brand-New vs. Re-Entries & 7-Day Churn %",
                legend=dict(orientation="h", y=1.1),
            )
            fig_flow.update_yaxes(title_text="Entries (= Exits)", secondary_y=False)
            fig_flow.update_yaxes(title_text="Churn Rate (%)", secondary_y=True)
            st.plotly_chart(fig_flow, width="stretch")

            c_left, c_right = st.columns(2)
            with c_left:
                monthly = compute_monthly_rotation(df_window, churn_window)
                fig_mon = make_subplots(specs=[[{"secondary_y": True}]])
                fig_mon.add_trace(
                    go.Bar(
                        x=monthly["year_month"],
                        y=monthly["avg_churn_pct"],
                        name="Avg Daily Churn %",
                        marker_color="#2A9D8F",
                    ),
                    secondary_y=False,
                )
                fig_mon.add_trace(
                    go.Scatter(
                        x=monthly["year_month"],
                        y=monthly["unique_songs"],
                        name="Monthly Unique Songs",
                        mode="lines+markers",
                        line=dict(color="#264653", width=2.5),
                    ),
                    secondary_y=True,
                )
                fig_mon.update_layout(
                    height=360,
                    title="Monthly Rotation Intensity vs Unique Tracks",
                    legend=dict(orientation="h", y=1.12),
                )
                fig_mon.update_yaxes(title_text="Avg Daily Churn %", secondary_y=False)
                fig_mon.update_yaxes(title_text="Unique Songs", secondary_y=True)
                st.plotly_chart(fig_mon, width="stretch")

            with c_right:
                dow_order = [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ]
                dow_df = (
                    churn_window.groupby("day_of_week", as_index=False)[
                        ["brand_new_entries", "re_entries"]
                    ].mean()
                )
                dow_df["day_of_week"] = pd.Categorical(
                    dow_df["day_of_week"], categories=dow_order, ordered=True
                )
                dow_df = dow_df.sort_values("day_of_week")
                fig_dow = px.bar(
                    dow_df,
                    x="day_of_week",
                    y=["brand_new_entries", "re_entries"],
                    title="Average Daily Entries by Day of Week",
                    labels={
                        "value": "Avg Entries / Day",
                        "day_of_week": "Day of Week",
                        "variable": "Entry Type",
                    },
                    color_discrete_map={"brand_new_entries": "#2E86AB", "re_entries": "#A8DADC"},
                )
                fig_dow.update_layout(height=360, legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig_dow, width="stretch")

            churn_plot["shift_7d_ma"] = churn_plot["mean_abs_rank_shift"].rolling(7, min_periods=1).mean()
            fig_vol = px.line(
                churn_plot,
                x="date",
                y=["mean_abs_rank_shift", "shift_7d_ma"],
                title="Playlist Stability vs. Volatility (Daily Mean Absolute Rank Shift)",
                labels={"value": "Mean |Rank Shift|", "date": "Date", "variable": "Metric"},
                color_discrete_map={"mean_abs_rank_shift": "#CBD5E1", "shift_7d_ma": "#E76F51"},
            )
            fig_vol.update_layout(height=300, legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_vol, width="stretch")

    # 3. Lifecycle Stage Distribution
    with tab_stage:
        st.subheader("Lifecycle Stage Distribution & Dynamics")
        stage_summary = (
            df_view.groupby("lifecycle_stage", observed=False, as_index=False)
            .agg(
                observations=("track_key", "count"),
                unique_tracks=("track_key", "nunique"),
                avg_position=("position", "mean"),
                avg_popularity=("popularity_clean", "mean"),
            )
        )
        stage_summary["share_pct"] = stage_summary["observations"] / max(len(df_view), 1) * 100.0

        s1, s2 = st.columns([1.2, 1])
        with s1:
            daily_stage = (
                df_view.groupby(["date", "lifecycle_stage"], observed=False)
                .size()
                .reset_index(name="count")
            )
            fig_area = px.area(
                daily_stage,
                x="date",
                y="count",
                color="lifecycle_stage",
                title="Daily Top 50 Composition by Lifecycle Stage",
                color_discrete_map=STAGE_COLORS,
                category_orders={"lifecycle_stage": STAGE_ORDER},
            )
            fig_area.update_layout(height=380, legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_area, width="stretch")

        with s2:
            fig_bar = px.bar(
                stage_summary,
                x="lifecycle_stage",
                y="share_pct",
                color="lifecycle_stage",
                text=stage_summary["share_pct"].map(lambda v: f"{v:.1f}%"),
                title="Share of Chart-Days by Lifecycle Stage",
                color_discrete_map=STAGE_COLORS,
            )
            fig_bar.update_layout(height=380, showlegend=False, yaxis_title="% of Observations")
            st.plotly_chart(fig_bar, width="stretch")

        render_dataframe(
            stage_summary.round({"share_pct": 1, "avg_position": 1, "avg_popularity": 1})
        )

    # 4. Content Maturity & Attribute Comparisons
    with tab_maturity:
        st.subheader("Content Maturity, Release Format, Duration & Album Size")
        breakdowns = compute_attribute_breakdowns(lifecycles_attr)

        col_a, col_b = st.columns(2)
        with col_a:
            surv_exp = compute_survival_curve(lifecycles_attr, group_col="is_explicit", max_day=180)
            surv_exp["Maturity"] = surv_exp["group"].map({"True": "Explicit", "False": "Clean"})
            fig_se = px.line(
                surv_exp,
                x="day",
                y="survival_pct",
                color="Maturity",
                title="Survival Curve: Explicit vs. Clean Content (Days 1–180)",
                labels={"day": "Days on Playlist", "survival_pct": "% of Tracks Still Active"},
                color_discrete_map={"Explicit": "#E76F51", "Clean": "#2E86AB"},
            )
            fig_se.update_layout(height=360)
            st.plotly_chart(fig_se, width="stretch")

        with col_b:
            surv_alb = compute_survival_curve(lifecycles_attr, group_col="album_type", max_day=180)
            fig_sa = px.line(
                surv_alb,
                x="day",
                y="survival_pct",
                color="group",
                title="Survival Curve: Single vs. Album Tracks (Days 1–180)",
                labels={
                    "day": "Days on Playlist",
                    "survival_pct": "% of Tracks Still Active",
                    "group": "Album Type",
                },
                color_discrete_map={"single": "#2A9D8F", "album": "#264653"},
            )
            fig_sa.update_layout(height=360)
            st.plotly_chart(fig_sa, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            dur_df = breakdowns["duration"]
            fig_dur = px.bar(
                dur_df,
                x="duration_bucket",
                y=["mean_days", "median_days"],
                barmode="group",
                title="Song Duration vs. Playlist Longevity",
                labels={"value": "Days on Playlist", "duration_bucket": "Duration Bucket"},
            )
            fig_dur.update_layout(height=340)
            st.plotly_chart(fig_dur, width="stretch")

        with col_d:
            size_df = breakdowns["album_size"]
            fig_size = px.bar(
                size_df,
                x="album_size_bucket",
                y=["mean_days", "median_days"],
                barmode="group",
                title="Album Size (Total Tracks) vs. Longevity",
                labels={"value": "Days on Playlist", "album_size_bucket": "Album Size"},
            )
            fig_size.update_layout(height=340)
            st.plotly_chart(fig_size, width="stretch")

        st.markdown("**Attribute Breakdown Tables**")
        t1, t2 = st.columns(2)
        with t1:
            st.caption("Explicit vs. Clean Summary")
            render_dataframe(breakdowns["explicit"].round(2))
            st.caption("Duration Bucket Summary")
            render_dataframe(breakdowns["duration"].round(2))
        with t2:
            st.caption("Single vs. Album Summary")
            render_dataframe(breakdowns["album_type"].round(2))
            st.caption("Album Size vs. Longevity & Stability")
            render_dataframe(breakdowns["album_size"].round(2))

    # 5. Popularity vs Lifecycle Maturity
    with tab_popularity:
        st.subheader("Popularity Growth, Decay & Peak Timing Lag")
        stage_pop = (
            df_view.dropna(subset=["popularity_clean"])
            .groupby("lifecycle_stage", observed=False, as_index=False)
            .agg(
                mean_popularity=("popularity_clean", "mean"),
                median_popularity=("popularity_clean", "median"),
                mean_position=("position", "mean"),
            )
        )
        if not stage_pop.empty:
            fig_sp = px.bar(
                stage_pop,
                x="lifecycle_stage",
                y="mean_popularity",
                color="lifecycle_stage",
                text=stage_pop["mean_popularity"].map(lambda v: f"{v:.1f}"),
                title="Mean API Popularity Across Lifecycle Stages",
                color_discrete_map=STAGE_COLORS,
                category_orders={"lifecycle_stage": STAGE_ORDER},
                labels={"mean_popularity": "Mean Popularity", "lifecycle_stage": "Lifecycle Stage"},
            )
            fig_sp.update_layout(height=340, showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig_sp, width="stretch")

        peak_curve = compute_popularity_around_peak(df_attr, lifecycles_attr)
        if not peak_curve.empty:
            fig_pop = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pop.add_trace(
                go.Scatter(
                    x=peak_curve["days_from_peak"],
                    y=peak_curve["mean_position"],
                    name="Mean Chart Position (Inverted)",
                    line=dict(color="#1F4E78", width=2.5),
                ),
                secondary_y=False,
            )
            fig_pop.add_trace(
                go.Scatter(
                    x=peak_curve["days_from_peak"],
                    y=peak_curve["mean_popularity"],
                    name="Mean API Popularity",
                    line=dict(color="#E76F51", width=2.5),
                ),
                secondary_y=True,
            )
            fig_pop.add_vline(x=0, line_dash="dash", line_color="#6C757D")
            fig_pop.update_yaxes(title_text="Mean Position", autorange="reversed", secondary_y=False)
            fig_pop.update_yaxes(title_text="Mean Popularity", secondary_y=True)
            fig_pop.update_xaxes(title_text="Days Relative to Peak Rank (Day 0 = Peak Chart Rank)")
            fig_pop.update_layout(
                height=400,
                title="Rank Trajectory vs. API Popularity Before & After Peak Rank",
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_pop, width="stretch")

        lag_vals = lifecycles_attr["popularity_lag_days"].dropna()
        if not lag_vals.empty:
            c_l1, c_l2, c_l3 = st.columns(3)
            c_l1.metric("Mean Popularity Lag", f"{lag_vals.mean():+.1f} days")
            c_l2.metric("Median Popularity Lag", f"{lag_vals.median():+.1f} days")
            c_l3.metric("% Peaking After Chart Rank", f"{(lag_vals > 0).mean() * 100:.1f}%")

            fig_hist = px.histogram(
                lag_vals.clip(-30, 60),
                nbins=45,
                title="Distribution of Popularity Peak Timing Lag (Peak Popularity Date - Peak Rank Date)",
                labels={"value": "Lag in Days (Clamped -30 to +60)"},
                color_discrete_sequence=["#2E86AB"],
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="#E76F51")
            fig_hist.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_hist, width="stretch")


if __name__ == "__main__":
    main()

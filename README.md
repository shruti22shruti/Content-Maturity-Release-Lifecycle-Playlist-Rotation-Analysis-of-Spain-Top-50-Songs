# Content Maturity, Release Lifecycle & Playlist Rotation Analysis of Spain Top 50 Songs

End-to-end data validation, lifecycle analytics, KPI engine, interactive **Streamlit** dashboard, and executive research deliverables built for **Atlantic Recording Corporation** using daily Spain Top 50 chart snapshots (`Atlantic_Spain.csv`).

---

## Key Highlights from `Atlantic_Spain.csv`
- **Validated Coverage:** `27,750` daily Top 50 observations across `555` chart dates (`2024-05-18` to `2025-11-27`) and `574` canonical tracks (deduplicated double snapshot on `2025-03-01`; `4` missing calendar days flagged; case/accent track variants consolidated from `583` raw pairs).
- **Average Days on Playlist:** `48.34` days (Median: `13.0` days; Complete non-boundary lifecycles: `43.69` mean / `10.0` median).
- **Playlist Churn Rate:** `3.44%` daily turnover (`1.72` entries/exits/day; **Retention Stability Index: 88.8 / 100**), with `33.8%` of songs re-entering at least once.
- **Single vs. Album Longevity Ratio:** `1.48x` mean (`58.13d` vs. `39.34d`) and **`3.57x` median (`25.0d` vs. `7.0d`)**.
- **Explicit vs. Clean:** Explicit (`71.4 / 100`) peaks slightly higher (`#21.09` vs. `#22.26`) and faster (`9.22d` vs. `9.73d`); Clean (`72.6 / 100`) leads in re-entry rate (`34.9%` vs. `32.4%`) and 365+ day crossover hits.
- **Popularity Timing Lag:** `71.7%` of tracks reach Peak API Popularity *after* their Peak Chart Rank (median lag `+4` days, mean `+7.84` days).

---

## Project Structure

```text
├── Atlantic_Spain.csv          # Source dataset (27,800 raw rows -> 27,750 validated)
├── app.py                      # Streamlit interactive analytics dashboard
├── requirements.txt            # Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Validation, deduplication (50/day), name normalization
│   ├── lifecycle.py            # Song lifecycle construction & 5-stage classifier
│   └── metrics.py              # Churn, survival curves, attribute breakdowns, 6 KPIs
└── reports/
    ├── research_paper.md       # Full EDA, methodology, findings & recommendations
    └── executive_summary.md    # Executive brief for Atlantic Recording Corporation
```

---

## Running the Streamlit Dashboard Locally

> **Note:** Ensure Python 3.10+ is installed on your machine (for example via `winget install Python.Python.3.12` on Windows).

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit dashboard
streamlit run app.py
```

### Dashboard Capabilities
- **Sidebar Filters:** Date range selector, Lifecycle stage multiselect, Explicit content toggle & filter, Album type filter (`single` / `album`), plus optional custom CSV upload.
- **Core Modules:** Song Lifecycle Timeline Visualizer (with album cover art & stage-colored rank/popularity curves), Entry/Exit Flow & Churn Analytics, Lifecycle Stage Distribution, Content Maturity & Format Comparisons, and Popularity Peak-Lag Analysis.

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DEFAULT_PARQUET = Path("data/spring_training_2026_abs_challenges.parquet")
DEFAULT_CSV = Path("data/spring_training_2026_abs_challenges.csv")


def resolve_data_path(path_hint: str) -> Optional[Path]:
    candidate = Path(path_hint).expanduser()
    if candidate.exists():
        return candidate
    if DEFAULT_PARQUET.exists():
        return DEFAULT_PARQUET
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    return None


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    data_path = Path(path)
    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    else:
        df = pd.read_parquet(data_path)

    required_cols = {
        "game_date",
        "challenger_player_name",
        "challenger_team_abbr",
        "challenger_role",
        "player_success",
        "umpire_success",
        "is_overturned",
        "miss_type",
        "miss_region",
    }
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date

    def to_bool(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return value != 0
        return str(value).strip().lower() in {"true", "1", "t", "yes", "y"}

    for col in ["player_success", "umpire_success", "is_overturned"]:
        df[col] = df[col].map(to_bool)

    df["challenger_team_abbr"] = df["challenger_team_abbr"].fillna("UNK").astype(str)
    df["challenger_player_name"] = df["challenger_player_name"].fillna("Unknown Challenger").astype(str)
    df["challenger_role"] = df["challenger_role"].fillna("unknown").astype(str).str.title()
    df["umpire_name"] = df.get("umpire_name", "Unknown Umpire")
    df["umpire_name"] = df["umpire_name"].fillna("Unknown Umpire").astype(str)
    df["miss_type"] = df["miss_type"].fillna("").astype(str)
    df["miss_region"] = df["miss_region"].fillna("").astype(str)

    df = df.dropna(subset=["game_date"])
    return df


def apply_date_filter(
    df: pd.DataFrame,
    date_filter_mode: str,
    selected_date: Optional[dt.date],
    selected_date_range: Optional[Tuple[dt.date, dt.date]],
) -> pd.DataFrame:
    if date_filter_mode == "Single date" and selected_date is not None:
        return df[df["game_date"] == selected_date]
    if date_filter_mode == "Date range" and selected_date_range is not None:
        return df[
            (df["game_date"] >= selected_date_range[0])
            & (df["game_date"] <= selected_date_range[1])
        ]
    return df


def build_figure(
    daily_success: pd.DataFrame,
    daily_miss: pd.DataFrame,
    miss_label: str,
    show_miss_trace: bool,
) -> go.Figure:
    fig = go.Figure()
    if not daily_success.empty:
        fig.add_trace(
            go.Scatter(
                x=daily_success["game_date"],
                y=daily_success["umpire_success_rate"] * 100.0,
                mode="lines+markers",
                name="Umpire Success Rate",
                line={"width": 3, "color": "#1f77b4"},
                marker={"size": 7},
                hovertemplate="Date: %{x}<br>Umpire: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=daily_success["game_date"],
                y=daily_success["player_success_rate"] * 100.0,
                mode="lines+markers",
                name="Player Success Rate",
                line={"width": 3, "color": "#2ca02c"},
                marker={"size": 7},
                hovertemplate="Date: %{x}<br>Player: %{y:.1f}%<extra></extra>",
            )
        )

    if show_miss_trace and not daily_miss.empty:
        fig.add_trace(
            go.Scatter(
                x=daily_miss["game_date"],
                y=daily_miss["selected_miss_rate"] * 100.0,
                mode="lines+markers",
                name=f"Miss Rate ({miss_label})",
                line={"width": 2, "dash": "dot", "color": "#d62728"},
                marker={"size": 6},
                hovertemplate="Date: %{x}<br>Miss Rate: %{y:.1f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title="Daily ABS Challenge Results (Challenge-Only Data)",
        xaxis_title="Date",
        yaxis_title="Rate (%)",
        yaxis={"range": [0, 100]},
        hovermode="x unified",
        height=560,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="ABS Breakdown", layout="wide")
    st.title("ABS Breakdown")
    st.caption(
        "Source: Baseball Savant ABS challenge data (`/abs` leaderboard services). "
        "This page uses challenged pitches only."
    )

    with st.sidebar:
        st.header("Data")
        path_hint = st.text_input("Challenge dataset", value=str(DEFAULT_PARQUET))
        if st.button("Reload data"):
            st.cache_data.clear()

    data_path = resolve_data_path(path_hint)
    if data_path is None:
        st.error(
            "Challenge dataset not found. Run "
            "`python scrape_abs_breakdown.py --season 2026 --also-csv` first."
        )
        st.stop()

    df = load_data(str(data_path))
    st.caption(f"Loaded: `{data_path}`")

    available_dates = sorted(df["game_date"].dropna().unique())
    if not available_dates:
        st.warning("No challenge rows in dataset.")
        st.stop()

    with st.sidebar:
        st.header("Filters")
        date_filter_mode = st.selectbox(
            "Date filter",
            options=["All dates", "Single date", "Date range"],
            index=0,
        )
        selected_date: Optional[dt.date] = None
        selected_date_range: Optional[Tuple[dt.date, dt.date]] = None
        if date_filter_mode == "Single date":
            selected_date = st.date_input(
                "Day",
                value=available_dates[-1],
                min_value=available_dates[0],
                max_value=available_dates[-1],
            )
        elif date_filter_mode == "Date range":
            range_value = st.date_input(
                "Date range",
                value=(available_dates[0], available_dates[-1]),
                min_value=available_dates[0],
                max_value=available_dates[-1],
            )
            if isinstance(range_value, tuple) and len(range_value) == 2:
                start_date, end_date = range_value
                if start_date > end_date:
                    start_date, end_date = end_date, start_date
                selected_date_range = (start_date, end_date)

    filtered = apply_date_filter(df, date_filter_mode, selected_date, selected_date_range).copy()

    with st.sidebar:
        teams = sorted(filtered["challenger_team_abbr"].dropna().unique())
        selected_team = st.selectbox("Team", options=["All teams"] + teams, index=0)
    if selected_team != "All teams":
        filtered = filtered[filtered["challenger_team_abbr"] == selected_team]

    with st.sidebar:
        roles = sorted(filtered["challenger_role"].dropna().unique())
        selected_role = st.selectbox("Challenger role", options=["All roles"] + roles, index=0)
    if selected_role != "All roles":
        filtered = filtered[filtered["challenger_role"] == selected_role]

    with st.sidebar:
        players = sorted(filtered["challenger_player_name"].dropna().unique())
        selected_player = st.selectbox("Player", options=["All players"] + players, index=0)
    if selected_player != "All players":
        filtered = filtered[filtered["challenger_player_name"] == selected_player]

    with st.sidebar:
        umpires = sorted(filtered["umpire_name"].dropna().unique())
        selected_umpire = st.selectbox("Umpire", options=["All umpires"] + umpires, index=0)
    if selected_umpire != "All umpires":
        filtered = filtered[filtered["umpire_name"] == selected_umpire]

    miss_base = filtered[filtered["is_overturned"]].copy()
    miss_types = sorted(t for t in miss_base["miss_type"].dropna().unique() if str(t))
    miss_regions = sorted(r for r in miss_base["miss_region"].dropna().unique() if str(r))
    with st.sidebar:
        selected_miss_type = st.selectbox(
            "Miss type",
            options=["All missed calls"] + miss_types,
            index=0,
        )
        selected_miss_region = st.selectbox(
            "Miss location",
            options=["All locations"] + miss_regions,
            index=0,
            help="For out-of-zone misses, directions are catcher-view.",
        )

    if filtered.empty:
        st.warning("No challenge rows match the selected filters.")
        st.stop()

    daily_success = (
        filtered.groupby("game_date", as_index=False)
        .agg(
            challenges=("challenge_id", "count"),
            player_success_rate=("player_success", "mean"),
            umpire_success_rate=("umpire_success", "mean"),
        )
        .sort_values("game_date")
    )

    miss_filtered = miss_base.copy()
    if selected_miss_type != "All missed calls":
        miss_filtered = miss_filtered[miss_filtered["miss_type"] == selected_miss_type]
    if selected_miss_region != "All locations":
        miss_filtered = miss_filtered[miss_filtered["miss_region"] == selected_miss_region]

    daily_miss = (
        miss_filtered.groupby("game_date", as_index=False)
        .agg(selected_misses=("challenge_id", "count"))
        .sort_values("game_date")
    )
    if not daily_miss.empty:
        daily_miss = daily_miss.merge(
            daily_success[["game_date", "challenges"]],
            on="game_date",
            how="left",
        )
        daily_miss["selected_miss_rate"] = daily_miss["selected_misses"] / daily_miss["challenges"]

    miss_label_parts = []
    if selected_miss_type != "All missed calls":
        miss_label_parts.append(selected_miss_type)
    if selected_miss_region != "All locations":
        miss_label_parts.append(selected_miss_region)
    miss_label = ", ".join(miss_label_parts) if miss_label_parts else "All missed calls"
    show_miss_trace = selected_miss_type != "All missed calls" or selected_miss_region != "All locations"

    fig = build_figure(
        daily_success=daily_success,
        daily_miss=daily_miss,
        miss_label=miss_label,
        show_miss_trace=show_miss_trace,
    )
    st.plotly_chart(fig, use_container_width=True)

    summary = {
        "Challenges": int(filtered.shape[0]),
        "Player success": f"{(filtered['player_success'].mean() * 100):.1f}%",
        "Umpire success": f"{(filtered['umpire_success'].mean() * 100):.1f}%",
        "Overturned calls": int(filtered["is_overturned"].sum()),
    }
    st.write(summary)

    table_cols = [
        c
        for c in [
            "game_date",
            "challenger_player_name",
            "challenger_team_abbr",
            "challenger_role",
            "umpire_name",
            "player_success",
            "umpire_success",
            "original_call",
            "final_call",
            "miss_type",
            "miss_region",
            "batter_name",
            "catcher_name",
            "pitcher_name",
            "plate_x",
            "plate_z",
        ]
        if c in filtered.columns
    ]
    display = filtered[table_cols].copy().sort_values(["game_date", "challenger_team_abbr", "challenger_player_name"])
    display = display.rename(
        columns={
            "game_date": "Date",
            "challenger_player_name": "Challenger",
            "challenger_team_abbr": "Team",
            "challenger_role": "Role",
            "umpire_name": "Umpire",
            "player_success": "Player Won Challenge",
            "umpire_success": "Umpire Correct",
            "original_call": "Original Call",
            "final_call": "Final Call",
            "miss_type": "Miss Type",
            "miss_region": "Miss Location",
            "batter_name": "Batter",
            "catcher_name": "Catcher",
            "pitcher_name": "Pitcher",
            "plate_x": "Plate X",
            "plate_z": "Plate Z",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)

    st.download_button(
        "Download filtered challenge CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="spring_training_2026_abs_challenges_filtered.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()

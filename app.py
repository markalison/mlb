from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_refresh import (
    AUTO_REFRESH_INTERVAL,
    ensure_spray_data,
    get_file_signature,
)

DEFAULT_PARQUET = Path("data/spring_training_2026_spray.parquet")
DEFAULT_CSV = Path("data/spring_training_2026_spray.csv")


def resolve_data_path(path_hint: str) -> Path | None:
    candidate = Path(path_hint).expanduser()
    if candidate.exists():
        return candidate
    if DEFAULT_PARQUET.exists():
        return DEFAULT_PARQUET
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    return None


def resolve_refresh_target(path_hint: str) -> Path:
    candidate = Path(path_hint).expanduser()
    if candidate.suffix.lower() in {".parquet", ".csv"}:
        return candidate
    return DEFAULT_PARQUET


@st.cache_data(show_spinner=False)
def load_data(path: str, file_signature: tuple[int, int]) -> pd.DataFrame:
    del file_signature
    file_path = Path(path)
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_parquet(file_path)

    required_cols = {"game_date", "team_name", "player_name", "distance_ft", "hc_x", "hc_y"}
    missing = sorted(required_cols.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    for col in ["distance_ft", "launch_speed_mph", "launch_angle_deg", "hc_x", "hc_y"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    team_label = df["team_abbr"] if "team_abbr" in df.columns else df["team_name"]
    df["team_label"] = team_label.fillna(df["team_name"]).astype(str)

    # Statcast-style coordinates transformed to a home-plate origin for plotting.
    df["plot_x"] = df["hc_x"] - 125.42
    df["plot_y"] = 198.27 - df["hc_y"]

    df = df.dropna(subset=["game_date", "player_name", "team_label", "distance_ft", "plot_x", "plot_y"])
    return df


def build_field_traces() -> List[go.Scatter]:
    traces: List[go.Scatter] = []

    theta = np.linspace(np.deg2rad(45), np.deg2rad(135), 180)
    radius = 140
    traces.append(
        go.Scatter(
            x=radius * np.cos(theta),
            y=radius * np.sin(theta),
            mode="lines",
            line={"color": "#666666", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    traces.append(
        go.Scatter(
            x=[0, 105],
            y=[0, 105],
            mode="lines",
            line={"color": "#666666", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    traces.append(
        go.Scatter(
            x=[0, -105],
            y=[0, 105],
            mode="lines",
            line={"color": "#666666", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    traces.append(
        go.Scatter(
            x=[0, 27, 0, -27, 0],
            y=[0, 27, 54, 27, 0],
            mode="lines",
            line={"color": "#888888", "width": 1.5},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    return traces


def build_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df,
        x="plot_x",
        y="plot_y",
        color="team_label",
        custom_data=["player_name", "game_date", "distance_ft", "event", "team_label"],
        opacity=0.78,
    )
    fig.update_traces(
        marker={"size": 9, "line": {"width": 0.4, "color": "#1f1f1f"}},
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Date: %{customdata[1]}<br>"
            "Team: %{customdata[4]}<br>"
            "Distance: %{customdata[2]:.0f} ft<br>"
            "Event: %{customdata[3]}<extra></extra>"
        ),
    )

    for trace in build_field_traces():
        fig.add_trace(trace)

    max_abs_x = max(150.0, float(df["plot_x"].abs().max() + 10.0))
    max_y = max(170.0, float(df["plot_y"].max() + 10.0))

    fig.update_xaxes(
        visible=False,
        range=[-max_abs_x, max_abs_x],
        scaleanchor="y",
        scaleratio=1,
    )
    fig.update_yaxes(visible=False, range=[-10, max_y])

    fig.update_layout(
        height=760,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="#f5f5f0",
        plot_bgcolor="#f5f5f0",
        legend_title_text="Team",
    )
    return fig


@st.fragment(run_every=AUTO_REFRESH_INTERVAL)
def run_auto_refresh(refresh_target: str) -> None:
    status = ensure_spray_data(Path(refresh_target))
    if status.refreshed:
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Spring Training 2026 Spray Charts", layout="wide")
    st.title("Spring Training 2026 Spray Charts")
    st.caption("Source: MLB Stats API game feeds (gameType=S, season=2026).")

    with st.sidebar:
        st.header("Controls")
        path_hint = st.text_input("Dataset path", value=str(DEFAULT_PARQUET))

    refresh_target = resolve_refresh_target(path_hint)
    refresh_status = ensure_spray_data(refresh_target)
    run_auto_refresh(str(refresh_target))

    data_path = resolve_data_path(path_hint)
    if data_path is None:
        st.error(
            "Dataset not found. Run `python scrape_spring_training.py --season 2026` "
            "to generate data first."
        )
        st.stop()

    if refresh_status.error:
        st.warning(
            "Automatic refresh failed. Showing the most recent local dataset instead. "
            f"Details: {refresh_status.error}"
        )

    st.caption(f"Loaded: `{data_path}`")
    df = load_data(str(data_path), get_file_signature(data_path))

    available_dates = sorted(d for d in df["game_date"].dropna().unique() if isinstance(d, dt.date))
    available_teams = sorted(df["team_label"].dropna().unique())
    available_events = (
        sorted({str(e).strip() for e in df["event"].dropna().tolist() if str(e).strip()})
        if "event" in df.columns
        else []
    )

    latest_data_date = available_dates[-1].isoformat() if available_dates else "unknown"
    st.caption(f"Latest data date: {latest_data_date}")

    with st.sidebar:
        date_filter_mode = st.selectbox(
            "Day filter",
            options=["All dates", "Single date", "Date range"],
            index=1,
        )
        selected_date: dt.date | None = None
        selected_date_range: tuple[dt.date, dt.date] | None = None
        if date_filter_mode == "Single date" and available_dates:
            default_date = dt.date.today() if dt.date.today() in available_dates else available_dates[-1]
            selected_date = st.date_input(
                "Day",
                value=default_date,
                min_value=available_dates[0],
                max_value=available_dates[-1],
            )
        elif date_filter_mode == "Date range" and available_dates:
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
        selected_team = st.selectbox(
            "Team",
            options=["All teams"] + available_teams,
            index=0,
        )

        min_dist = int(df["distance_ft"].min())
        max_dist = int(df["distance_ft"].max())
        selected_distance = st.slider(
            "Distance (ft)",
            min_value=min_dist,
            max_value=max_dist,
            value=(min_dist, max_dist),
            step=5,
        )
        selected_event = (
            st.selectbox(
                "Event",
                options=["All events"] + available_events,
                index=0,
            )
            if available_events
            else "All events"
        )

    filtered = df[
        (df["distance_ft"] >= selected_distance[0]) & (df["distance_ft"] <= selected_distance[1])
    ].copy()

    if date_filter_mode == "Single date" and selected_date is not None:
        filtered = filtered[filtered["game_date"] == selected_date]
    elif date_filter_mode == "Date range" and selected_date_range is not None:
        filtered = filtered[
            (filtered["game_date"] >= selected_date_range[0])
            & (filtered["game_date"] <= selected_date_range[1])
        ]
    if selected_team != "All teams":
        filtered = filtered[filtered["team_label"] == selected_team]
    if selected_event != "All events" and "event" in filtered.columns:
        filtered = filtered[filtered["event"].astype(str) == selected_event]

    available_players = sorted(filtered["player_name"].dropna().unique())
    with st.sidebar:
        selected_players = st.multiselect(
            "Player",
            options=available_players,
            default=[],
            help="Leave empty to include all players matching the other filters.",
        )

    if selected_players:
        filtered = filtered[filtered["player_name"].isin(selected_players)]

    if filtered.empty:
        st.warning("No batted balls match the current filter combination.")
        st.stop()

    table_column_map = [
        ("game_date", "Date"),
        ("team_label", "Team"),
        ("player_name", "Player"),
        ("event", "Event"),
        ("distance_ft", "Distance (ft)"),
        ("launch_angle_deg", "Launch Angle"),
        ("launch_speed_mph", "Launch Speed (mph)"),
        ("venue_name", "Ballpark"),
    ]
    table_cols = [raw for raw, _ in table_column_map if raw in filtered.columns]
    sorted_filtered = filtered.copy()
    sort_cols = [col for col in ["game_date", "team_label", "player_name"] if col in sorted_filtered.columns]
    if sort_cols:
        sorted_filtered = sorted_filtered.sort_values(sort_cols, kind="mergesort")
    sorted_filtered = sorted_filtered.reset_index(drop=True)
    table_df = sorted_filtered[table_cols].copy()
    rename_map = {raw: label for raw, label in table_column_map if raw in table_df.columns}
    table_df = table_df.rename(columns=rename_map)

    fig = build_chart(filtered)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download filtered CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="spring_training_2026_filtered.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()

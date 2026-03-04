from __future__ import annotations

import argparse
import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
MLB_TEAMS_URL = "https://statsapi.mlb.com/api/v1/teams"
MLB_GAME_FEED_URL = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"

DEFAULT_START_DATE = dt.date(2026, 2, 20)
DEFAULT_END_DATE = dt.date(2026, 3, 31)
DEFAULT_OUTPUT = Path("data/spring_training_2026_spray.parquet")

HTTP_HEADERS = {
    "User-Agent": "spring-training-spray-charts/1.0",
    "Accept": "application/json",
}

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 1.0


def parse_date(raw: str) -> dt.date:
    return dt.datetime.strptime(raw, "%Y-%m-%d").date()


def request_json(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=30)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                print(f"Failed request after {MAX_RETRIES} attempts: {url} ({exc})")
                return None
            sleep_for = RETRY_BACKOFF_SECONDS * attempt
            time.sleep(sleep_for)
    return None


def fetch_team_lookup(season: int) -> Dict[int, Dict[str, str]]:
    payload = request_json(
        MLB_TEAMS_URL,
        params={
            "sportId": 1,
            "season": season,
        },
    )
    teams = payload.get("teams", []) if payload else []

    lookup: Dict[int, Dict[str, str]] = {}
    for team in teams:
        team_id = team.get("id")
        if team_id is None:
            continue

        abbr = team.get("abbreviation")
        if not abbr:
            abbr = (team.get("fileCode") or "").upper()
        if not abbr:
            abbr = str(team_id)

        lookup[team_id] = {
            "name": team.get("name") or f"Team {team_id}",
            "abbr": abbr,
        }
    return lookup


def fetch_spring_games(season: int, start_date: dt.date, end_date: dt.date) -> List[Dict[str, Any]]:
    payload = request_json(
        MLB_SCHEDULE_URL,
        params={
            "sportId": 1,
            "season": season,
            "gameType": "S",
            "startDate": start_date.isoformat(),
            "endDate": end_date.isoformat(),
        },
    )

    if not payload:
        return []

    games: List[Dict[str, Any]] = []
    for date_block in payload.get("dates", []):
        game_date = date_block.get("date")
        for game in date_block.get("games", []):
            teams = game.get("teams", {})
            home_team = teams.get("home", {}).get("team", {})
            away_team = teams.get("away", {}).get("team", {})
            if not home_team or not away_team:
                continue

            games.append(
                {
                    "game_pk": game.get("gamePk"),
                    "game_date": game_date,
                    "game_datetime": game.get("gameDate"),
                    "game_status": game.get("status", {}).get("detailedState"),
                    "venue_name": (game.get("venue") or {}).get("name"),
                    "home_team_id": home_team.get("id"),
                    "away_team_id": away_team.get("id"),
                }
            )
    return games


def extract_hits_from_game(game: Dict[str, Any], team_lookup: Dict[int, Dict[str, str]]) -> List[Dict[str, Any]]:
    game_pk = game["game_pk"]
    payload = request_json(MLB_GAME_FEED_URL.format(game_pk=game_pk))
    if not payload:
        return []

    all_plays = payload.get("liveData", {}).get("plays", {}).get("allPlays", [])
    rows: List[Dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about", {})
        result = play.get("result", {})
        matchup = play.get("matchup", {})
        batter = matchup.get("batter", {})
        half_inning = str(about.get("halfInning", "")).lower()

        if half_inning == "top":
            batting_team_id = game["away_team_id"]
        elif half_inning == "bottom":
            batting_team_id = game["home_team_id"]
        else:
            batting_team_id = None

        team_info = team_lookup.get(batting_team_id or -1, {})
        at_bat_index = play.get("atBatIndex")

        for play_event in play.get("playEvents", []):
            hit_data = play_event.get("hitData") or {}
            details = play_event.get("details") or {}

            if not hit_data:
                continue

            if not (play_event.get("isInPlay") or details.get("isInPlay")):
                continue

            coordinates = hit_data.get("coordinates") or {}
            coord_x = coordinates.get("coordX")
            coord_y = coordinates.get("coordY")
            total_distance = hit_data.get("totalDistance")

            if coord_x is None or coord_y is None or total_distance is None:
                continue

            row = {
                "play_id": f"{game_pk}_{at_bat_index}_{play_event.get('playId') or play_event.get('index')}",
                "game_pk": game_pk,
                "game_date": game.get("game_date"),
                "game_datetime": game.get("game_datetime"),
                "game_status": game.get("game_status"),
                "venue_name": game.get("venue_name"),
                "inning": about.get("inning"),
                "half_inning": about.get("halfInning"),
                "team_id": batting_team_id,
                "team_name": team_info.get("name"),
                "team_abbr": team_info.get("abbr"),
                "player_id": batter.get("id"),
                "player_name": batter.get("fullName") or batter.get("name"),
                "event_type": result.get("eventType") or details.get("eventType"),
                "event": result.get("event") or details.get("description"),
                "description": result.get("description"),
                "distance_ft": total_distance,
                "launch_speed_mph": hit_data.get("launchSpeed"),
                "launch_angle_deg": hit_data.get("launchAngle"),
                "trajectory": hit_data.get("trajectory"),
                "hardness": hit_data.get("hardness"),
                "hit_location": hit_data.get("location"),
                "hc_x": coord_x,
                "hc_y": coord_y,
            }
            rows.append(row)

    return rows


def scrape_spring_training(
    season: int,
    start_date: dt.date,
    end_date: dt.date,
    max_workers: int,
) -> pd.DataFrame:
    team_lookup = fetch_team_lookup(season)
    if not team_lookup:
        raise RuntimeError("Unable to fetch MLB team metadata.")

    games = fetch_spring_games(season, start_date, end_date)
    if not games:
        raise RuntimeError("No spring training games returned for the selected date window.")

    print(f"Found {len(games)} spring training games. Fetching play-by-play feeds...")

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(extract_hits_from_game, game, team_lookup): game
            for game in games
            if game.get("game_pk") is not None
        }
        total = len(futures)
        for index, future in enumerate(as_completed(futures), start=1):
            game = futures[future]
            try:
                game_rows = future.result()
            except Exception as exc:
                print(f"Game {game.get('game_pk')} failed: {exc}")
                game_rows = []

            rows.extend(game_rows)
            if index % 20 == 0 or index == total:
                print(f"Processed {index}/{total} games; collected {len(rows)} batted balls so far.")

    if not rows:
        raise RuntimeError("No batted-ball rows were extracted from spring training feeds.")

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["play_id"])

    numeric_cols = [
        "distance_ft",
        "launch_speed_mph",
        "launch_angle_deg",
        "hc_x",
        "hc_y",
        "inning",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    df = df.dropna(subset=["game_date", "player_name", "team_id", "distance_ft", "hc_x", "hc_y"])
    df = df.sort_values(["game_date", "team_abbr", "player_name", "game_pk"]).reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape 2026 spring training spray chart data.")
    parser.add_argument("--season", type=int, default=2026, help="MLB season year.")
    parser.add_argument(
        "--start-date",
        type=parse_date,
        default=DEFAULT_START_DATE,
        help=f"Start date (YYYY-MM-DD). Default: {DEFAULT_START_DATE.isoformat()}",
    )
    parser.add_argument(
        "--end-date",
        type=parse_date,
        default=DEFAULT_END_DATE,
        help=f"End date (YYYY-MM-DD). Default: {DEFAULT_END_DATE.isoformat()}",
    )
    parser.add_argument("--max-workers", type=int, default=12, help="Concurrent feed fetch workers.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output parquet path.")
    parser.add_argument("--also-csv", action="store_true", help="Write an additional CSV file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    today = dt.date.today()
    if args.end_date > today:
        print(
            f"Requested end date {args.end_date.isoformat()} is in the future. "
            f"Using {today.isoformat()} instead."
        )
        args.end_date = today

    if args.start_date > args.end_date:
        raise ValueError("start-date must be less than or equal to end-date")

    df = scrape_spring_training(
        season=args.season,
        start_date=args.start_date,
        end_date=args.end_date,
        max_workers=args.max_workers,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_parquet(args.output, index=False)
        print(f"Wrote {len(df)} rows to {args.output}")
    except Exception as exc:
        fallback = args.output.with_suffix(".csv")
        print(f"Parquet write failed ({exc}). Writing CSV to {fallback} instead.")
        df.to_csv(fallback, index=False)
        print(f"Wrote {len(df)} rows to {fallback}")

    if args.also_csv:
        csv_path = args.output.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        print(f"Wrote CSV copy to {csv_path}")

    min_date = df["game_date"].min()
    max_date = df["game_date"].max()
    print(
        "Summary: "
        f"{len(df)} batted balls, "
        f"{df['player_name'].nunique()} players, "
        f"{df['team_id'].nunique()} teams, "
        f"{min_date} to {max_date}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

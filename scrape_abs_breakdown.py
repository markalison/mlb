from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

SAVANT_ABS_LEADERBOARD_URL = "https://baseballsavant.mlb.com/leaderboard/abs-challenges"
SAVANT_ABS_SERVICE_URL = "https://baseballsavant.mlb.com/leaderboard/services/abs/{row_id}"
MLB_GAME_FEED_URL = "https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"

DEFAULT_START_DATE = dt.date(2026, 2, 20)
DEFAULT_END_DATE = dt.date(2026, 3, 31)
DEFAULT_OUTPUT = Path("data/spring_training_2026_abs_challenges.parquet")

HTTP_HEADERS = {
    "User-Agent": "spring-training-abs-challenges/1.0",
    "Accept": "application/json, text/html;q=0.9,*/*;q=0.8",
}

MAX_RETRIES = 5
RETRY_BACKOFF_SECONDS = 1.0

MISS_TYPE_CALLED_STRIKE_OOZ = "Called Strike out of Zone"
MISS_TYPE_CALLED_BALL_IZ = "Called Ball in Zone"


def parse_date(raw: str) -> dt.date:
    return dt.datetime.strptime(raw, "%Y-%m-%d").date()


def request_text(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[str]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=30)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                print(f"Failed request after {MAX_RETRIES} attempts: {url} ({exc})")
                return None
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    return None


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
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except json.JSONDecodeError as exc:
            print(f"JSON decode error for {url}: {exc}")
            return None
    return None


def parse_abs_data_from_html(html: str) -> List[Dict[str, Any]]:
    match = re.search(
        r"const\s+absData\s*=\s*(\[[\s\S]*?\]);\s*const\s+selectedView",
        html,
        flags=re.MULTILINE,
    )
    if not match:
        return []
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return []


def fetch_abs_leaderboard_rows(
    season: int,
    challenge_type: str,
    game_type: str,
    level: str,
    min_chal: int,
) -> List[Dict[str, Any]]:
    html = request_text(
        SAVANT_ABS_LEADERBOARD_URL,
        params={
            "year": season,
            "challengeType": challenge_type,
            "gameType": game_type,
            "level": level,
            "minChal": min_chal,
        },
    )
    if not html:
        return []
    return parse_abs_data_from_html(html)


def fetch_abs_challenge_rows_for_id(
    row_id: str,
    season: int,
    challenge_type: str,
    game_type: str,
    level: str,
) -> List[Dict[str, Any]]:
    payload = request_json(
        SAVANT_ABS_SERVICE_URL.format(row_id=row_id),
        params={
            "year": season,
            "challengeType": challenge_type,
            "gameType": game_type,
            "level": level,
            "groupBy": "",
        },
    )
    if not payload:
        return []
    return payload.get("data", []) or []


def out_of_zone_region(px: float, pz: float, zone_left: float, zone_right: float, sz_bottom: float, sz_top: float) -> str:
    vertical = "High" if pz > sz_top else "Low" if pz < sz_bottom else ""
    horizontal = "Left" if px < zone_left else "Right" if px > zone_right else ""
    if vertical and horizontal:
        return f"{vertical}-{horizontal}"
    if vertical:
        return vertical
    if horizontal:
        return horizontal
    return "In Zone"


def get_home_plate_umpire(payload: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    officials = payload.get("liveData", {}).get("boxscore", {}).get("officials", [])
    for official in officials:
        if str(official.get("officialType", "")).lower() == "home plate":
            person = official.get("official", {}) or {}
            return person.get("id"), person.get("fullName")
    return None, None


def fetch_umpire_for_game(game_pk: int) -> Tuple[int, Optional[int], Optional[str]]:
    payload = request_json(MLB_GAME_FEED_URL.format(game_pk=game_pk))
    if not payload:
        return game_pk, None, None
    umpire_id, umpire_name = get_home_plate_umpire(payload)
    return game_pk, umpire_id, umpire_name


def build_challenge_rows(
    raw_rows: List[Dict[str, Any]],
    challenger_role: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in raw_rows:
        if bool(row.get("against")):
            continue

        game_pk = row.get("game_pk")
        play_id = row.get("play_id")
        if game_pk is None or play_id is None:
            continue

        original_is_strike = int(row.get("original_isStrike_ump") or 0) == 1
        is_overturned = int(row.get("is_challengeABS_overturned") or 0) == 1
        umpire_success = not is_overturned
        player_success = is_overturned

        width_inches = float(row.get("widthinches") or 17.0)
        zone_half_width_ft = width_inches / 24.0
        plate_x = row.get("plateX")
        plate_z = row.get("plateZ")
        sz_top = row.get("strikeZoneTop")
        sz_bottom = row.get("strikeZoneBottom")

        in_zone = None
        miss_type = ""
        miss_region = ""
        if plate_x is not None and plate_z is not None and sz_top is not None and sz_bottom is not None:
            px = float(plate_x)
            pz = float(plate_z)
            top = float(sz_top)
            bottom = float(sz_bottom)
            left = -zone_half_width_ft
            right = zone_half_width_ft
            in_zone = left <= px <= right and bottom <= pz <= top

            if is_overturned:
                if original_is_strike:
                    miss_type = MISS_TYPE_CALLED_STRIKE_OOZ
                    miss_region = out_of_zone_region(px, pz, left, right, bottom, top)
                else:
                    miss_type = MISS_TYPE_CALLED_BALL_IZ
                    miss_region = "In Zone"

        challenge_id = f"{game_pk}_{play_id}_{challenger_role}"
        out.append(
            {
                "challenge_id": challenge_id,
                "game_pk": game_pk,
                "play_id": play_id,
                "game_date": row.get("game_date"),
                "year": row.get("year"),
                "challenger_role": challenger_role,
                "challenger_player_id": row.get("id"),
                "challenger_player_name": row.get("name") or row.get("batter_name") or row.get("catcher_name"),
                "player_success": bool(player_success),
                "umpire_success": bool(umpire_success),
                "is_overturned": bool(is_overturned),
                "original_is_strike_ump": bool(original_is_strike),
                "original_call": "Called Strike" if original_is_strike else "Called Ball",
                "final_call": ("Called Ball" if original_is_strike else "Called Strike") if is_overturned else ("Called Strike" if original_is_strike else "Called Ball"),
                "miss_type": miss_type,
                "miss_region": miss_region,
                "in_zone": in_zone,
                "plate_x": plate_x,
                "plate_z": plate_z,
                "strike_zone_top": sz_top,
                "strike_zone_bottom": sz_bottom,
                "zone_half_width_ft": zone_half_width_ft,
                "edge_dist_in": row.get("edge_dist_calc"),
                "challenge_prob": row.get("sz_challenge_prob"),
                "pre_ball_count": row.get("pre_ball_count"),
                "pre_strike_count": row.get("pre_strike_count"),
                "inning": row.get("event_inning"),
                "outs": row.get("outs"),
                "bat_score": row.get("bat_score"),
                "fld_score": row.get("fld_score"),
                "batter_name": row.get("batter_name"),
                "catcher_name": row.get("catcher_name"),
                "pitcher_name": row.get("pitcher_name"),
                "bat_team_id": row.get("bat_team_id"),
                "bat_team_abbr": row.get("bat_team_abbr"),
                "fld_team_id": row.get("fld_team_id"),
                "fld_team_abbr": row.get("fld_team_abbr"),
                "challenger_team_id": row.get("player_team"),
                "challenger_team_abbr": row.get("player_team_abbr"),
                "opponent_team_id": row.get("opp_team"),
                "opponent_team_abbr": row.get("opp_team_abbr"),
                "player_play_key": row.get("player_play_key"),
            }
        )
    return out


def scrape_abs_challenges(
    season: int,
    start_date: dt.date,
    end_date: dt.date,
    game_type: str,
    level: str,
    min_chal: int,
    max_workers: int,
) -> pd.DataFrame:
    challenge_types = ["batter", "catcher"]
    leaderboard_rows: List[Tuple[str, Dict[str, Any]]] = []
    for challenge_type in challenge_types:
        rows = fetch_abs_leaderboard_rows(
            season=season,
            challenge_type=challenge_type,
            game_type=game_type,
            level=level,
            min_chal=min_chal,
        )
        valid_rows = [r for r in rows if str(r.get("uniqueId") or "").strip()]
        leaderboard_rows.extend((challenge_type, r) for r in valid_rows)
        print(f"{challenge_type}: {len(valid_rows)} leaderboard rows.")

    if not leaderboard_rows:
        raise RuntimeError("No ABS leaderboard rows were found.")

    detail_jobs: List[Tuple[str, str]] = []
    seen_ids: set[Tuple[str, str]] = set()
    for challenge_type, row in leaderboard_rows:
        row_id = str(row.get("uniqueId"))
        key = (challenge_type, row_id)
        if key in seen_ids:
            continue
        seen_ids.add(key)
        detail_jobs.append(key)

    all_rows: List[Dict[str, Any]] = []
    print(f"Fetching ABS challenge details for {len(detail_jobs)} rows...")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                fetch_abs_challenge_rows_for_id,
                row_id=row_id,
                season=season,
                challenge_type=challenge_type,
                game_type=game_type,
                level=level,
            ): (challenge_type, row_id)
            for challenge_type, row_id in detail_jobs
        }
        total = len(futures)
        for idx, future in enumerate(as_completed(futures), start=1):
            challenge_type, row_id = futures[future]
            try:
                rows = future.result()
            except Exception as exc:
                print(f"Detail fetch failed for {challenge_type}:{row_id}: {exc}")
                rows = []
            all_rows.extend(build_challenge_rows(rows, challenge_type))
            if idx % 50 == 0 or idx == total:
                print(f"Processed {idx}/{total} detail calls; {len(all_rows)} raw challenge rows.")

    if not all_rows:
        raise RuntimeError("No challenge rows were extracted.")

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["challenge_id"])
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    df = df.dropna(subset=["game_date", "game_pk", "play_id"])

    df = df[(df["game_date"] >= start_date) & (df["game_date"] <= end_date)].copy()
    if df.empty:
        raise RuntimeError("No ABS challenge rows remain after date filtering.")

    game_pks = sorted({int(g) for g in df["game_pk"].dropna().tolist()})
    print(f"Fetching home-plate umpires for {len(game_pks)} games...")
    umpire_map: Dict[int, Tuple[Optional[int], Optional[str]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_umpire_for_game, game_pk): game_pk for game_pk in game_pks}
        total = len(futures)
        for idx, future in enumerate(as_completed(futures), start=1):
            game_pk = futures[future]
            try:
                gpk, ump_id, ump_name = future.result()
            except Exception as exc:
                print(f"Umpire fetch failed for game {game_pk}: {exc}")
                gpk, ump_id, ump_name = game_pk, None, None
            umpire_map[int(gpk)] = (ump_id, ump_name)
            if idx % 40 == 0 or idx == total:
                print(f"Processed {idx}/{total} game feeds for umpires.")

    df["game_pk"] = pd.to_numeric(df["game_pk"], errors="coerce").astype("Int64")
    df["umpire_id"] = df["game_pk"].map(lambda x: umpire_map.get(int(x), (None, None))[0] if pd.notna(x) else None)
    df["umpire_name"] = df["game_pk"].map(lambda x: umpire_map.get(int(x), (None, None))[1] if pd.notna(x) else None)
    df["umpire_name"] = df["umpire_name"].fillna("Unknown Umpire")

    numeric_cols = [
        "plate_x",
        "plate_z",
        "strike_zone_top",
        "strike_zone_bottom",
        "zone_half_width_ft",
        "edge_dist_in",
        "challenge_prob",
        "pre_ball_count",
        "pre_strike_count",
        "inning",
        "outs",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["game_date", "challenger_team_abbr", "challenger_player_name", "game_pk"]).reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape spring training ABS challenge-only data from Baseball Savant.")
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
    parser.add_argument("--level", default="mlb", help="ABS leaderboard level (default: mlb).")
    parser.add_argument("--game-type", default="spring", help="ABS gameType (default: spring).")
    parser.add_argument("--min-chal", type=int, default=1, help="Minimum challenges for leaderboard rows.")
    parser.add_argument("--max-workers", type=int, default=12, help="Concurrent request workers.")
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

    df = scrape_abs_challenges(
        season=args.season,
        start_date=args.start_date,
        end_date=args.end_date,
        game_type=args.game_type,
        level=args.level,
        min_chal=args.min_chal,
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

    print(
        "Summary: "
        f"{len(df)} challenge rows, "
        f"{df['challenger_player_name'].nunique()} challengers, "
        f"{df['umpire_name'].nunique()} umpires, "
        f"{df['game_date'].min()} to {df['game_date'].max()}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

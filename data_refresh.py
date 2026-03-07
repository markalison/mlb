from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from scrape_spring_training import DEFAULT_START_DATE as SPRAY_START_DATE
from scrape_spring_training import scrape_spring_training

AUTO_REFRESH_INTERVAL = "5m"
DATA_STALE_AFTER_SECONDS = 15 * 60
LOOKBACK_DAYS = 2
LOCK_STALE_AFTER_SECONDS = 60 * 60
DEFAULT_SEASON = 2026
DEFAULT_MAX_WORKERS = 8


@dataclass(frozen=True)
class RefreshStatus:
    path: Path
    last_modified: dt.datetime | None
    refreshed: bool = False
    refresh_in_progress: bool = False
    error: str | None = None


def ensure_spray_data(
    output_path: Path,
    *,
    force: bool = False,
    season: int = DEFAULT_SEASON,
    max_age_seconds: int = DATA_STALE_AFTER_SECONDS,
    lookback_days: int = LOOKBACK_DAYS,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> RefreshStatus:
    return _ensure_data_fresh(
        output_path=output_path,
        force=force,
        max_age_seconds=max_age_seconds,
        refresh_fn=lambda path: _refresh_spray_file(
            path,
            season=season,
            lookback_days=lookback_days,
            max_workers=max_workers,
        ),
    )


def get_file_signature(path: Path) -> tuple[int, int]:
    if not path.exists():
        return (0, 0)
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


def _ensure_data_fresh(
    output_path: Path,
    *,
    force: bool,
    max_age_seconds: int,
    refresh_fn,
) -> RefreshStatus:
    last_modified = _last_modified(output_path)
    if not force and output_path.exists() and not _is_stale(output_path, max_age_seconds):
        return RefreshStatus(path=output_path, last_modified=last_modified)

    lock_path = _lock_path(output_path)
    if not _acquire_lock(lock_path):
        return RefreshStatus(
            path=output_path,
            last_modified=last_modified,
            refresh_in_progress=True,
        )

    try:
        if not force and output_path.exists() and not _is_stale(output_path, max_age_seconds):
            return RefreshStatus(path=output_path, last_modified=_last_modified(output_path))
        refresh_fn(output_path)
        return RefreshStatus(
            path=output_path,
            last_modified=_last_modified(output_path),
            refreshed=True,
        )
    except Exception as exc:
        return RefreshStatus(
            path=output_path,
            last_modified=_last_modified(output_path),
            error=str(exc),
        )
    finally:
        _release_lock(lock_path)


def _refresh_spray_file(
    output_path: Path,
    *,
    season: int,
    lookback_days: int,
    max_workers: int,
) -> None:
    today = dt.date.today()
    existing = _read_frame(output_path)
    refresh_start = _compute_refresh_start(existing, SPRAY_START_DATE, lookback_days, today)
    fresh = scrape_spring_training(
        season=season,
        start_date=refresh_start,
        end_date=today,
        max_workers=max_workers,
    )
    merged = _merge_recent_window(
        existing=existing,
        fresh=fresh,
        refresh_start=refresh_start,
        dedupe_key="play_id",
        sort_columns=("game_date", "team_abbr", "player_name", "game_pk"),
    )
    _write_frame(merged, output_path)


def _compute_refresh_start(
    existing: pd.DataFrame,
    season_start: dt.date,
    lookback_days: int,
    today: dt.date,
) -> dt.date:
    if existing.empty or "game_date" not in existing.columns:
        return min(season_start, today)

    existing_dates = pd.to_datetime(existing["game_date"], errors="coerce")
    latest_value = existing_dates.max()
    if pd.isna(latest_value):
        return min(season_start, today)

    latest_date = latest_value.date()
    baseline = min(latest_date, today)
    refresh_start = baseline - dt.timedelta(days=lookback_days)
    return max(season_start, refresh_start)


def _merge_recent_window(
    existing: pd.DataFrame,
    fresh: pd.DataFrame,
    *,
    refresh_start: dt.date,
    dedupe_key: str,
    sort_columns: tuple[str, ...],
) -> pd.DataFrame:
    if existing.empty:
        merged = fresh.copy()
    else:
        existing_dates = pd.to_datetime(existing.get("game_date"), errors="coerce")
        retained = existing[(existing_dates.dt.date < refresh_start) | existing_dates.isna()].copy()
        merged = pd.concat([retained, fresh], ignore_index=True, sort=False)

    if dedupe_key in merged.columns:
        merged = merged.drop_duplicates(subset=[dedupe_key], keep="last")

    valid_sort_columns = [col for col in sort_columns if col in merged.columns]
    if valid_sort_columns:
        merged = merged.sort_values(valid_sort_columns, kind="mergesort")
    return merged.reset_index(drop=True)


def _read_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _write_frame(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False)
        return
    df.to_parquet(output_path, index=False)


def _is_stale(path: Path, max_age_seconds: int) -> bool:
    if not path.exists():
        return True
    last_modified = _last_modified(path)
    if last_modified is None:
        return True
    age_seconds = (dt.datetime.now(dt.timezone.utc) - last_modified.astimezone(dt.timezone.utc)).total_seconds()
    return age_seconds >= max_age_seconds


def _last_modified(path: Path) -> dt.datetime | None:
    if not path.exists():
        return None
    return dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc).astimezone()


def _lock_path(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.lock")


def _acquire_lock(lock_path: Path) -> bool:
    for _ in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if _is_lock_stale(lock_path):
                _release_lock(lock_path)
                continue
            return False
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()}\n{dt.datetime.now(dt.timezone.utc).isoformat()}\n")
            return True
    return False


def _is_lock_stale(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    age_seconds = dt.datetime.now().timestamp() - lock_path.stat().st_mtime
    return age_seconds >= LOCK_STALE_AFTER_SECONDS


def _release_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass

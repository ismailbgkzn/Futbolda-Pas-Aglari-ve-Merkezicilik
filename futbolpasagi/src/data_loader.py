from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from statsbombpy import sb

try:
    from statsbombpy.api_client import NoAuthWarning

    warnings.filterwarnings("ignore", category=NoAuthWarning)
except ImportError:
    pass

from src.config import (
    CACHE_DIR,
    get_tournament_by_name,
    validate_competition_season,
)

logger = logging.getLogger(__name__)

_JSON_COLS_META_KEY = b"pass_network_json_columns"
_LIST_COORD_COLUMNS = (
    "location",
    "pass_end_location",
    "carry_end_location",
    "shot_end_location",
    "goalkeeper_end_location",
)


def get_matches_cache_path(competition_id: int, season_id: int) -> Path:
    validate_competition_season(competition_id, season_id)
    return CACHE_DIR / f"matches_{int(competition_id)}_{int(season_id)}.parquet"


def get_events_cache_path(match_id: int) -> Path:
    if int(match_id) <= 0:
        raise ValueError(f"Geçersiz match_id: {match_id}")
    return CACHE_DIR / f"events_{int(match_id)}.parquet"


def is_matches_cached(competition_id: int, season_id: int) -> bool:
    path = get_matches_cache_path(competition_id, season_id)
    return path.exists() and path.stat().st_size > 0


def is_events_cached(match_id: int) -> bool:
    path = get_events_cache_path(match_id)
    return path.exists() and path.stat().st_size > 0


def _contains_nested_dict(series: pd.Series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return False
    for val in non_null.head(50):
        if isinstance(val, dict):
            return True
        if isinstance(val, (list, tuple)) and any(isinstance(x, dict) for x in val):
            return True
    return False


def _is_null_like(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, tuple, dict, np.ndarray)):
        return False
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _write_parquet_safe(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    work_df = df.copy()
    json_encoded_cols: list[str] = []

    for col in work_df.columns:
        if work_df[col].dtype == "object":
            needs_json = _contains_nested_dict(work_df[col])
            if not needs_json:
                try:
                    pa.Array.from_pandas(work_df[col])
                except (pa.ArrowException, TypeError, ValueError):
                    needs_json = True

            if needs_json:
                work_df[col] = work_df[col].map(
                    lambda v: None
                    if _is_null_like(v)
                    else json.dumps(
                        v.tolist() if isinstance(v, np.ndarray) else v,
                        ensure_ascii=False,
                        default=str,
                    )
                )
                json_encoded_cols.append(col)

    table = pa.Table.from_pandas(work_df, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[_JSON_COLS_META_KEY] = json.dumps(json_encoded_cols).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    tmp_path = target_path.with_suffix(".tmp.parquet")
    try:
        pq.write_table(table, tmp_path, compression="snappy")
        tmp_path.replace(target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _read_parquet_safe(source_path: Path) -> pd.DataFrame:
    table = pq.read_table(source_path)
    meta = table.schema.metadata or {}
    json_cols: list[str] = []
    if _JSON_COLS_META_KEY in meta:
        try:
            json_cols = json.loads(meta[_JSON_COLS_META_KEY].decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            json_cols = []

    df = table.to_pandas()

    for col in json_cols:
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: json.loads(v) if isinstance(v, str) else None
            )

    for col in _LIST_COORD_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: v.tolist() if isinstance(v, np.ndarray) else v
            )

    return df


def load_matches(
    competition_id: int,
    season_id: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    tournament_name = validate_competition_season(competition_id, season_id)
    cache_path = get_matches_cache_path(competition_id, season_id)

    if not force_refresh and cache_path.exists() and cache_path.stat().st_size > 0:
        logger.info("Maç listesi yerel önbellekten okunuyor: %s", cache_path.name)
        matches_df = _read_parquet_safe(cache_path)
    else:
        logger.info(
            "%s maç listesi StatsBomb Open Data kaynağından çekiliyor...",
            tournament_name,
        )
        matches_df = sb.matches(
            competition_id=int(competition_id),
            season_id=int(season_id),
        )
        if matches_df is None or matches_df.empty:
            raise RuntimeError(
                f"{tournament_name} (competition_id={competition_id}, "
                f"season_id={season_id}) için StatsBomb verisi boş döndü."
            )
        _write_parquet_safe(matches_df, cache_path)
        logger.info("Maç listesi önbelleğe kaydedildi: %s", cache_path)

    sort_cols = [c for c in ("match_date", "kick_off", "match_id") if c in matches_df.columns]
    if sort_cols:
        matches_df = matches_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    return matches_df


def load_tournament_matches(
    tournament_name: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cfg = get_tournament_by_name(tournament_name)
    return load_matches(
        competition_id=cfg["competition_id"],
        season_id=cfg["season_id"],
        force_refresh=force_refresh,
    )


def load_match_events(
    match_id: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_path = get_events_cache_path(match_id)

    if not force_refresh and cache_path.exists() and cache_path.stat().st_size > 0:
        logger.info("Maç olayları yerel önbellekten okunuyor: %s", cache_path.name)
        events_df = _read_parquet_safe(cache_path)
    else:
        logger.info(
            "match_id=%s olay verileri StatsBomb Open Data kaynağından çekiliyor...",
            match_id,
        )
        events_df = sb.events(match_id=int(match_id))
        if events_df is None or events_df.empty:
            raise RuntimeError(f"match_id={match_id} için olay (event) verisi bulunamadı.")
        if "index" in events_df.columns:
            events_df = events_df.sort_values("index", kind="mergesort").reset_index(drop=True)
        _write_parquet_safe(events_df, cache_path)
        logger.info("Maç olayları önbelleğe kaydedildi: %s", cache_path)

    if "index" in events_df.columns:
        events_df = events_df.sort_values("index", kind="mergesort").reset_index(drop=True)

    return events_df


def get_cache_summary() -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    match_lists = list(CACHE_DIR.glob("matches_*.parquet"))
    event_files = list(CACHE_DIR.glob("events_*.parquet"))
    total_bytes = sum(f.stat().st_size for f in (*match_lists, *event_files))
    return {
        "cache_dir": str(CACHE_DIR),
        "cached_tournaments": len(match_lists),
        "cached_matches": len(event_files),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
    }

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import PITCH_LENGTH, PITCH_WIDTH

_NAME_PARTICLES = {
    "de",
    "da",
    "do",
    "dos",
    "das",
    "di",
    "del",
    "della",
    "van",
    "von",
    "der",
    "den",
    "al",
    "el",
    "la",
    "le",
    "mac",
    "mc",
    "ben",
    "bin",
    "st",
    "st.",
}


@dataclass
class PreprocessedPassData:
    team_name: str
    formation: str
    cutoff_minute: int
    cutoff_second: int
    cutoff_index: int
    has_substitution: bool
    first_sub_off: str | None
    first_sub_on: str | None
    starting_xi_df: pd.DataFrame
    passes_df: pd.DataFrame
    player_positions_df: pd.DataFrame
    pass_pairs_df: pd.DataFrame


def format_formation(raw_formation: Any) -> str:
    if raw_formation is None or (isinstance(raw_formation, float) and np.isnan(raw_formation)):
        return "Bilinmiyor"
    digits = str(raw_formation).strip().replace(".0", "")
    if digits.isdigit() and len(digits) >= 3:
        return "-".join(list(digits))
    return digits or "Bilinmiyor"


def format_player_short_name(full_name: str) -> str:
    tokens = [t for t in str(full_name).strip().split() if t]
    if not tokens:
        return "Bilinmiyor"
    if len(tokens) == 1:
        return tokens[0]

    first_initial = f"{tokens[0][0]}."

    if len(tokens) == 2:
        return f"{first_initial} {tokens[1]}"

    for idx in range(1, len(tokens) - 1):
        if tokens[idx].lower() in _NAME_PARTICLES:
            surname = f"{tokens[idx]} {tokens[idx + 1]}"
            return f"{first_initial} {surname}"

    if len(tokens) >= 4:
        return f"{first_initial} {tokens[2]}"

    return f"{first_initial} {tokens[-1]}"


def _build_unique_short_names(df: pd.DataFrame) -> list[str]:
    raw_names = [format_player_short_name(name) for name in df["player"]]
    counts: dict[str, int] = {}
    for name in raw_names:
        counts[name] = counts.get(name, 0) + 1

    unique_names: list[str] = []
    for name, (_, row) in zip(raw_names, df.iterrows()):
        if counts[name] > 1:
            jersey = row.get("jersey_number", 0)
            tokens = str(row["player"]).strip().split()
            prefix = tokens[0] if tokens else name
            unique_names.append(f"{prefix} (#{jersey})" if jersey else f"{prefix} {name.split()[-1]}")
        else:
            unique_names.append(name)
    return unique_names


def extract_starting_xi(events_df: pd.DataFrame, team_name: str) -> tuple[pd.DataFrame, str]:
    xi_rows = events_df[
        (events_df["type"] == "Starting XI") & (events_df["team"] == team_name)
    ]

    records: list[dict[str, Any]] = []
    formation_str = "Bilinmiyor"

    if not xi_rows.empty and "tactics" in xi_rows.columns:
        tactics = xi_rows.iloc[0]["tactics"]
        if isinstance(tactics, dict):
            formation_str = format_formation(tactics.get("formation"))
            lineup = tactics.get("lineup", [])
            if isinstance(lineup, list):
                for entry in lineup:
                    if not isinstance(entry, dict):
                        continue
                    player_info = entry.get("player") or {}
                    pos_info = entry.get("position") or {}
                    player_name = player_info.get("name")
                    if player_name:
                        records.append(
                            {
                                "player": str(player_name),
                                "player_id": int(player_info.get("id", 0) or 0),
                                "jersey_number": int(entry.get("jersey_number", 0) or 0),
                                "position": str(pos_info.get("name", "Unknown")),
                            }
                        )

    if not records:
        cutoff = get_first_substitution_cutoff(events_df, team_name)
        team_ev = events_df[
            (events_df["team"] == team_name)
            & (events_df["index"] < cutoff["cutoff_index"])
            & (events_df["player"].notna())
        ]
        for idx, (p_name, grp) in enumerate(team_ev.groupby("player", sort=False), start=1):
            p_id = grp["player_id"].dropna().iloc[0] if "player_id" in grp.columns and not grp["player_id"].dropna().empty else 0
            pos = grp["position"].dropna().iloc[0] if "position" in grp.columns and not grp["position"].dropna().empty else "Unknown"
            records.append(
                {
                    "player": str(p_name),
                    "player_id": int(p_id),
                    "jersey_number": idx,
                    "position": str(pos),
                }
            )

    xi_df = pd.DataFrame(records)
    if not xi_df.empty:
        xi_df["short_name"] = _build_unique_short_names(xi_df)
    else:
        xi_df = pd.DataFrame(
            columns=["player", "player_id", "jersey_number", "position", "short_name"]
        )

    return xi_df, formation_str


def get_first_substitution_cutoff(
    events_df: pd.DataFrame,
    team_name: str,
) -> dict[str, Any]:
    sorted_df = (
        events_df.sort_values("index", kind="mergesort")
        if "index" in events_df.columns
        else events_df
    )

    team_subs = sorted_df[
        (sorted_df["team"] == team_name) & (sorted_df["type"] == "Substitution")
    ]

    if not team_subs.empty:
        first_sub = team_subs.iloc[0]
        cutoff_index = int(first_sub["index"])
        cutoff_minute = int(first_sub["minute"]) if pd.notna(first_sub.get("minute")) else 90
        cutoff_second = int(first_sub["second"]) if pd.notna(first_sub.get("second")) else 0
        sub_off = str(first_sub["player"]) if pd.notna(first_sub.get("player")) else None
        sub_on = (
            str(first_sub["substitution_replacement"])
            if "substitution_replacement" in first_sub
            and pd.notna(first_sub.get("substitution_replacement"))
            else None
        )
        return {
            "has_substitution": True,
            "cutoff_index": cutoff_index,
            "cutoff_minute": cutoff_minute,
            "cutoff_second": cutoff_second,
            "first_sub_off": sub_off,
            "first_sub_on": sub_on,
        }

    max_index = int(sorted_df["index"].max()) + 1 if "index" in sorted_df.columns and not sorted_df.empty else 10**9
    max_minute = int(sorted_df["minute"].max()) if "minute" in sorted_df.columns and not sorted_df.empty else 90
    return {
        "has_substitution": False,
        "cutoff_index": max_index,
        "cutoff_minute": max_minute,
        "cutoff_second": 0,
        "first_sub_off": None,
        "first_sub_on": None,
    }


def _unpack_xy(coord: Any) -> tuple[float, float] | None:
    if isinstance(coord, (list, tuple, np.ndarray)) and len(coord) >= 2:
        try:
            x_val = float(coord[0])
            y_val = float(coord[1])
            if np.isnan(x_val) or np.isnan(y_val):
                return None
            x_clamped = float(np.clip(x_val, 0.0, PITCH_LENGTH))
            y_clamped = float(np.clip(y_val, 0.0, PITCH_WIDTH))
            return x_clamped, y_clamped
        except (TypeError, ValueError):
            return None
    return None


CHRONOLOGICAL_PASS_COLUMNS: tuple[str, ...] = (
    "possession",
    "minute",
    "second",
    "index",
    "player",
    "pass_recipient",
    "x",
    "y",
    "end_x",
    "end_y",
    "pass_length",
    "pass_type",
)


def extract_completed_passes(
    events_df: pd.DataFrame,
    team_name: str,
    cutoff_index: int,
    allowed_players: set[str] | None = None,
    exclude_throw_ins: bool = False,
) -> pd.DataFrame:
    mask = (
        (events_df["team"] == team_name)
        & (events_df["type"] == "Pass")
        & (events_df["index"] < int(cutoff_index))
    )
    passes = events_df.loc[mask].copy()

    if passes.empty:
        return pd.DataFrame(columns=list(CHRONOLOGICAL_PASS_COLUMNS))

    if "pass_outcome" in passes.columns:
        passes = passes[passes["pass_outcome"].isna()]
    if "pass_recipient" in passes.columns:
        passes = passes[passes["pass_recipient"].notna()]
    else:
        return pd.DataFrame(columns=list(CHRONOLOGICAL_PASS_COLUMNS))

    passes = passes[passes["player"].notna()]
    passes = passes[passes["player"] != passes["pass_recipient"]]

    if exclude_throw_ins and "pass_type" in passes.columns:
        passes = passes[passes["pass_type"] != "Throw-in"]

    if allowed_players:
        passes = passes[
            passes["player"].isin(allowed_players)
            & passes["pass_recipient"].isin(allowed_players)
        ]

    if passes.empty:
        return pd.DataFrame(columns=list(CHRONOLOGICAL_PASS_COLUMNS))

    start_coords = passes["location"].map(_unpack_xy) if "location" in passes.columns else pd.Series([None] * len(passes), index=passes.index)
    end_coords = (
        passes["pass_end_location"].map(_unpack_xy)
        if "pass_end_location" in passes.columns
        else pd.Series([None] * len(passes), index=passes.index)
    )

    valid_mask = start_coords.notna() & end_coords.notna()
    passes = passes.loc[valid_mask].copy()
    if passes.empty:
        return pd.DataFrame(columns=list(CHRONOLOGICAL_PASS_COLUMNS))

    start_coords = start_coords.loc[valid_mask]
    end_coords = end_coords.loc[valid_mask]

    passes["x"] = [c[0] for c in start_coords]
    passes["y"] = [c[1] for c in start_coords]
    passes["end_x"] = [c[0] for c in end_coords]
    passes["end_y"] = [c[1] for c in end_coords]

    for int_col in ("possession", "minute", "second", "index"):
        if int_col not in passes.columns:
            passes[int_col] = 0
        else:
            passes[int_col] = pd.to_numeric(passes[int_col], errors="coerce").fillna(0).astype(int)

    passes["player"] = passes["player"].astype(str)
    passes["pass_recipient"] = passes["pass_recipient"].astype(str)

    if "pass_length" not in passes.columns:
        passes["pass_length"] = np.hypot(
            passes["end_x"] - passes["x"],
            passes["end_y"] - passes["y"],
        )
    else:
        passes["pass_length"] = pd.to_numeric(passes["pass_length"], errors="coerce").fillna(
            np.hypot(passes["end_x"] - passes["x"], passes["end_y"] - passes["y"])
        )

    if "pass_type" not in passes.columns:
        passes["pass_type"] = None

    sort_cols = (
        ["period", "minute", "second", "index"]
        if "period" in passes.columns
        else ["index", "minute", "second"]
    )
    return passes.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def compute_player_positions(
    starting_xi_df: pd.DataFrame,
    passes_df: pd.DataFrame,
    events_df: pd.DataFrame,
    team_name: str,
    cutoff_index: int,
) -> pd.DataFrame:
    if starting_xi_df.empty:
        return pd.DataFrame(
            columns=[
                "player",
                "player_id",
                "jersey_number",
                "position",
                "short_name",
                "avg_x",
                "avg_y",
                "passes_made",
                "passes_received",
                "total_involvement",
            ]
        )

    made_stats = (
        passes_df.groupby("player")
        .agg(
            made_x=("x", "mean"),
            made_y=("y", "mean"),
            passes_made=("x", "count"),
        )
        if not passes_df.empty
        else pd.DataFrame(columns=["made_x", "made_y", "passes_made"])
    )

    recv_stats = (
        passes_df.groupby("pass_recipient")
        .agg(
            recv_x=("end_x", "mean"),
            recv_y=("end_y", "mean"),
            passes_received=("end_x", "count"),
        )
        if not passes_df.empty
        else pd.DataFrame(columns=["recv_x", "recv_y", "passes_received"])
    )

    team_touches = events_df[
        (events_df["team"] == team_name)
        & (events_df["index"] < int(cutoff_index))
        & (events_df["player"].notna())
    ].copy()
    fallback_xy: dict[str, tuple[float, float]] = {}
    if not team_touches.empty and "location" in team_touches.columns:
        team_touches["_xy"] = team_touches["location"].map(_unpack_xy)
        valid_touches = team_touches[team_touches["_xy"].notna()]
        for p_name, grp in valid_touches.groupby("player"):
            xs = [c[0] for c in grp["_xy"]]
            ys = [c[1] for c in grp["_xy"]]
            fallback_xy[str(p_name)] = (float(np.mean(xs)), float(np.mean(ys)))

    rows: list[dict[str, Any]] = []
    for _, p_row in starting_xi_df.iterrows():
        player_name = str(p_row["player"])
        p_made = int(made_stats.loc[player_name, "passes_made"]) if player_name in made_stats.index else 0
        p_recv = int(recv_stats.loc[player_name, "passes_received"]) if player_name in recv_stats.index else 0

        if p_made > 0:
            avg_x = float(made_stats.loc[player_name, "made_x"])
            avg_y = float(made_stats.loc[player_name, "made_y"])
        elif p_recv > 0:
            avg_x = float(recv_stats.loc[player_name, "recv_x"])
            avg_y = float(recv_stats.loc[player_name, "recv_y"])
        elif player_name in fallback_xy:
            avg_x, avg_y = fallback_xy[player_name]
        else:
            avg_x, avg_y = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0

        rows.append(
            {
                "player": player_name,
                "player_id": int(p_row.get("player_id", 0)),
                "jersey_number": int(p_row.get("jersey_number", 0)),
                "position": str(p_row.get("position", "Unknown")),
                "short_name": str(p_row.get("short_name", format_player_short_name(player_name))),
                "avg_x": round(avg_x, 2),
                "avg_y": round(avg_y, 2),
                "passes_made": p_made,
                "passes_received": p_recv,
                "total_involvement": p_made + p_recv,
            }
        )

    return pd.DataFrame(rows)


def aggregate_pass_pairs(
    passes_df: pd.DataFrame,
    player_positions_df: pd.DataFrame,
) -> pd.DataFrame:
    if passes_df.empty:
        return pd.DataFrame(
            columns=[
                "passer",
                "recipient",
                "pass_count",
                "avg_pass_length",
                "x",
                "y",
                "end_x",
                "end_y",
            ]
        )

    pairs = (
        passes_df.groupby(["player", "pass_recipient"], as_index=False)
        .agg(
            pass_count=("index", "count"),
            avg_pass_length=("pass_length", "mean"),
        )
        .rename(columns={"player": "passer", "pass_recipient": "recipient"})
    )

    pos_lookup = player_positions_df.set_index("player")[["avg_x", "avg_y"]].to_dict("index")

    pairs["x"] = pairs["passer"].map(lambda p: pos_lookup.get(p, {}).get("avg_x", 60.0))
    pairs["y"] = pairs["passer"].map(lambda p: pos_lookup.get(p, {}).get("avg_y", 40.0))
    pairs["end_x"] = pairs["recipient"].map(lambda p: pos_lookup.get(p, {}).get("avg_x", 60.0))
    pairs["end_y"] = pairs["recipient"].map(lambda p: pos_lookup.get(p, {}).get("avg_y", 40.0))
    pairs["avg_pass_length"] = pairs["avg_pass_length"].round(2)

    return pairs.sort_values("pass_count", ascending=False, kind="mergesort").reset_index(drop=True)


def preprocess_team_passes(
    events_df: pd.DataFrame,
    team_name: str,
    exclude_throw_ins: bool = False,
) -> PreprocessedPassData:
    if events_df is None or events_df.empty:
        raise ValueError("Boş olay (events) DataFrame'i işlenemez.")

    available_teams = set(events_df["team"].dropna().unique()) if "team" in events_df.columns else set()
    if team_name not in available_teams:
        raise ValueError(
            f"'{team_name}' takımı maç verisinde bulunamadı. Mevcut takımlar: {sorted(available_teams)}"
        )

    starting_xi_df, formation = extract_starting_xi(events_df, team_name)
    cutoff_info = get_first_substitution_cutoff(events_df, team_name)
    allowed_players = set(starting_xi_df["player"].tolist()) if not starting_xi_df.empty else None

    passes_df = extract_completed_passes(
        events_df=events_df,
        team_name=team_name,
        cutoff_index=cutoff_info["cutoff_index"],
        allowed_players=allowed_players,
        exclude_throw_ins=exclude_throw_ins,
    )

    player_positions_df = compute_player_positions(
        starting_xi_df=starting_xi_df,
        passes_df=passes_df,
        events_df=events_df,
        team_name=team_name,
        cutoff_index=cutoff_info["cutoff_index"],
    )

    pass_pairs_df = aggregate_pass_pairs(
        passes_df=passes_df,
        player_positions_df=player_positions_df,
    )

    return PreprocessedPassData(
        team_name=team_name,
        formation=formation,
        cutoff_minute=cutoff_info["cutoff_minute"],
        cutoff_second=cutoff_info["cutoff_second"],
        cutoff_index=cutoff_info["cutoff_index"],
        has_substitution=cutoff_info["has_substitution"],
        first_sub_off=cutoff_info["first_sub_off"],
        first_sub_on=cutoff_info["first_sub_on"],
        starting_xi_df=starting_xi_df,
        passes_df=passes_df,
        player_positions_df=player_positions_df,
        pass_pairs_df=pass_pairs_df,
    )


def get_team_chronological_passes(
    events_df: pd.DataFrame,
    team_name: str,
    exclude_throw_ins: bool = False,
) -> pd.DataFrame:
    return preprocess_team_passes(
        events_df=events_df,
        team_name=team_name,
        exclude_throw_ins=exclude_throw_ins,
    ).passes_df


def _compact_sub_player_name(full_name: str) -> str:
    tokens = [t for t in str(full_name).strip().split() if t]
    if not tokens:
        return "Bilinmiyor"
    if len(tokens) == 1:
        return tokens[0]
    particles = _NAME_PARTICLES | {"kolo"}
    for idx in range(1, len(tokens) - 1):
        if tokens[idx].lower() in particles:
            return f"{tokens[idx]} {tokens[idx + 1]}"
    return tokens[-1]


def _collect_team_player_directory(
    play_df: pd.DataFrame,
    team_name: str,
    starting_xi_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    directory: dict[str, dict[str, Any]] = {}

    for _, row in starting_xi_df.iterrows():
        p_name = str(row["player"])
        directory[p_name] = {
            "player_id": int(row.get("player_id", 0) or 0),
            "jersey_number": int(row.get("jersey_number", 0) or 0),
            "position": str(row.get("position", "Unknown")),
        }

    if "tactics" in play_df.columns:
        tac_rows = play_df[
            (play_df["team"] == team_name)
            & (play_df["type"].isin(["Starting XI", "Tactical Shift"]))
        ]
        for _, row in tac_rows.iterrows():
            tactics = row["tactics"]
            if not isinstance(tactics, dict):
                continue
            lineup = tactics.get("lineup", [])
            if not isinstance(lineup, list):
                continue
            for entry in lineup:
                if not isinstance(entry, dict):
                    continue
                p_info = entry.get("player") or {}
                pos_info = entry.get("position") or {}
                p_name = p_info.get("name")
                if not p_name:
                    continue
                p_str = str(p_name)
                existing = directory.get(p_str, {})
                directory[p_str] = {
                    "player_id": int(p_info.get("id") or existing.get("player_id", 0) or 0),
                    "jersey_number": int(entry.get("jersey_number") or existing.get("jersey_number", 0) or 0),
                    "position": str(pos_info.get("name") or existing.get("position", "Unknown")),
                }

    team_events = play_df[(play_df["team"] == team_name) & (play_df["player"].notna())]
    for p_name, grp in team_events.groupby("player", sort=False):
        p_str = str(p_name)
        existing = directory.get(p_str, {})
        p_id = existing.get("player_id", 0)
        if not p_id and "player_id" in grp.columns and not grp["player_id"].dropna().empty:
            p_id = int(grp["player_id"].dropna().iloc[0])
        pos = existing.get("position", "Unknown")
        if (not pos or pos == "Unknown") and "position" in grp.columns and not grp["position"].dropna().empty:
            pos = str(grp["position"].dropna().iloc[0])
        directory[p_str] = {
            "player_id": int(p_id or 0),
            "jersey_number": int(existing.get("jersey_number", 0) or 0),
            "position": str(pos or "Unknown"),
        }

    return directory


def _resolve_segment_formation_and_positions(
    play_df: pd.DataFrame,
    team_name: str,
    seg_start_index: int,
    seg_end_index: int,
    current_formation: str,
    player_directory: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, str]]:
    formation = current_formation
    pos_overrides: dict[str, str] = {}
    if "tactics" not in play_df.columns:
        return formation, pos_overrides

    seg_tactics = play_df[
        (play_df["team"] == team_name)
        & (play_df["type"].isin(["Starting XI", "Tactical Shift"]))
        & (play_df["index"] >= seg_start_index)
        & (play_df["index"] < seg_end_index)
    ]
    if seg_tactics.empty:
        return formation, pos_overrides

    tac_obj = seg_tactics.iloc[0]["tactics"]
    if isinstance(tac_obj, dict):
        if tac_obj.get("formation") is not None:
            formation = format_formation(tac_obj.get("formation"))
        lineup = tac_obj.get("lineup", [])
        if isinstance(lineup, list):
            for entry in lineup:
                if not isinstance(entry, dict):
                    continue
                p_info = entry.get("player") or {}
                pos_info = entry.get("position") or {}
                p_name = p_info.get("name")
                if p_name:
                    p_str = str(p_name)
                    if pos_info.get("name"):
                        pos_overrides[p_str] = str(pos_info["name"])
                    if p_str in player_directory and entry.get("jersey_number"):
                        player_directory[p_str]["jersey_number"] = int(entry["jersey_number"])

    return formation, pos_overrides


def extract_substitution_segments(
    events_df: pd.DataFrame,
    team_name: str,
    exclude_throw_ins: bool = True,
) -> list[dict[str, Any]]:
    if events_df is None or events_df.empty:
        raise ValueError("Boş olay (events) DataFrame'i işlenemez.")

    available_teams = set(events_df["team"].dropna().unique()) if "team" in events_df.columns else set()
    if team_name not in available_teams:
        raise ValueError(
            f"'{team_name}' takımı maç verisinde bulunamadı. Mevcut takımlar: {sorted(available_teams)}"
        )

    play_df = (
        events_df[events_df["period"] <= 4].copy()
        if "period" in events_df.columns
        else events_df.copy()
    )
    if "index" in play_df.columns:
        play_df = play_df.sort_values("index", kind="mergesort").reset_index(drop=True)

    starting_xi_df, current_formation = extract_starting_xi(play_df, team_name)
    active_players: list[str] = starting_xi_df["player"].astype(str).tolist()
    player_directory = _collect_team_player_directory(play_df, team_name, starting_xi_df)

    match_fallback_xy: dict[str, tuple[float, float]] = {}
    if "location" in play_df.columns:
        team_all = play_df[(play_df["team"] == team_name) & (play_df["player"].notna())].copy()
        if not team_all.empty:
            team_all["_xy"] = team_all["location"].map(_unpack_xy)
            valid_all = team_all[team_all["_xy"].notna()]
            for p_name, grp in valid_all.groupby("player", sort=False):
                match_fallback_xy[str(p_name)] = (
                    float(np.mean([c[0] for c in grp["_xy"]])),
                    float(np.mean([c[1] for c in grp["_xy"]])),
                )

    team_subs = play_df[
        (play_df["team"] == team_name) & (play_df["type"] == "Substitution")
    ]
    sub_blocks: list[dict[str, Any]] = []

    for _, sub_row in team_subs.iterrows():
        sub_idx = int(sub_row["index"])
        sub_period = (
            int(sub_row["period"])
            if "period" in sub_row and pd.notna(sub_row["period"])
            else 1
        )
        sub_min = int(sub_row["minute"]) if pd.notna(sub_row.get("minute")) else 0
        p_out = str(sub_row["player"]) if pd.notna(sub_row.get("player")) else None
        p_in = (
            str(sub_row["substitution_replacement"])
            if "substitution_replacement" in sub_row
            and pd.notna(sub_row.get("substitution_replacement"))
            else None
        )

        if p_in:
            in_meta = player_directory.setdefault(
                p_in,
                {"player_id": 0, "jersey_number": 0, "position": "Unknown"},
            )
            if in_meta["position"] == "Unknown" and p_out and p_out in player_directory:
                in_meta["position"] = player_directory[p_out]["position"]

        if sub_blocks:
            prev = sub_blocks[-1]
            same_minute = (sub_period == prev["period"]) and (sub_min == prev["minute"])
            passes_between = play_df[
                (play_df["type"] == "Pass")
                & (play_df["index"] > prev["end_index"])
                & (play_df["index"] < sub_idx)
            ]
            if same_minute or passes_between.empty:
                prev["end_index"] = sub_idx
                if p_out:
                    if p_out in prev["players_in"]:
                        prev["players_in"].remove(p_out)
                    elif p_out not in prev["players_out"]:
                        prev["players_out"].append(p_out)
                if p_in and p_in not in prev["players_in"]:
                    prev["players_in"].append(p_in)
                continue

        sub_blocks.append(
            {
                "start_index": sub_idx,
                "end_index": sub_idx,
                "period": sub_period,
                "minute": sub_min,
                "players_out": [p_out] if p_out else [],
                "players_in": [p_in] if p_in else [],
            }
        )

    max_index = int(play_df["index"].max()) + 1 if not play_df.empty else 10**9
    if "period" in play_df.columns and not play_df.empty:
        last_period = int(play_df["period"].max())
        raw_match_end_min = int(play_df[play_df["period"] == last_period]["minute"].max())
    elif "minute" in play_df.columns and not play_df.empty:
        raw_match_end_min = int(play_df["minute"].max())
    else:
        raw_match_end_min = 90

    while sub_blocks:
        first_blk = sub_blocks[0]
        passes_before = play_df[
            (play_df["type"] == "Pass") & (play_df["index"] < first_blk["start_index"])
        ]
        if first_blk["minute"] == 0 and passes_before.empty:
            for p_out, p_in in zip(first_blk["players_out"], first_blk["players_in"]):
                if p_out in active_players:
                    active_players[active_players.index(p_out)] = p_in
                elif p_in not in active_players:
                    active_players.append(p_in)
            sub_blocks.pop(0)
        else:
            break

    raw_intervals: list[dict[str, Any]] = []
    cursor_idx = 0
    cursor_min = 0

    for blk in sub_blocks:
        raw_intervals.append(
            {
                "seg_start_idx": cursor_idx,
                "seg_end_idx": blk["start_index"],
                "start_minute": cursor_min,
                "end_minute": blk["minute"],
                "players_in": [] if cursor_idx == 0 else prev_in,
                "players_out": [] if cursor_idx == 0 else prev_out,
            }
        )
        cursor_idx = blk["end_index"] + 1
        cursor_min = blk["minute"]
        prev_in = list(blk["players_in"])
        prev_out = list(blk["players_out"])

    raw_intervals.append(
        {
            "seg_start_idx": cursor_idx,
            "seg_end_idx": max_index,
            "start_minute": cursor_min,
            "end_minute": max(raw_match_end_min, cursor_min),
            "players_in": [] if cursor_idx == 0 else prev_in,
            "players_out": [] if cursor_idx == 0 else prev_out,
        }
    )

    segments: list[dict[str, Any]] = []
    current_roster = list(active_players)

    for interval in raw_intervals:
        p_in_list: list[str] = interval["players_in"]
        p_out_list: list[str] = interval["players_out"]

        if p_out_list or p_in_list:
            updated_roster = list(current_roster)
            paired = min(len(p_out_list), len(p_in_list))
            for idx_pair in range(paired):
                po = p_out_list[idx_pair]
                pi = p_in_list[idx_pair]
                if po in updated_roster:
                    slot = updated_roster.index(po)
                    updated_roster[slot] = pi
                elif pi not in updated_roster:
                    updated_roster.append(pi)
            for extra_out in p_out_list[paired:]:
                if extra_out in updated_roster:
                    updated_roster.remove(extra_out)
            for extra_in in p_in_list[paired:]:
                if extra_in not in updated_roster:
                    updated_roster.append(extra_in)
            current_roster = updated_roster

        seg_start_idx = interval["seg_start_idx"]
        seg_end_idx = interval["seg_end_idx"]
        start_min = int(interval["start_minute"])
        raw_end_min = int(interval["end_minute"])

        seg_events = play_df[
            (play_df["index"] >= seg_start_idx) & (play_df["index"] < seg_end_idx)
        ]

        seg_passes = extract_completed_passes(
            events_df=seg_events,
            team_name=team_name,
            cutoff_index=seg_end_idx,
            allowed_players=set(current_roster),
            exclude_throw_ins=exclude_throw_ins,
        )

        if raw_end_min <= start_min and seg_passes.empty and segments:
            continue

        end_min = max(raw_end_min, start_min + 1) if (raw_end_min <= start_min and not seg_events.empty) else raw_end_min
        duration_min = max(1, end_min - start_min) if not seg_events.empty else max(0, end_min - start_min)

        current_formation, pos_overrides = _resolve_segment_formation_and_positions(
            play_df=play_df,
            team_name=team_name,
            seg_start_index=max(0, seg_start_idx - 1),
            seg_end_index=seg_end_idx,
            current_formation=current_formation,
            player_directory=player_directory,
        )

        xi_records: list[dict[str, Any]] = []
        for p_name in current_roster:
            meta = player_directory.get(p_name, {})
            xi_records.append(
                {
                    "player": p_name,
                    "player_id": int(meta.get("player_id", 0)),
                    "jersey_number": int(meta.get("jersey_number", 0)),
                    "position": str(pos_overrides.get(p_name, meta.get("position", "Unknown"))),
                }
            )
        seg_xi_df = pd.DataFrame(xi_records)
        if not seg_xi_df.empty:
            seg_xi_df["short_name"] = _build_unique_short_names(seg_xi_df)

        seg_positions = compute_player_positions(
            starting_xi_df=seg_xi_df,
            passes_df=seg_passes,
            events_df=seg_events,
            team_name=team_name,
            cutoff_index=seg_end_idx,
        )

        if not seg_positions.empty:
            seg_touch_players = (
                set(seg_events[seg_events["team"] == team_name]["player"].dropna().astype(str))
                if not seg_events.empty
                else set()
            )
            for idx_pos, pos_row in seg_positions.iterrows():
                p_name = str(pos_row["player"])
                if (
                    int(pos_row["total_involvement"]) == 0
                    and p_name not in seg_touch_players
                    and p_name in match_fallback_xy
                ):
                    fx, fy = match_fallback_xy[p_name]
                    seg_positions.at[idx_pos, "avg_x"] = round(fx, 2)
                    seg_positions.at[idx_pos, "avg_y"] = round(fy, 2)

        seg_pairs = aggregate_pass_pairs(
            passes_df=seg_passes,
            player_positions_df=seg_positions,
        )

        seg_id = len(segments) + 1
        if seg_id == 1 and not p_in_list:
            label = f"{start_min}' - {end_min}' (İlk 11)"
            short_label = f"S1: {start_min}'-{end_min}'\n(İlk 11)"
        else:
            in_tags = ", ".join(f"+{_compact_sub_player_name(p)}" for p in p_in_list)
            out_tags = ", ".join(f"-{_compact_sub_player_name(p)}" for p in p_out_list)
            change_desc = f"{in_tags} / {out_tags}" if (in_tags and out_tags) else (in_tags or out_tags)
            label = f"{start_min}' - {end_min}' ({change_desc})"
            short_in = ", ".join(f"+{_compact_sub_player_name(p)}" for p in p_in_list[:2])
            if len(p_in_list) > 2:
                short_in += f" +{len(p_in_list) - 2}"
            short_label = f"S{seg_id}: {start_min}'-{end_min}'\n({short_in})"

        segments.append(
            {
                "segment_id": seg_id,
                "label": label,
                "short_label": short_label,
                "formation": current_formation,
                "start_minute": start_min,
                "end_minute": end_min,
                "duration_minutes": duration_min,
                "players_in": list(p_in_list),
                "players_out": list(p_out_list),
                "active_players": list(current_roster),
                "passes_df": seg_passes,
                "player_positions_df": seg_positions,
                "pass_pairs_df": seg_pairs,
            }
        )

    return segments

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CACHE_DIR: Path = DATA_DIR / "cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_TOURNAMENTS: dict[str, dict[str, Any]] = {
    "Premier League 2015/2016": {
        "competition_id": 2,
        "season_id": 27,
        "expected_matches": 380,
        "slug": "premier_league_2015_2016",
    },
    "FIFA World Cup 2022": {
        "competition_id": 43,
        "season_id": 106,
        "expected_matches": 64,
        "slug": "fifa_world_cup_2022",
    },
}

ALLOWED_COMPETITION_SEASONS: dict[tuple[int, int], str] = {
    (cfg["competition_id"], cfg["season_id"]): name
    for name, cfg in SUPPORTED_TOURNAMENTS.items()
}

PITCH_TYPE: str = "statsbomb"
PITCH_LENGTH: float = 120.0
PITCH_WIDTH: float = 80.0

DEFAULT_MIN_PASS_COUNT: int = 2
EIGENVECTOR_MAX_ITER: int = 1000
EIGENVECTOR_TOL: float = 1e-6

PITCH_BG_COLOR: str = "#0a0a0a"
PITCH_GRASS_COLOR: str = "#121212"
PITCH_LINE_COLOR: str = "#525252"
PASS_ARROW_COLOR: str = "#ff6b00"
MARKED_NODE_COLOR: str = "#ef4444"
DEFAULT_COLORMAP: str = "YlOrRd"


def validate_competition_season(competition_id: int, season_id: int) -> str:
    key = (int(competition_id), int(season_id))
    if key not in ALLOWED_COMPETITION_SEASONS:
        allowed_desc = ", ".join(
            f"{name} (competition_id={cfg['competition_id']}, season_id={cfg['season_id']})"
            for name, cfg in SUPPORTED_TOURNAMENTS.items()
        )
        raise ValueError(
            f"Desteklenmeyen turnuva/sezon: competition_id={competition_id}, "
            f"season_id={season_id}. Yalnızca şu turnuvalar desteklenmektedir: {allowed_desc}"
        )
    return ALLOWED_COMPETITION_SEASONS[key]


def get_tournament_by_name(tournament_name: str) -> dict[str, Any]:
    if tournament_name not in SUPPORTED_TOURNAMENTS:
        raise ValueError(
            f"Geçersiz turnuva adı: '{tournament_name}'. "
            f"Geçerli seçenekler: {list(SUPPORTED_TOURNAMENTS.keys())}"
        )
    return SUPPORTED_TOURNAMENTS[tournament_name]

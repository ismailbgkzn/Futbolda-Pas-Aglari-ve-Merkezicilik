from __future__ import annotations

import html
import io
import re
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_MIN_PASS_COUNT,
    OUTPUTS_DIR,
    SUPPORTED_TOURNAMENTS,
)
from src.data_loader import (
    get_cache_summary,
    is_events_cached,
    load_match_events,
    load_tournament_matches,
)
from src.graph_builder import (
    build_pass_network_from_preprocessed,
    build_segment_pass_network,
    get_pass_adjacency_matrix,
)
from src.metrics import (
    calculate_pass_motifs,
    calculate_resilience_metrics,
    compute_centrality_metrics,
    compute_network_summary,
    rank_players_by_marking_impact,
    select_primary_playmaker,
    simulate_man_marking,
)
from src.preprocessing import (
    extract_substitution_segments,
    format_player_short_name,
    preprocess_team_passes,
)
from src.visualizer import (
    METRIC_LABELS,
    plot_marking_comparison,
    plot_pass_network,
    plot_substitution_segment_network,
    plot_tactical_evolution_timeline,
)

st.set_page_config(
    page_title="Taktiksel Pas Ağı & Çizge Madenciliği",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

BOOTSTRAP_CSS_CDN = (
    "https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
)


def _inject_bootstrap5() -> None:
    st.markdown(
        f"""
        <link href="{BOOTSTRAP_CSS_CDN}" rel="stylesheet" crossorigin="anonymous">
        <style>
            :root {{
                --bs-body-font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
                --bs-body-bg: #0a0a0a;
                --bs-body-color: #f5f5f5;
                --bs-border-color: #2a2a2a;
                --pn-surface: #141414;
                --pn-surface-hover: #1e1e1e;
                --pn-bg: #0a0a0a;
                --pn-ink: #f5f5f5;
                --pn-muted: #9ca3af;
                --pn-primary: #ff6b00;
                --pn-primary-hover: #ff8533;
                --pn-primary-soft: rgba(255, 107, 0, 0.14);
                --pn-success: #22c55e;
                --pn-danger: #ef4444;
                --pn-warning: #f59e0b;
                --pn-border: #2a2a2a;
            }}

            .stApp {{
                background-color: var(--pn-bg);
                color: var(--pn-ink);
                font-family: var(--bs-body-font-family);
            }}

            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1440px;
            }}

            section[data-testid="stSidebar"] {{
                background-color: var(--pn-surface);
                border-right: 1px solid var(--pn-border);
            }}
            section[data-testid="stSidebar"] .block-container {{
                padding-top: 1.25rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }}

            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.25rem;
                border-bottom: 1px solid var(--pn-border);
                background-color: transparent;
                padding-bottom: 0;
            }}
            .stTabs [data-baseweb="tab"] {{
                background-color: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                color: var(--pn-muted);
                font-size: 0.92rem;
                font-weight: 500;
                padding: 0.65rem 1rem;
                border-radius: 0;
                transition: color 0.15s ease, border-color 0.15s ease;
            }}
            .stTabs [data-baseweb="tab"]:hover {{
                color: var(--pn-ink);
                border-bottom-color: #525252;
            }}
            .stTabs [aria-selected="true"] {{
                color: var(--pn-primary) !important;
                border-bottom: 2px solid var(--pn-primary) !important;
                font-weight: 600;
            }}
            .stTabs [data-baseweb="tab-highlight"] {{
                display: none;
            }}

            .stButton > button,
            .stDownloadButton > button {{
                background-color: var(--pn-surface);
                color: var(--pn-ink);
                border: 1px solid var(--pn-border);
                border-radius: 0.5rem;
                font-size: 0.86rem;
                font-weight: 500;
                padding: 0.45rem 0.9rem;
                box-shadow: none;
                transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
            }}
            .stButton > button:hover,
            .stDownloadButton > button:hover {{
                background-color: var(--pn-primary-soft);
                border-color: var(--pn-primary);
                color: var(--pn-primary-hover);
            }}

            div[data-testid="stImage"],
            div[data-testid="stPyplot"],
            div[data-testid="stDataFrame"],
            div[data-testid="stTable"] {{
                background-color: var(--pn-surface);
                border: 1px solid var(--pn-border);
                border-radius: 0.625rem;
                padding: 0.4rem;
                overflow: hidden;
            }}

            hr {{
                border: none;
                border-top: 1px solid var(--pn-border);
                margin: 1.25rem 0;
                opacity: 1;
            }}

            .pn-header {{
                padding-bottom: 0.9rem;
                margin-bottom: 1.1rem;
                border-bottom: 1px solid var(--pn-border);
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: flex-end;
                gap: 0.75rem;
            }}
            .pn-title {{
                font-size: 1.45rem;
                font-weight: 600;
                letter-spacing: -0.02em;
                color: var(--pn-ink);
                margin: 0;
                line-height: 1.25;
            }}
            .pn-subtitle {{
                font-size: 0.85rem;
                color: var(--pn-muted);
                margin: 0.25rem 0 0 0;
            }}
            .pn-badge {{
                display: inline-block;
                font-size: 0.74rem;
                font-weight: 500;
                color: var(--pn-primary-hover) !important;
                background-color: var(--pn-primary-soft) !important;
                border: 1px solid rgba(255, 107, 0, 0.35) !important;
                border-radius: 999px;
                padding: 0.25rem 0.65rem;
                margin-left: 0.35rem;
                white-space: nowrap;
            }}
            .pn-kpi {{
                background-color: var(--pn-surface) !important;
                border: 1px solid var(--pn-border) !important;
                border-radius: 0.625rem;
                padding: 0.85rem 1rem;
                height: 100%;
                margin-bottom: 0.65rem;
                transition: border-color 0.15s ease;
            }}
            .pn-kpi:hover {{
                border-color: rgba(255, 107, 0, 0.55) !important;
            }}
            .pn-kpi-label {{
                font-size: 0.73rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: var(--pn-muted);
                margin-bottom: 0.3rem;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .pn-kpi-value {{
                font-size: 1.32rem;
                font-weight: 600;
                color: var(--pn-ink);
                line-height: 1.2;
                letter-spacing: -0.01em;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .pn-kpi-delta {{
                display: inline-block;
                margin-top: 0.35rem;
                font-size: 0.74rem;
                font-weight: 500;
                border-radius: 999px;
                padding: 0.12rem 0.5rem;
                background-color: #242424;
                color: #d4d4d4;
            }}
            .pn-delta-primary {{ background-color: rgba(255, 107, 0, 0.18); color: #ff9a4d; }}
            .pn-delta-success {{ background-color: rgba(34, 197, 94, 0.16); color: #4ade80; }}
            .pn-delta-danger  {{ background-color: rgba(239, 68, 68, 0.16); color: #f87171; }}
            .pn-delta-warning {{ background-color: rgba(245, 158, 11, 0.18); color: #fbbf24; }}

            .pn-alert {{
                background-color: var(--pn-surface);
                border: 1px solid var(--pn-border);
                border-left: 3px solid var(--pn-primary);
                border-radius: 0.5rem;
                padding: 0.7rem 1rem;
                margin: 0.35rem 0 1rem 0;
                font-size: 0.875rem;
                color: #d4d4d8;
            }}
            .pn-alert strong {{
                color: var(--pn-ink);
            }}
            .pn-alert-muted {{
                border-left-color: #525252;
            }}
            .pn-section {{
                margin: 0.35rem 0 0.75rem 0;
            }}
            .pn-section-title {{
                font-size: 1.05rem;
                font-weight: 600;
                color: var(--pn-ink);
                margin: 0;
                letter-spacing: -0.01em;
            }}
            .pn-section-sub {{
                font-size: 0.82rem;
                color: var(--pn-muted);
                margin: 0.2rem 0 0 0;
            }}
            .pn-subhead {{
                font-size: 0.88rem;
                font-weight: 600;
                color: var(--pn-primary-hover);
                margin: 0.9rem 0 0.45rem 0;
            }}
            .pn-sidebar-title {{
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--pn-primary);
                margin: 0.2rem 0 0.65rem 0;
            }}
            .pn-cache-card {{
                background-color: var(--pn-bg);
                border: 1px solid var(--pn-border);
                border-radius: 0.5rem;
                padding: 0.65rem 0.8rem;
                font-size: 0.79rem;
                color: #d4d4d4;
                line-height: 1.5;
            }}
            .pn-cache-card code {{
                color: var(--pn-primary-hover);
            }}
            .pn-cache-card .text-muted {{
                color: var(--pn-muted) !important;
            }}
            .pn-status-dot {{
                display: inline-block;
                width: 7px;
                height: 7px;
                border-radius: 50%;
                margin-right: 0.35rem;
                vertical-align: middle;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _bs_header(
    title: str,
    subtitle: str,
    badges: list[str] | None = None,
) -> None:
    badges_html = ""
    if badges:
        badges_html = "<div>" + "".join(
            f'<span class="pn-badge badge rounded-pill text-bg-light border">{html.escape(b)}</span>'
            for b in badges
        ) + "</div>"
    st.markdown(
        f"""
        <div class="pn-header">
            <div>
                <h1 class="pn-title">{html.escape(title)}</h1>
                <p class="pn-subtitle">{html.escape(subtitle)}</p>
            </div>
            {badges_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _bs_kpi_card(
    label: str,
    value: Any,
    delta: str | None = None,
    variant: str = "secondary",
) -> None:
    delta_cls = {
        "primary": "pn-delta-primary",
        "success": "pn-delta-success",
        "danger": "pn-delta-danger",
        "warning": "pn-delta-warning",
    }.get(variant, "")
    delta_html = (
        f'<span class="pn-kpi-delta {delta_cls}">{html.escape(str(delta))}</span>'
        if delta is not None and str(delta) != ""
        else ""
    )
    val_str = str(value)
    st.markdown(
        f"""
        <div class="pn-kpi card border shadow-none">
            <div class="pn-kpi-label" title="{html.escape(label)}">{html.escape(label)}</div>
            <div class="pn-kpi-value" title="{html.escape(val_str)}">{html.escape(val_str)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _bs_section_header(title: str, subtitle: str | None = None) -> None:
    sub_html = (
        f'<p class="pn-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    )
    st.markdown(
        f"""
        <div class="pn-section">
            <div class="pn-section-title">{html.escape(title)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _bs_subhead(title: str) -> None:
    st.markdown(f'<div class="pn-subhead">{html.escape(title)}</div>', unsafe_allow_html=True)


def _bs_alert(message_html: str, muted: bool = False) -> None:
    cls = "pn-alert pn-alert-muted" if muted else "pn-alert"
    st.markdown(f'<div class="{cls}">{message_html}</div>', unsafe_allow_html=True)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", text.lower(), flags=re.UNICODE)
    return re.sub(r"[-\s]+", "_", cleaned).strip("_")


@st.cache_data(show_spinner=False)
def cached_load_matches(tournament_name: str) -> pd.DataFrame:
    return load_tournament_matches(tournament_name)


@st.cache_data(show_spinner=False)
def cached_load_events(match_id: int) -> pd.DataFrame:
    return load_match_events(match_id)


def _figure_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.getvalue()


def _format_match_option(row: pd.Series) -> str:
    date_str = str(row.get("match_date", ""))
    stage = str(row.get("competition_stage", ""))
    home = str(row.get("home_team", "Ev Sahibi"))
    away = str(row.get("away_team", "Deplasman"))
    hs = row.get("home_score", "?")
    as_ = row.get("away_score", "?")
    stage_part = f" | {stage}" if stage and stage != "Regular Season" and stage != "nan" else ""
    return f"{date_str}{stage_part} — {home} {hs}-{as_} {away} (#{int(row['match_id'])})"


def _plot_motif_horizontal_bar(motifs: dict[str, Any]) -> plt.Figure:
    labels = [
        "A→B→C→A (Üçgen)",
        "A→B→A (Ver-kaç)",
        "A→B→C (Doğrusal)",
    ]
    counts = [
        int(motifs.get("abca_count", 0)),
        int(motifs.get("aba_count", 0)),
        int(motifs.get("abc_count", 0)),
    ]
    pcts = [
        float(motifs.get("abca_pct", 0.0)),
        float(motifs.get("aba_pct", 0.0)),
        float(motifs.get("abc_pct", 0.0)),
    ]
    colors = ["#fbbf24", "#fb923c", "#ff6b00"]

    fig, ax = plt.subplots(figsize=(6.4, 2.35), facecolor="#141414")
    ax.set_facecolor("#141414")

    bars = ax.barh(labels, counts, color=colors, height=0.52, edgecolor="none")
    max_val = max(counts) if max(counts) > 0 else 1
    ax.set_xlim(0, max_val * 1.28)

    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max_val * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt} (%{pct:.1f})",
            va="center",
            ha="left",
            color="#f5f5f5",
            fontsize=9.2,
            fontweight="semibold",
        )

    ax.tick_params(axis="y", colors="#e5e5e5", labelsize=9.2)
    ax.tick_params(axis="x", colors="#9ca3af", labelsize=8.2)
    ax.set_xlabel("Motif Frekansı", color="#9ca3af", fontsize=8.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#2a2a2a")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#3f3f46")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def _run_team_pipeline(
    events_df: pd.DataFrame,
    team_name: str,
    min_pass_count: int,
    exclude_throw_ins: bool,
) -> dict[str, Any]:
    prep = preprocess_team_passes(
        events_df=events_df,
        team_name=team_name,
        exclude_throw_ins=exclude_throw_ins,
    )
    graph = build_pass_network_from_preprocessed(prep, min_pass_count=min_pass_count)
    centrality_df = compute_centrality_metrics(graph)
    summary = compute_network_summary(graph, centrality_df)
    motifs = calculate_pass_motifs(prep.passes_df)
    resilience = calculate_resilience_metrics(graph)
    return {
        "preprocessed": prep,
        "graph": graph,
        "centrality_df": centrality_df,
        "summary": summary,
        "motifs": motifs,
        "resilience": resilience,
    }


def _run_substitution_evolution(
    events_df: pd.DataFrame,
    team_name: str,
    min_pass_count: int,
    exclude_throw_ins: bool,
) -> dict[str, Any]:
    raw_segments = extract_substitution_segments(
        events_df=events_df,
        team_name=team_name,
        exclude_throw_ins=exclude_throw_ins,
    )
    segment_bundles: list[dict[str, Any]] = []
    timeline_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    fallback_labels: list[str] = []

    for seg in raw_segments:
        g_seg, eff_min_pass, fb_used = build_segment_pass_network(
            segment=seg,
            team_name=team_name,
            min_pass_count=min_pass_count,
        )
        cent_seg = compute_centrality_metrics(g_seg)
        sum_seg = compute_network_summary(g_seg, cent_seg)

        if fb_used:
            fallback_labels.append(f"Segment #{seg['segment_id']} ({seg['label']})")

        if sum_seg["total_passes"] > 0 and not cent_seg.empty:
            hub_name = select_primary_playmaker(cent_seg)
            hub_short = (
                g_seg.nodes[hub_name].get("short_name", hub_name)
                if hub_name in g_seg
                else format_player_short_name(hub_name)
            )
        else:
            hub_short = "Yok"

        if seg["players_in"] or seg["players_out"]:
            in_str = ", ".join(f"+{format_player_short_name(p)}" for p in seg["players_in"])
            out_str = ", ".join(f"-{format_player_short_name(p)}" for p in seg["players_out"])
            sub_summary = f"{in_str} / {out_str}" if (in_str and out_str) else (in_str or out_str)
        else:
            sub_summary = "İlk 11 (Başlangıç)"

        segment_bundles.append(
            {
                "segment": seg,
                "graph": g_seg,
                "centrality_df": cent_seg,
                "summary": sum_seg,
                "effective_min_pass": eff_min_pass,
                "fallback_used": fb_used,
                "key_player": hub_short,
            }
        )

        timeline_rows.append(
            {
                "segment_id": seg["segment_id"],
                "label": seg["label"],
                "short_label": seg["short_label"],
                "duration_minutes": seg["duration_minutes"],
                "pass_count": len(seg["passes_df"]),
                "density": sum_seg["density"],
                "global_efficiency": sum_seg["global_efficiency"],
                "team_centroid_x": sum_seg["team_centroid_x"],
                "degree_centralization": sum_seg["degree_centralization"],
                "key_player": hub_short,
            }
        )

        table_rows.append(
            {
                "Segment": f"#{seg['segment_id']} • {seg['label']} ({seg['formation']})",
                "Süre": f"{seg['duration_minutes']} dk",
                "Giren / Çıkan": sub_summary,
                "Pas Sayısı": len(seg["passes_df"]),
                "Yoğunluk": round(float(sum_seg["density"]), 3),
                "Verimlilik": round(float(sum_seg["global_efficiency"]), 2),
                "Centroid X": f"{sum_seg['team_centroid_x']:.1f}m",
                "Kilit Oyuncu": hub_short,
            }
        )

    return {
        "bundles": segment_bundles,
        "timeline_df": pd.DataFrame(timeline_rows),
        "table_df": pd.DataFrame(table_rows),
        "fallback_labels": fallback_labels,
    }


def main() -> None:
    _inject_bootstrap5()

    with st.sidebar:
        st.markdown('<div class="pn-sidebar-title">Analiz Yapılandırması</div>', unsafe_allow_html=True)

        tournament_name = st.selectbox(
            "Turnuva Seçin",
            options=list(SUPPORTED_TOURNAMENTS.keys()),
            index=1,
            help="Sistem yalnızca Premier League 2015/2016 ve FIFA World Cup 2022 turnuvalarını destekler.",
        )

        with st.spinner(f"{tournament_name} maç listesi yükleniyor..."):
            matches_df = cached_load_matches(tournament_name)

        all_teams = sorted(
            set(matches_df["home_team"].dropna().unique()).union(
                set(matches_df["away_team"].dropna().unique())
            )
        )
        team_filter = st.selectbox(
            "Takıma Göre Filtrele",
            options=["Tüm Takımlar", *all_teams],
            index=0,
        )

        if team_filter != "Tüm Takımlar":
            filtered_matches = matches_df[
                (matches_df["home_team"] == team_filter)
                | (matches_df["away_team"] == team_filter)
            ].reset_index(drop=True)
        else:
            filtered_matches = matches_df.reset_index(drop=True)

        match_labels = [_format_match_option(row) for _, row in filtered_matches.iterrows()]
        default_match_idx = len(match_labels) - 1 if match_labels else 0
        selected_label = st.selectbox(
            f"Maç Seçin ({len(match_labels)} Maç)",
            options=match_labels,
            index=default_match_idx,
        )
        selected_idx = match_labels.index(selected_label)
        match_row = filtered_matches.iloc[selected_idx]

        match_id = int(match_row["match_id"])
        home_team = str(match_row["home_team"])
        away_team = str(match_row["away_team"])
        home_score = int(match_row["home_score"])
        away_score = int(match_row["away_score"])
        match_date = str(match_row.get("match_date", ""))

        default_team_idx = 1 if team_filter == away_team else 0
        selected_team = st.radio(
            "Analiz Edilecek Takım",
            options=[home_team, away_team],
            index=default_team_idx,
        )

        st.divider()
        st.markdown('<div class="pn-sidebar-title">Çizge Parametreleri</div>', unsafe_allow_html=True)
        min_pass_count = st.slider(
            "Minimum Pas Eşiği (Kenar Filtresi)",
            min_value=1,
            max_value=10,
            value=DEFAULT_MIN_PASS_COUNT,
            step=1,
            help="İki oyuncu arasındaki yönlü pas sayısı bu eşiğin altındaysa kenar çizgeye eklenmez.",
        )

        color_metric = st.selectbox(
            "Düğüm Renklendirme Metriği",
            options=list(METRIC_LABELS.keys()),
            format_func=lambda k: METRIC_LABELS[k],
            index=0,
        )

        exclude_throw_ins = st.checkbox(
            "Taç Atışlarını Hariç Tut",
            value=False,
            help="İşaretlenirse taç atışı ile başlayan paslar çizgeden çıkarılır.",
        )

        st.divider()
        cached_now = is_events_cached(match_id)
        dot_color = "#22c55e" if cached_now else "#ff6b00"
        cache_status = "Yerel Önbellekte Mevcut" if cached_now else "İlk Yüklemede Önbelleklenecek"
        cache_info = get_cache_summary()
        st.markdown(
            f"""
            <div class="pn-cache-card">
                <div><span class="pn-status-dot" style="background-color:{dot_color};"></span><strong>{cache_status}</strong></div>
                <div class="text-muted mt-1">
                    <code>data/cache/</code>: {cache_info['cached_tournaments']} turnuva,
                    {cache_info['cached_matches']} maç ({cache_info['total_size_mb']} MB)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.spinner(f"{home_team} vs {away_team} (match_id={match_id}) olay verileri işleniyor..."):
        events_df = cached_load_events(match_id)
        active_bundle = _run_team_pipeline(
            events_df=events_df,
            team_name=selected_team,
            min_pass_count=min_pass_count,
            exclude_throw_ins=exclude_throw_ins,
        )
        evo_data = _run_substitution_evolution(
            events_df=events_df,
            team_name=selected_team,
            min_pass_count=min_pass_count,
            exclude_throw_ins=exclude_throw_ins,
        )

    prep = active_bundle["preprocessed"]
    G = active_bundle["graph"]
    centrality_df = active_bundle["centrality_df"]
    summary = active_bundle["summary"]
    motifs = active_bundle["motifs"]
    resilience = active_bundle["resilience"]
    match_banner = f"{home_team} {home_score}-{away_score} {away_team} ({tournament_name} • {match_date})"
    file_prefix = f"{_slugify(selected_team)}_{match_id}_min{min_pass_count}"

    _bs_header(
        title="Çizge Madenciliği ile Taktiksel Pas Ağı Analizi",
        subtitle=(
            "StatsBomb Open Data • 120×80 Yönlü Çizge (DiGraph) Modellemesi • "
            "Merkezilik Metrikleri ve Markaj Simülasyonu"
        ),
        badges=[
            tournament_name,
            f"{home_team} {home_score}-{away_score} {away_team}",
            f"Min. Pas ≥ {min_pass_count}",
        ],
    )

    primary_hub = select_primary_playmaker(centrality_df) if not centrality_df.empty else "Yok"
    hub_short = G.nodes[primary_hub].get("short_name", primary_hub) if primary_hub in G else primary_hub
    cutoff_label = (
        f"0' - {prep.cutoff_minute}'"
        if prep.has_substitution
        else f"0' - {prep.cutoff_minute}' (Tam)"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        _bs_kpi_card("Diziliş", prep.formation)
    with k2:
        _bs_kpi_card("Taktik Kesit", cutoff_label)
    with k3:
        _bs_kpi_card("Aktif Pas (Ağ)", summary["total_passes"])
    with k4:
        _bs_kpi_card("Ağ Yoğunluğu", f"{summary['density']:.3f}")
    with k5:
        _bs_kpi_card("Küresel Verimlilik", f"{summary['global_efficiency']:.2f}")
    with k6:
        _bs_kpi_card("Kilit Oyun Kurucu", hub_short)

    if prep.has_substitution:
        _bs_alert(
            f"<strong>İlk Değişiklik Kesimi:</strong> {html.escape(selected_team)} takımının ilk oyuncu "
            f"değişikliği <strong>{prep.cutoff_minute}. dakikada</strong> "
            f"({html.escape(str(prep.first_sub_off))} ➔ {html.escape(str(prep.first_sub_on))}) "
            f"gerçekleştiği için taktiksel bütünlük adına bu ana kadarki "
            f"<strong>{len(prep.passes_df)}</strong> başarılı pas modellenmiştir."
        )
    else:
        _bs_alert(
            f"<strong>Tam Maç Kesiti:</strong> {html.escape(selected_team)} maç boyunca oyuncu "
            f"değişikliği yapmadığı için maçın tamamındaki "
            f"<strong>{len(prep.passes_df)}</strong> başarılı pas modellenmiştir.",
            muted=True,
        )

    tab_map, tab_metrics, tab_marking, tab_compare, tab_evolution = st.tabs(
        [
            "Taktiksel Pas Ağı Haritası",
            "Merkezilik Analizi ve Pas Matrisi",
            "Markaj Simülasyonu",
            "İki Takım Karşılaştırması",
            "Değişiklik Evrimi",
        ]
    )

    with tab_map:
        fig_main = plot_pass_network(
            G=G,
            centrality_df=centrality_df,
            network_summary=summary,
            match_label=match_banner,
            color_metric=color_metric,
        )
        png_bytes = _figure_to_png_bytes(fig_main)
        st.pyplot(fig_main, use_container_width=True)
        plt.close(fig_main)

        btn_col1, btn_col2, _ = st.columns([1, 1, 2])
        with btn_col1:
            st.download_button(
                label="Pas Ağı Haritasını İndir (PNG)",
                data=png_bytes,
                file_name=f"{file_prefix}_pass_network.png",
                mime="image/png",
                use_container_width=True,
            )
        with btn_col2:
            if st.button("outputs/ Klasörüne Kaydet (PNG & CSV)", use_container_width=True):
                png_out = OUTPUTS_DIR / f"{file_prefix}_pass_network.png"
                csv_out = OUTPUTS_DIR / f"{file_prefix}_centrality.csv"
                png_out.write_bytes(png_bytes)
                centrality_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
                st.success(f"Kaydedildi: `{png_out.name}` ve `{csv_out.name}`")

        st.divider()
        _bs_section_header(
            "Mezo Ölçek (Pas Motifleri) & Yapısal Dayanıklılık",
            "Kronolojik topa sahip olma zincirleri ve pas ağının yapısal kopma direnci.",
        )
        col_motifs, col_resilience = st.columns(2, gap="large")

        with col_motifs:
            _bs_section_header(
                "3'lü Yönlü Pas Motifleri (Kronolojik Zincir)",
                f"Topa sahip olma (possession) bloklarındaki toplam motif sayısı: {motifs['total_motifs']}",
            )
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                _bs_kpi_card("A→B→A (Ver-kaç)", motifs["aba_count"], f"%{motifs['aba_pct']:.1f}", "success")
            with mc2:
                _bs_kpi_card("A→B→C (Doğrusal Geçiş)", motifs["abc_count"], f"%{motifs['abc_pct']:.1f}", "primary")
            with mc3:
                _bs_kpi_card("A→B→C→A (Üçgen Paslaşma)", motifs["abca_count"], f"%{motifs['abca_pct']:.1f}", "warning")

            fig_motifs = _plot_motif_horizontal_bar(motifs)
            st.pyplot(fig_motifs, use_container_width=True)
            plt.close(fig_motifs)

            _bs_subhead("En Sık Kurulan İlk 5 Pas Üçgeni")
            if motifs["top_triangles"]:
                tri_rows = []
                for rank_idx, item in enumerate(motifs["top_triangles"], start=1):
                    players_tuple = item["players"]
                    short_labels = [
                        G.nodes[p].get("short_name", format_player_short_name(p))
                        if p in G
                        else format_player_short_name(p)
                        for p in players_tuple
                    ]
                    tri_rows.append(
                        {
                            "#": rank_idx,
                            "Pas Üçgeni (A ↔ B ↔ C)": " ↔ ".join(short_labels),
                            "Oyuncular": ", ".join(players_tuple),
                            "Tekrar": item["count"],
                        }
                    )
                st.dataframe(
                    pd.DataFrame(tri_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _bs_alert("Bu maç kesitinde kapalı üçgen paslaşma (A→B→C→A) tespit edilmedi.", muted=True)

        with col_resilience:
            _bs_section_header(
                "Yapısal Dayanıklılık (López Peña & Touchette, 2012)",
                f"Minimum pas eşiği (≥ {min_pass_count} pas) altında kopma direnci ve maksimum oyuncu kliği.",
            )
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                _bs_kpi_card("Yönlü Kenar Bağlantılılığı (k)", resilience["directed_edge_connectivity"])
            with rc2:
                _bs_kpi_card("Yönsüz Kenar Bağlantılılığı (k_u)", resilience["undirected_edge_connectivity"])
            with rc3:
                _bs_kpi_card("En Büyük Klik Boyutu (C_q)", resilience["maximal_clique_size"])

            _bs_subhead(
                f"En Büyük Klikte Yer Alan Oyuncular (Boyut: {resilience['maximal_clique_size']} Oyuncu)"
            )
            if resilience["maximal_cliques"]:
                if len(resilience["maximal_cliques"]) > 1:
                    st.caption(
                        f"Aynı maksimum boyuta ({resilience['maximal_clique_size']} oyuncu) sahip "
                        f"**{len(resilience['maximal_cliques'])}** farklı pas kliği bulundu:"
                    )
                clique_records = []
                for idx, clique_players in enumerate(resilience["maximal_cliques"], start=1):
                    formatted_members = [
                        f"#{G.nodes[p].get('jersey_number', '')} {p}" if p in G else p
                        for p in clique_players
                    ]
                    clique_records.append(
                        {
                            "Klik": f"Klik #{idx}",
                            "Oyuncu Sayısı": len(clique_players),
                            "Oyuncular": ", ".join(formatted_members),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(clique_records),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _bs_alert("Mevcut pas eşiğinde birbirine doğrudan bağlı oyuncu kliği oluşmadı.", muted=True)

    with tab_metrics:
        _bs_section_header(
            f"{selected_team} — Oyuncu Merkezilik Metrikleri",
            "İlk 11 oyuncularının derece, köprü, yakınlık, özvektör, PageRank ve üçgenleşme skorları.",
        )
        display_cols = {
            "jersey_number": "Forma",
            "player": "Oyuncu",
            "position": "Pozisyon",
            "avg_x": "Ort. X",
            "avg_y": "Ort. Y",
            "out_strength": "Verilen Pas",
            "in_strength": "Alınan Pas",
            "total_strength": "Toplam Pas",
            "degree_centrality": "Degree",
            "betweenness_centrality": "Betweenness",
            "closeness_centrality": "Closeness",
            "eigenvector_centrality": "Eigenvector",
            "pagerank": "PageRank",
            "clustering_coefficient": "Clustering",
        }
        st.dataframe(
            centrality_df[list(display_cols.keys())].rename(columns=display_cols),
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = centrality_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Merkezilik Raporunu İndir (CSV)",
            data=csv_bytes,
            file_name=f"{file_prefix}_centrality.csv",
            mime="text/csv",
        )

        st.divider()
        col_adj, col_struct = st.columns([2, 1], gap="large")
        with col_adj:
            _bs_section_header(
                "Yönlü Paslaşma (Komşuluk) Matrisi",
                "Satırlar pası veren oyuncuyu, sütunlar pası alan oyuncuyu gösterir.",
            )
            adj_df = get_pass_adjacency_matrix(G, use_short_names=True)
            st.dataframe(adj_df, use_container_width=True)

        with col_struct:
            _bs_section_header("Ağ Yapısal Özeti", "Makro topoloji ve mekansal göstergeler.")
            struct_rows = [
                ("Düğüm Sayısı (İlk 11)", summary["num_nodes"]),
                ("Aktif Yönlü Kanal", summary["num_edges"]),
                ("Ağ Yoğunluğu (Density)", f"{summary['density']:.4f}"),
                ("Karşılıklılık (Reciprocity)", f"{summary['reciprocity']:.4f}"),
                ("Ort. Üçgenleşme (Clustering)", f"{summary['avg_clustering']:.4f}"),
                ("Derece Merkezileşmesi", f"{summary['degree_centralization']:.4f}"),
                ("Küresel Verimlilik", f"{summary['global_efficiency']:.4f}"),
                ("Zayıf Bağlı Bileşen", summary["weak_components"]),
                ("Güçlü Bağlı Bileşen (SCC)", summary["strong_components"]),
                ("Yönlü / Yönsüz Bağlantılılık (k / k_u)", f"{summary['directed_edge_connectivity']} / {summary['undirected_edge_connectivity']}"),
                ("En Büyük Klik Boyutu (C_q)", summary["maximal_clique_size"]),
                ("Takım Ağırlık Merkezi (X, Y)", f"({summary['team_centroid_x']}, {summary['team_centroid_y']})"),
                ("Taktiksel Derinlik / Genişlik", f"{summary['tactical_depth']}m / {summary['tactical_width']}m"),
            ]
            st.table(pd.DataFrame(struct_rows, columns=["Metrik", "Değer"]))

    with tab_marking:
        _bs_section_header(
            "Taktiksel Bire Bir Markaj (Düğüm İzolasyonu) Simülasyonu",
            "Seçilen oyuncu değişikliği segmentinde hedef oyuncu ağdan izole edildiğinde yoğunluk, verimlilik ve merkezilikte oluşan kırılma.",
        )

        mark_seg_bundles = evo_data["bundles"]
        mark_seg_indices = list(range(len(mark_seg_bundles)))

        ctrl_seg_col, ctrl_player_col = st.columns(2, gap="medium")
        with ctrl_seg_col:
            selected_mark_seg_idx = st.selectbox(
                "Analiz Edilecek Maç Kesiti (Değişiklik Segmenti)",
                options=mark_seg_indices,
                index=0,
                format_func=lambda i: str(mark_seg_bundles[i]["segment"]["label"]),
                key=f"mark_seg_select_{match_id}_{_slugify(selected_team)}",
            )

        active_mark_bundle = mark_seg_bundles[selected_mark_seg_idx]
        selected_mark_seg = active_mark_bundle["segment"]
        G_seg = active_mark_bundle["graph"]
        cent_seg = active_mark_bundle["centrality_df"]

        seg_player_options = (
            cent_seg["player"].tolist()
            if not cent_seg.empty
            else list(G_seg.nodes())
        )
        seg_primary_hub = (
            select_primary_playmaker(cent_seg)
            if not cent_seg.empty
            else (seg_player_options[0] if seg_player_options else "")
        )
        seg_default_target_idx = (
            seg_player_options.index(seg_primary_hub)
            if seg_primary_hub in seg_player_options
            else 0
        )
        seg_players_in_set = set(selected_mark_seg.get("players_in", []))

        def _format_mark_player_option(p_name: str) -> str:
            short_lbl = G_seg.nodes[p_name].get("short_name", format_player_short_name(p_name))
            jersey_no = int(G_seg.nodes[p_name].get("jersey_number", 0))
            pos_lbl = str(G_seg.nodes[p_name].get("position", ""))
            jersey_prefix = f"#{jersey_no} " if jersey_no > 0 else ""
            new_suffix = " (Yeni Giren)" if p_name in seg_players_in_set else ""
            pos_suffix = f" — {pos_lbl}" if pos_lbl and pos_lbl != "Unknown" else ""
            return f"{jersey_prefix}{short_lbl}{new_suffix}{pos_suffix}"

        with ctrl_player_col:
            target_player = st.selectbox(
                "Markaj Uygulanacak Oyuncu",
                options=seg_player_options,
                index=seg_default_target_idx,
                format_func=_format_mark_player_option,
                key=f"mark_target_{match_id}_{_slugify(selected_team)}_seg{selected_mark_seg['segment_id']}",
            )

        if active_mark_bundle["fallback_used"]:
            st.info(
                f"Seçilen kısa segmentte ({selected_mark_seg['label']}) mevcut minimum pas eşiği "
                f"(≥ {min_pass_count}) çizgeyi boş bıraktığı için otomatik olarak "
                f"min_pass_count = 1 uygulandı."
            )

        sim_res = simulate_man_marking(G_seg, target_player=target_player)
        new_pm = sim_res["new_playmaker"]
        new_pm_short = G_seg.nodes[new_pm].get("short_name", new_pm) if new_pm in G_seg else new_pm

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _bs_kpi_card(
                "Devre Dışı Kalan Pas",
                f"{sim_res['removed_passes']} Pas",
                f"-{sim_res['pass_loss_pct']:.1f}%",
                "danger",
            )
        with m2:
            _bs_kpi_card(
                "Markaj Sonrası Yoğunluk",
                f"{sim_res['density_after']:.3f}",
                f"{sim_res['density_change_pct']:+.1f}%",
                "success" if sim_res["density_change_pct"] >= 0 else "danger",
            )
        with m3:
            _bs_kpi_card(
                "Küresel Verimlilik",
                f"{sim_res['efficiency_after']:.2f}",
                f"-{sim_res['efficiency_drop_pct']:.1f}%",
                "danger",
            )
        with m4:
            _bs_kpi_card(
                "Yeni Birincil Oyun Kurucu",
                new_pm_short,
                "Ağ Koptu!" if sim_res["is_fragmented"] else "Bağlı Kaldı",
                "danger" if sim_res["is_fragmented"] else "success",
            )

        seg_mark_banner = (
            f"Segment #{selected_mark_seg['segment_id']} ({selected_mark_seg['label']})  •  {match_banner}"
        )
        fig_mark = plot_marking_comparison(
            G_before=G_seg,
            simulation_result=sim_res,
            match_label=seg_mark_banner,
            color_metric=color_metric,
        )
        mark_png_bytes = _figure_to_png_bytes(fig_mark)
        st.pyplot(fig_mark, use_container_width=True)
        plt.close(fig_mark)

        st.download_button(
            label="Markaj Karşılaştırma Haritasını İndir (PNG)",
            data=mark_png_bytes,
            file_name=(
                f"{file_prefix}_segment_{selected_mark_seg['segment_id']:02d}"
                f"_marking_{_slugify(sim_res['target_short_name'])}.png"
            ),
            mime="image/png",
        )

        st.divider()
        col_rank, col_shift = st.columns(2, gap="large")
        with col_rank:
            _bs_section_header(
                "Tüm Oyuncuların Markaj Etki Sıralaması",
                f"{selected_mark_seg['label']} kesitinde hangi oyuncuya markaj uygulanırsa pas ağı en yüksek hasarı alır?",
            )
            impact_df = rank_players_by_marking_impact(G_seg)
            impact_cols = {
                "short_name": "Oyuncu",
                "position": "Pozisyon",
                "removed_passes": "Kayıp Pas",
                "pass_loss_pct": "Pas Kaybı (%)",
                "efficiency_drop_pct": "Verim Kaybı (%)",
                "tactical_impact_score": "Kırılganlık Skoru",
            }
            st.dataframe(
                impact_df[list(impact_cols.keys())].rename(columns=impact_cols),
                use_container_width=True,
                hide_index=True,
            )

        with col_shift:
            _bs_section_header(
                "Kalan Oyuncuların Merkezilik Kayması",
                f"{selected_mark_seg['label']} kesitinde {sim_res['target_short_name']} izole edildiğinde sorumluluğu devralanlar.",
            )
            shift_cols = {
                "short_name": "Oyuncu",
                "eigenvector_before": "Eigen (Önce)",
                "eigenvector_after": "Eigen (Sonra)",
                "eigenvector_delta": "Eigen Δ",
                "betweenness_delta": "Betweenness Δ",
                "passes_lost_with_marked": "Koparılan Pas",
            }
            st.dataframe(
                sim_res["centrality_comparison_df"][list(shift_cols.keys())].rename(
                    columns=shift_cols
                ),
                use_container_width=True,
                hide_index=True,
            )

    with tab_compare:
        _bs_section_header(
            f"{home_team} vs {away_team} — Karşılaştırmalı Pas Ağı Analizi",
            "Her iki takımın makro, mezo ve dayanıklılık göstergelerinin yan yana değerlendirmesi.",
        )
        other_team = away_team if selected_team == home_team else home_team
        other_bundle = _run_team_pipeline(
            events_df=events_df,
            team_name=other_team,
            min_pass_count=min_pass_count,
            exclude_throw_ins=exclude_throw_ins,
        )
        home_bundle = active_bundle if selected_team == home_team else other_bundle
        away_bundle = other_bundle if selected_team == home_team else active_bundle

        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            fig_h = plot_pass_network(
                G=home_bundle["graph"],
                centrality_df=home_bundle["centrality_df"],
                network_summary=home_bundle["summary"],
                match_label=match_banner,
                color_metric=color_metric,
            )
            st.pyplot(fig_h, use_container_width=True)
            plt.close(fig_h)

        with c_right:
            fig_a = plot_pass_network(
                G=away_bundle["graph"],
                centrality_df=away_bundle["centrality_df"],
                network_summary=away_bundle["summary"],
                match_label=match_banner,
                color_metric=color_metric,
            )
            st.pyplot(fig_a, use_container_width=True)
            plt.close(fig_a)

        hs_sum = home_bundle["summary"]
        as_sum = away_bundle["summary"]
        hs_mot = home_bundle["motifs"]
        as_mot = away_bundle["motifs"]
        comp_table = pd.DataFrame(
            [
                ("Diziliş", home_bundle["preprocessed"].formation, away_bundle["preprocessed"].formation),
                ("İlk Değişiklik Dakikası", f"{home_bundle['preprocessed'].cutoff_minute}'", f"{away_bundle['preprocessed'].cutoff_minute}'"),
                ("Ağdaki Toplam Pas", hs_sum["total_passes"], as_sum["total_passes"]),
                ("Aktif Pas Kanalı", hs_sum["num_edges"], as_sum["num_edges"]),
                ("Ağ Yoğunluğu (Density)", f"{hs_sum['density']:.4f}", f"{as_sum['density']:.4f}"),
                ("Karşılıklılık (Reciprocity)", f"{hs_sum['reciprocity']:.4f}", f"{as_sum['reciprocity']:.4f}"),
                ("Küresel Verimlilik", f"{hs_sum['global_efficiency']:.4f}", f"{as_sum['global_efficiency']:.4f}"),
                ("Derece Merkezileşmesi", f"{hs_sum['degree_centralization']:.4f}", f"{as_sum['degree_centralization']:.4f}"),
                ("Kenar Bağlantılılığı (k / k_u)", f"{hs_sum['directed_edge_connectivity']} / {hs_sum['undirected_edge_connectivity']}", f"{as_sum['directed_edge_connectivity']} / {as_sum['undirected_edge_connectivity']}"),
                ("En Büyük Klik Boyutu (C_q)", hs_sum["maximal_clique_size"], as_sum["maximal_clique_size"]),
                ("Ver-kaç Motifi (A→B→A)", f"{hs_mot['aba_count']} (%{hs_mot['aba_pct']:.1f})", f"{as_mot['aba_count']} (%{as_mot['aba_pct']:.1f})"),
                ("Üçgen Paslaşma (A→B→C→A)", f"{hs_mot['abca_count']} (%{hs_mot['abca_pct']:.1f})", f"{as_mot['abca_count']} (%{as_mot['abca_pct']:.1f})"),
                ("Ortalama Saha Konumu (X)", f"{hs_sum['team_centroid_x']}m", f"{as_sum['team_centroid_x']}m"),
                ("En Yüksek Eigenvector", hs_sum["top_eigenvector_player"], as_sum["top_eigenvector_player"]),
                ("En Yüksek Betweenness", hs_sum["top_betweenness_player"], as_sum["top_betweenness_player"]),
            ],
            columns=["Taktiksel Gösterge", home_team, away_team],
        )
        st.dataframe(comp_table, use_container_width=True, hide_index=True)

    with tab_evolution:
        _bs_section_header(
            f"{selected_team} — Oyuncu Değişikliği Sonrası Taktiksel Pas Ağı Evrimi",
            "Maç içindeki her oyuncu değişikliği bloğundan sonra oluşan aktif kadro, pas ağı ve makro metrik değişimleri.",
        )

        seg_bundles = evo_data["bundles"]
        timeline_df = evo_data["timeline_df"]
        evo_table_df = evo_data["table_df"]

        if len(seg_bundles) == 1:
            _bs_alert(
                f"<strong>Bilgi:</strong> {html.escape(selected_team)} bu maçta oyuncu değişikliği "
                f"yapmadığı için maç tek bir taktiksel segment (İlk 11) olarak analiz edilmiştir.",
                muted=True,
            )

        if evo_data["fallback_labels"]:
            joined_fb = ", ".join(html.escape(lbl) for lbl in evo_data["fallback_labels"])
            _bs_alert(
                f"<strong>Kısa Segment Otomatik Eşik Uyarısı:</strong> Seçili minimum pas eşiği "
                f"(<strong>≥ {min_pass_count}</strong>) kısa süreli/az paslı şu segmentlerde çizgeyi "
                f"tamamen boş bıraktığı için otomatik olarak <strong>min_pass_count = 1</strong> "
                f"uygulandı: {joined_fb}."
            )

        _bs_subhead("Segment Bazlı Taktiksel Özet Tablosu")
        st.dataframe(evo_table_df, use_container_width=True, hide_index=True)

        st.divider()
        _bs_section_header(
            "Taktiksel Metriklerin Zaman Çizelgesi (2×2 Evrim Grafiği)",
            "Değişiklik dakikaları boyunca ağ yoğunluğu, küresel verimlilik, takım ağırlık merkezi X ve merkezileşme seyri.",
        )
        fig_evo_tl = plot_tactical_evolution_timeline(
            segments_summary_df=timeline_df,
            team_name=selected_team,
            match_title=match_banner,
        )
        tl_png_bytes = _figure_to_png_bytes(fig_evo_tl)
        st.pyplot(fig_evo_tl, use_container_width=True)
        plt.close(fig_evo_tl)

        st.download_button(
            label="Taktiksel Evrim Zaman Çizelgesini İndir (PNG)",
            data=tl_png_bytes,
            file_name=f"{file_prefix}_tactical_evolution_timeline.png",
            mime="image/png",
        )

        st.divider()
        _bs_section_header(
            "Segment Bazlı Pas Ağı Haritaları",
            "İlgili segmentte oyuna yeni dahil olan oyuncular parlak yeşil (#00e676) dış halka ile vurgulanır.",
        )

        view_mode = st.radio(
            "Segment Görünüm Modu",
            options=["2 Sütunlu Grid (Tüm Segmentler)", "Tekil Segment İnceleme"],
            index=0,
            horizontal=True,
        )

        if view_mode == "Tekil Segment İnceleme":
            seg_options = list(range(len(seg_bundles)))
            chosen_idx = st.selectbox(
                "İncelenecek Taktiksel Segmenti Seçin",
                options=seg_options,
                index=0,
                format_func=lambda i: (
                    f"Segment #{seg_bundles[i]['segment']['segment_id']}: "
                    f"{seg_bundles[i]['segment']['label']} "
                    f"({len(seg_bundles[i]['segment']['passes_df'])} pas)"
                ),
            )
            chosen_b = seg_bundles[chosen_idx]
            seg_obj = chosen_b["segment"]
            fig_seg = plot_substitution_segment_network(
                G=chosen_b["graph"],
                segment=seg_obj,
                centrality_df=chosen_b["centrality_df"],
                network_summary=chosen_b["summary"],
                match_label=match_banner,
                color_metric=color_metric,
            )
            seg_png = _figure_to_png_bytes(fig_seg)
            st.pyplot(fig_seg, use_container_width=True)
            plt.close(fig_seg)
            st.download_button(
                label=f"Segment #{seg_obj['segment_id']} Haritasını İndir (PNG)",
                data=seg_png,
                file_name=f"{file_prefix}_segment_{seg_obj['segment_id']:02d}.png",
                mime="image/png",
                key=f"dl_single_seg_{seg_obj['segment_id']}",
            )
        else:
            for row_start in range(0, len(seg_bundles), 2):
                grid_cols = st.columns(2, gap="medium")
                for offset in range(2):
                    b_idx = row_start + offset
                    if b_idx >= len(seg_bundles):
                        break
                    b_item = seg_bundles[b_idx]
                    seg_obj = b_item["segment"]
                    with grid_cols[offset]:
                        fig_seg = plot_substitution_segment_network(
                            G=b_item["graph"],
                            segment=seg_obj,
                            centrality_df=b_item["centrality_df"],
                            network_summary=b_item["summary"],
                            match_label=match_banner,
                            color_metric=color_metric,
                        )
                        seg_png = _figure_to_png_bytes(fig_seg)
                        st.pyplot(fig_seg, use_container_width=True)
                        plt.close(fig_seg)
                        st.download_button(
                            label=f"Segment #{seg_obj['segment_id']} İndir (PNG)",
                            data=seg_png,
                            file_name=f"{file_prefix}_segment_{seg_obj['segment_id']:02d}.png",
                            mime="image/png",
                            key=f"dl_grid_seg_{seg_obj['segment_id']}",
                            use_container_width=True,
                        )


if __name__ == "__main__":
    main()

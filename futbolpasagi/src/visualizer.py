from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from src.config import (
    DEFAULT_COLORMAP,
    MARKED_NODE_COLOR,
    PASS_ARROW_COLOR,
    PITCH_BG_COLOR,
    PITCH_GRASS_COLOR,
    PITCH_LENGTH,
    PITCH_LINE_COLOR,
    PITCH_TYPE,
    PITCH_WIDTH,
)
from src.metrics import compute_centrality_metrics, compute_network_summary

matplotlib.use("Agg")

METRIC_LABELS: dict[str, str] = {
    "eigenvector_centrality": "Eigenvector Centrality (Etki)",
    "betweenness_centrality": "Betweenness Centrality (Köprü)",
    "closeness_centrality": "Closeness Centrality (Erişim)",
    "degree_centrality": "Degree Centrality (Bağlantı)",
    "pagerank": "PageRank",
    "total_strength": "Toplam Pas Hacmi",
}


def _draw_network_on_axis(
    pitch: Pitch,
    ax: plt.Axes,
    G: nx.DiGraph,
    centrality_df: pd.DataFrame,
    color_metric: str = "eigenvector_centrality",
    cmap_name: str = DEFAULT_COLORMAP,
    highlight_player: str | None = None,
) -> tuple[cm.ScalarMappable, float, float]:
    centrality_df = centrality_df.reset_index(drop=True)
    if color_metric not in centrality_df.columns:
        color_metric = "eigenvector_centrality"

    edges_data = list(G.edges(data=True))
    max_weight = max((d.get("weight", 1) for _, _, d in edges_data), default=1)

    for u, v, data in edges_data:
        x1, y1 = float(G.nodes[u].get("x", 60.0)), float(G.nodes[u].get("y", 40.0))
        x2, y2 = float(G.nodes[v].get("x", 60.0)), float(G.nodes[v].get("y", 40.0))
        dx, dy = x2 - x1, y2 - y1
        dist = float(np.hypot(dx, dy))
        if dist < 1.0:
            continue

        ux, uy = dx / dist, dy / dist
        nx_perp, ny_perp = -uy, ux
        offset = 1.05 if G.has_edge(v, u) else 0.0

        shrink = min(2.6, dist * 0.22)
        sx = x1 + ux * shrink + nx_perp * offset
        sy = y1 + uy * shrink + ny_perp * offset
        ex = x2 - ux * shrink + nx_perp * offset
        ey = y2 - uy * shrink + ny_perp * offset

        w = float(data.get("weight", 1))
        rel_w = w / float(max_weight)
        arrow_width = 1.1 + 3.6 * rel_w
        alpha = 0.28 + 0.62 * rel_w

        edge_color = (
            MARKED_NODE_COLOR
            if highlight_player and (u == highlight_player or v == highlight_player)
            else PASS_ARROW_COLOR
        )

        pitch.arrows(
            sx,
            sy,
            ex,
            ey,
            width=arrow_width,
            headwidth=3.6,
            headlength=3.4,
            color=edge_color,
            alpha=float(np.clip(alpha, 0.2, 0.95)),
            zorder=2,
            ax=ax,
        )

    if centrality_df.empty:
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        sm = cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap_name))
        return sm, 0.0, 1.0

    metric_vals = centrality_df[color_metric].to_numpy(dtype=float)
    vmin = float(np.min(metric_vals))
    vmax = float(np.max(metric_vals))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-3

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)
    node_colors = cmap(norm(metric_vals))

    strengths = centrality_df["total_strength"].to_numpy(dtype=float)
    max_str = float(np.max(strengths)) if len(strengths) > 0 and np.max(strengths) > 0 else 1.0
    node_sizes = 340.0 + 780.0 * (strengths / max_str)

    pitch.scatter(
        centrality_df["avg_x"],
        centrality_df["avg_y"],
        s=node_sizes,
        c=node_colors,
        edgecolors="#f0f6fc",
        linewidth=2.0,
        alpha=0.97,
        zorder=4,
        ax=ax,
    )

    if highlight_player and highlight_player in set(centrality_df["player"]):
        hp_row = centrality_df[centrality_df["player"] == highlight_player].iloc[0]
        hp_idx = int(centrality_df[centrality_df["player"] == highlight_player].index[0])
        pitch.scatter(
            [hp_row["avg_x"]],
            [hp_row["avg_y"]],
            s=[node_sizes[hp_idx] * 1.48],
            facecolors="none",
            edgecolors=MARKED_NODE_COLOR,
            linewidth=3.0,
            linestyle="--",
            zorder=5,
            ax=ax,
        )

    text_outline = [patheffects.withStroke(linewidth=2.8, foreground=PITCH_BG_COLOR)]

    for idx, row in centrality_df.iterrows():
        px, py = float(row["avg_x"]), float(row["avg_y"])
        rgba = node_colors[idx]
        luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        num_color = "#0b1320" if luminance > 0.53 else "#ffffff"

        jersey = int(row.get("jersey_number", 0))
        jersey_txt = str(jersey) if jersey > 0 else ""
        if jersey_txt:
            ax.text(
                px,
                py,
                jersey_txt,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=num_color,
                zorder=6,
            )

        label_y = float(np.clip(py + 3.6, 2.5, PITCH_WIDTH - 1.8))
        ax.text(
            px,
            label_y,
            str(row["short_name"]),
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color="#f0f6fc",
            path_effects=text_outline,
            zorder=7,
        )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm, vmin, vmax


def plot_pass_network(
    G: nx.DiGraph,
    centrality_df: pd.DataFrame | None = None,
    network_summary: dict[str, Any] | None = None,
    match_label: str = "",
    color_metric: str = "eigenvector_centrality",
    cmap_name: str = DEFAULT_COLORMAP,
    highlight_player: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    if centrality_df is None:
        centrality_df = compute_centrality_metrics(G)
    if network_summary is None:
        network_summary = compute_network_summary(G, centrality_df)

    pitch = Pitch(
        pitch_type=PITCH_TYPE,
        pitch_color=PITCH_GRASS_COLOR,
        line_color=PITCH_LINE_COLOR,
        linewidth=1.5,
        goal_type="box",
    )

    fig, ax = pitch.draw(figsize=(13.5, 9.2))
    fig.patch.set_facecolor(PITCH_BG_COLOR)

    sm, _, _ = _draw_network_on_axis(
        pitch=pitch,
        ax=ax,
        G=G,
        centrality_df=centrality_df,
        color_metric=color_metric,
        cmap_name=cmap_name,
        highlight_player=highlight_player,
    )

    cx = network_summary.get("team_centroid_x", PITCH_LENGTH / 2.0)
    cy = network_summary.get("team_centroid_y", PITCH_WIDTH / 2.0)
    ax.scatter(
        [cx],
        [cy],
        marker="+",
        s=140,
        color="#56d364",
        linewidths=2.0,
        alpha=0.85,
        zorder=3,
    )

    team_name = G.graph.get("team_name", "Takım")
    formation = G.graph.get("formation", "Bilinmiyor")
    cutoff_min = G.graph.get("cutoff_minute", 90)
    has_sub = G.graph.get("has_substitution", False)
    min_pass = G.graph.get("min_pass_count", 1)
    window_str = f"0' - {cutoff_min}' (İlk Değişiklik Kesimi)" if has_sub else f"0' - {cutoff_min}' (Tam Maç)"

    title_main = f"{team_name} — Taktiksel Pas Ağı ({formation})"
    subtitle_top = f"{match_label}  |  Kesit: {window_str}  |  Min. Pas Eşiği: {min_pass}" if match_label else f"Kesit: {window_str}  |  Min. Pas Eşiği: {min_pass}"
    kpi_line = (
        f"Düğüm: {network_summary['num_nodes']}   •   "
        f"Yönlü Kanal: {network_summary['num_edges']}   •   "
        f"Başarılı Pas: {network_summary['total_passes']}   •   "
        f"Yoğunluk (Density): {network_summary['density']:.3f}   •   "
        f"Karşılıklılık: {network_summary['reciprocity']:.3f}"
    )

    fig.suptitle(
        title_main,
        fontsize=16,
        fontweight="bold",
        color="#f0f6fc",
        y=0.975,
    )
    ax.set_title(
        f"{subtitle_top}\n{kpi_line}",
        fontsize=10.2,
        color="#8b949e",
        pad=10,
    )

    ax.text(
        60.0,
        82.6,
        "HÜCUM YÖNÜ  (X: 0 ➔ 120)   |   Düğüm Boyutu: Pas Hacmi   |   Ok Kalınlığı: Pas Frekansı",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#8b949e",
        fontweight="bold",
    )

    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        fraction=0.036,
        pad=0.055,
        aspect=38,
    )
    cbar.set_label(
        METRIC_LABELS.get(color_metric, color_metric),
        color="#cdd9e5",
        fontsize=9.5,
        fontweight="bold",
    )
    cbar.ax.xaxis.set_tick_params(color="#cdd9e5", labelcolor="#cdd9e5", labelsize=8.5)
    cbar.outline.set_edgecolor("#30363d")

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    return fig


def plot_marking_comparison(
    G_before: nx.DiGraph,
    simulation_result: dict[str, Any],
    match_label: str = "",
    color_metric: str = "eigenvector_centrality",
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    G_after: nx.DiGraph = simulation_result["graph_after"]
    cent_before: pd.DataFrame = simulation_result["centrality_before"]
    cent_after: pd.DataFrame = simulation_result["centrality_after"]
    target_player: str = simulation_result["target_player"]
    target_short: str = simulation_result["target_short_name"]

    pitch = Pitch(
        pitch_type=PITCH_TYPE,
        pitch_color=PITCH_GRASS_COLOR,
        line_color=PITCH_LINE_COLOR,
        linewidth=1.4,
        goal_type="box",
    )

    fig, axes = pitch.grid(
        nrows=1,
        ncols=2,
        figheight=7.8,
        grid_width=0.94,
        space=0.04,
        axis=False,
        title_height=0.12,
        endnote_height=0.04,
    )
    fig.patch.set_facecolor(PITCH_BG_COLOR)

    ax_left = axes["pitch"][0]
    ax_right = axes["pitch"][1]

    _draw_network_on_axis(
        pitch=pitch,
        ax=ax_left,
        G=G_before,
        centrality_df=cent_before,
        color_metric=color_metric,
        highlight_player=target_player,
    )
    _draw_network_on_axis(
        pitch=pitch,
        ax=ax_right,
        G=G_after,
        centrality_df=cent_after,
        color_metric=color_metric,
    )

    ax_left.set_title(
        f"MARKAJ ÖNCESİ (Hedef: {target_short})\n"
        f"Pas: {simulation_result['summary_before']['total_passes']}  |  "
        f"Yoğunluk: {simulation_result['density_before']:.3f}  |  "
        f"Verimlilik: {simulation_result['efficiency_before']:.2f}",
        fontsize=10.5,
        fontweight="bold",
        color="#f0f6fc",
        pad=8,
    )

    ax_right.set_title(
        f"MARKAJ SONRASI ({target_short} İzole Edildi)\n"
        f"Pas Kaybı: -%{simulation_result['pass_loss_pct']:.1f}  |  "
        f"Yoğunluk: {simulation_result['density_after']:.3f}  |  "
        f"Verimlilik Kaybı: -%{simulation_result['efficiency_drop_pct']:.1f}",
        fontsize=10.5,
        fontweight="bold",
        color="#ff7b72",
        pad=8,
    )

    team_name = G_before.graph.get("team_name", "Takım")
    header = f"{team_name} — Taktiksel Bire Bir Markaj Simülasyonu"
    if match_label:
        header = f"{header}  |  {match_label}"

    axes["title"].text(
        0.5,
        0.55,
        header,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#f0f6fc",
    )
    axes["endnote"].text(
        0.5,
        0.5,
        f"Kırmızı Kesikli Halka: Markaja Alınan Oyuncu ({target_short})   |   "
        f"Markaj Sonrası Yeni Oyun Kurucu: {simulation_result['new_playmaker']}   |   "
        f"Hücum Yönü: Sol ➔ Sağ",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#8b949e",
        fontweight="bold",
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    return fig


SUB_IN_RING_COLOR: str = "#00e676"


def plot_substitution_segment_network(
    G: nx.DiGraph,
    segment: dict[str, Any] | None = None,
    players_in: list[str] | None = None,
    centrality_df: pd.DataFrame | None = None,
    network_summary: dict[str, Any] | None = None,
    match_label: str = "",
    color_metric: str = "eigenvector_centrality",
    cmap_name: str = DEFAULT_COLORMAP,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    if centrality_df is None:
        centrality_df = compute_centrality_metrics(G)
    if network_summary is None:
        network_summary = compute_network_summary(G, centrality_df)

    cent_reset = centrality_df.reset_index(drop=True)
    if players_in is None:
        if segment is not None and "players_in" in segment:
            players_in = list(segment["players_in"])
        else:
            players_in = list(G.graph.get("players_in", []))

    pitch = Pitch(
        pitch_type=PITCH_TYPE,
        pitch_color=PITCH_GRASS_COLOR,
        line_color=PITCH_LINE_COLOR,
        linewidth=1.5,
        goal_type="box",
    )

    fig, ax = pitch.draw(figsize=(13.5, 9.2))
    fig.patch.set_facecolor(PITCH_BG_COLOR)

    sm, _, _ = _draw_network_on_axis(
        pitch=pitch,
        ax=ax,
        G=G,
        centrality_df=cent_reset,
        color_metric=color_metric,
        cmap_name=cmap_name,
    )

    if players_in and not cent_reset.empty:
        strengths = cent_reset["total_strength"].to_numpy(dtype=float)
        max_str = float(np.max(strengths)) if len(strengths) > 0 and np.max(strengths) > 0 else 1.0
        node_sizes = 340.0 + 780.0 * (strengths / max_str)
        in_set = set(players_in)

        for idx, row in cent_reset.iterrows():
            if str(row["player"]) in in_set:
                px, py = float(row["avg_x"]), float(row["avg_y"])
                base_s = float(node_sizes[idx])
                pitch.scatter(
                    [px],
                    [py],
                    s=[base_s * 1.72],
                    facecolors="none",
                    edgecolors=SUB_IN_RING_COLOR,
                    linewidth=5.5,
                    alpha=0.25,
                    zorder=4.8,
                    ax=ax,
                )
                pitch.scatter(
                    [px],
                    [py],
                    s=[base_s * 1.46],
                    facecolors="none",
                    edgecolors=SUB_IN_RING_COLOR,
                    linewidth=3.0,
                    linestyle="-",
                    zorder=5.2,
                    ax=ax,
                )

    cx = network_summary.get("team_centroid_x", PITCH_LENGTH / 2.0)
    cy = network_summary.get("team_centroid_y", PITCH_WIDTH / 2.0)
    ax.scatter(
        [cx],
        [cy],
        marker="+",
        s=140,
        color=SUB_IN_RING_COLOR,
        linewidths=2.0,
        alpha=0.88,
        zorder=3,
    )

    team_name = G.graph.get("team_name", "Takım")
    formation = (
        segment.get("formation")
        if segment and segment.get("formation")
        else G.graph.get("formation", "Bilinmiyor")
    )
    seg_id = (
        segment.get("segment_id")
        if segment and segment.get("segment_id") is not None
        else G.graph.get("segment_id", 1)
    )
    seg_label = (
        segment.get("label")
        if segment and segment.get("label")
        else G.graph.get("segment_label", "")
    )
    duration_min = (
        segment.get("duration_minutes")
        if segment and segment.get("duration_minutes") is not None
        else G.graph.get("duration_minutes", 0)
    )

    min_pass = G.graph.get("min_pass_count", 1)
    fallback_used = bool(G.graph.get("min_pass_fallback", False))
    req_min_pass = G.graph.get("requested_min_pass_count", min_pass)
    if fallback_used:
        min_pass_str = f"Min. Pas: 1 (Kısa segment otomatik yedek; seçili: {req_min_pass})"
    else:
        min_pass_str = f"Min. Pas Eşiği: {min_pass}"

    title_main = f"{team_name} — Segment #{seg_id}: {seg_label} ({formation})"
    meta_parts = [p for p in (match_label, f"Süre: {duration_min} dk", min_pass_str) if p]
    subtitle_top = "  |  ".join(meta_parts)
    kpi_line = (
        f"Aktif Kanal: {network_summary['num_edges']}   •   "
        f"Ağ Pası: {network_summary['total_passes']}   •   "
        f"Yoğunluk: {network_summary['density']:.3f}   •   "
        f"Verimlilik: {network_summary['global_efficiency']:.2f}   •   "
        f"Centroid X: {network_summary['team_centroid_x']:.1f}m"
    )

    fig.suptitle(
        title_main,
        fontsize=15.0,
        fontweight="bold",
        color="#f5f5f5",
        y=0.975,
    )
    ax.set_title(
        f"{subtitle_top}\n{kpi_line}",
        fontsize=9.8,
        color="#a3a3a3",
        pad=10,
    )

    footer_note = (
        "Yeşil Dış Halka (#00e676): Bu Segmentte Oyuna Girenler   |   "
        "HÜCUM YÖNÜ (X: 0 ➔ 120)   |   Düğüm Boyutu: Pas Hacmi"
        if players_in
        else "İlk 11 Başlangıç Segmenti   |   HÜCUM YÖNÜ (X: 0 ➔ 120)   |   Düğüm Boyutu: Pas Hacmi"
    )
    ax.text(
        60.0,
        82.6,
        footer_note,
        ha="center",
        va="top",
        fontsize=8.6,
        color=SUB_IN_RING_COLOR if players_in else "#9ca3af",
        fontweight="bold",
    )

    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        fraction=0.036,
        pad=0.055,
        aspect=38,
    )
    cbar.set_label(
        METRIC_LABELS.get(color_metric, color_metric),
        color="#d4d4d4",
        fontsize=9.5,
        fontweight="bold",
    )
    cbar.ax.xaxis.set_tick_params(color="#d4d4d4", labelcolor="#d4d4d4", labelsize=8.5)
    cbar.outline.set_edgecolor("#2a2a2a")

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    return fig


def plot_tactical_evolution_timeline(
    segments_summary_df: pd.DataFrame,
    team_name: str,
    match_title: str,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    df = segments_summary_df.reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.2), facecolor=PITCH_BG_COLOR)
    fig.subplots_adjust(hspace=0.38, wspace=0.20, top=0.88, bottom=0.14)

    if df.empty:
        for ax in axes.flat:
            ax.set_facecolor("#141414")
            ax.text(0.5, 0.5, "Segment verisi yok", ha="center", va="center", color="#9ca3af")
        return fig

    if "short_label" in df.columns:
        x_labels = df["short_label"].astype(str).tolist()
    elif "label" in df.columns:
        x_labels = [str(lbl).replace(" (", "\n(") for lbl in df["label"]]
    else:
        x_labels = [f"Segment {i + 1}" for i in range(len(df))]

    x_idx = np.arange(len(df), dtype=float)
    tick_fontsize = 8.2 if len(df) >= 5 else 9.0

    panels = [
        (
            axes[0, 0],
            "density",
            "1. Ağ Yoğunluğu (Density)",
            "Yoğunluk [0 - 1]",
            "#ff6b00",
            "{:.3f}",
            None,
        ),
        (
            axes[0, 1],
            "global_efficiency",
            "2. Küresel Pas Verimliliği (Global Efficiency)",
            "Verimlilik",
            "#00e676",
            "{:.2f}",
            None,
        ),
        (
            axes[1, 0],
            "team_centroid_x",
            "3. Takım Ağırlık Merkezi X (Hücum / Savunma Hattı)",
            "Saha X Konumu (yard)",
            "#fbbf24",
            "{:.1f}m",
            60.0,
        ),
        (
            axes[1, 1],
            "degree_centralization",
            "4. Derece Merkezileşmesi (Centralization)",
            "Merkezileşme [0 - 1]",
            "#38bdf8",
            "{:.3f}",
            None,
        ),
    ]

    for ax, col, panel_title, y_label, color, fmt, ref_line in panels:
        ax.set_facecolor("#141414")
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        ax.plot(
            x_idx,
            vals,
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=7.5,
            markerfacecolor=color,
            markeredgecolor="#0a0a0a",
            markeredgewidth=1.5,
            zorder=4,
        )
        if len(x_idx) > 1:
            ax.fill_between(x_idx, vals, np.min(vals), color=color, alpha=0.10, zorder=2)

        if ref_line is not None:
            ax.axhline(
                ref_line,
                color="#737373",
                linestyle="--",
                linewidth=1.1,
                alpha=0.8,
                zorder=3,
            )
            ax.text(
                x_idx[-1] if len(x_idx) > 0 else 0.0,
                ref_line + 0.8,
                "Orta Saha (60m)",
                color="#9ca3af",
                fontsize=7.8,
                ha="right",
                va="bottom",
            )

        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        if ref_line is not None:
            vmin = min(vmin, ref_line - 4.0)
            vmax = max(vmax, ref_line + 4.0)
        span = max(vmax - vmin, 0.06 if ref_line is None else 6.0)
        ax.set_ylim(max(0.0, vmin - span * 0.22) if ref_line is None else vmin - span * 0.18, vmax + span * 0.28)

        if len(x_idx) == 1:
            ax.set_xlim(-0.5, 0.5)
        else:
            ax.set_xlim(-0.25, len(x_idx) - 0.75)

        for xi, val in zip(x_idx, vals):
            ax.annotate(
                fmt.format(val),
                xy=(xi, val),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#f5f5f5",
                zorder=5,
            )

        ax.set_title(panel_title, fontsize=10.8, fontweight="bold", color="#f5f5f5", pad=10)
        ax.set_ylabel(y_label, fontsize=8.8, color="#9ca3af")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels, fontsize=tick_fontsize, color="#d4d4d4")
        ax.tick_params(axis="y", colors="#9ca3af", labelsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.25, color="#3f3f46", zorder=1)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#2a2a2a")

    fig.suptitle(
        f"{team_name} — Oyuncu Değişiklikleri Boyunca Taktiksel Evrim Zaman Çizelgesi",
        fontsize=15.0,
        fontweight="bold",
        color="#f5f5f5",
        y=0.965,
    )
    fig.text(
        0.5,
        0.922,
        match_title,
        ha="center",
        va="center",
        fontsize=10.0,
        color="#9ca3af",
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    return fig

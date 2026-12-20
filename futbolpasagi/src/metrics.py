from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.config import EIGENVECTOR_MAX_ITER, EIGENVECTOR_TOL
from src.preprocessing import format_player_short_name

logger = logging.getLogger(__name__)


def compute_safe_eigenvector_centrality(
    G: nx.DiGraph,
    max_iter: int = EIGENVECTOR_MAX_ITER,
    tol: float = EIGENVECTOR_TOL,
    weight: str = "weight",
) -> dict[str, float]:
    nodes = list(G.nodes())
    if not nodes:
        return {}
    if G.number_of_edges() == 0:
        return {n: 0.0 for n in nodes}

    try:
        values = nx.eigenvector_centrality(
            G,
            max_iter=max_iter,
            tol=tol,
            weight=weight,
        )
        return {n: float(max(0.0, values.get(n, 0.0))) for n in nodes}
    except (nx.PowerIterationFailedConvergence, nx.NetworkXException) as exc:
        logger.warning(
            "Eigenvector Centrality yakınsama uyarısı (%s); "
            "eigenvector_centrality_numpy yedeği çalıştırılıyor.",
            exc,
        )

    try:
        values = nx.eigenvector_centrality_numpy(
            G,
            weight=weight,
            max_iter=max_iter,
        )
        return {n: float(max(0.0, values.get(n, 0.0))) for n in nodes}
    except Exception as exc:
        logger.warning(
            "eigenvector_centrality_numpy kopuk/dejenere çizge uyarısı (%s); "
            "bileşen tabanlı güvenli özvektör yedeğine geçiliyor.",
            exc,
        )

    scores: dict[str, float] = {n: 0.0 for n in nodes}
    nontrivial_sccs = [
        comp for comp in nx.strongly_connected_components(G) if len(comp) > 1
    ]

    if nontrivial_sccs:
        nontrivial_sccs.sort(
            key=lambda comp: (
                G.subgraph(comp).size(weight=weight),
                len(comp),
            ),
            reverse=True,
        )
        dom_comp = list(nontrivial_sccs[0])
        sub_g = G.subgraph(dom_comp).copy()

        if len(sub_g) >= 3:
            try:
                sub_vals = nx.eigenvector_centrality_numpy(
                    sub_g,
                    weight=weight,
                    max_iter=max_iter,
                )
                for n, val in sub_vals.items():
                    scores[n] = float(max(0.0, val))
                return scores
            except Exception:
                pass

        adj = nx.to_numpy_array(sub_g, nodelist=dom_comp, weight=weight, dtype=float)
        eigvals, eigvecs = np.linalg.eig(adj.T)
        idx = int(np.argmax(eigvals.real))
        vec = np.abs(eigvecs[:, idx].real)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        for n, val in zip(dom_comp, vec):
            scores[n] = float(val)
        return scores

    in_strengths = np.array(
        [float(G.in_degree(n, weight=weight)) for n in nodes],
        dtype=float,
    )
    norm = float(np.linalg.norm(in_strengths))
    if norm > 0:
        in_strengths = in_strengths / norm
    return {n: float(val) for n, val in zip(nodes, in_strengths)}


def compute_weighted_global_efficiency(
    G: nx.DiGraph,
    distance_attr: str = "distance",
) -> float:
    n = G.number_of_nodes()
    if n <= 1 or G.number_of_edges() == 0:
        return 0.0

    all_lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight=distance_attr))
    inv_sum = 0.0
    for u, targets in all_lengths.items():
        for v, dist in targets.items():
            if u != v and dist > 0:
                inv_sum += 1.0 / float(dist)

    return float(inv_sum / (n * (n - 1)))


def compute_degree_centralization(G: nx.DiGraph) -> float:
    n = G.number_of_nodes()
    if n <= 2:
        return 0.0

    deg_cent = list(nx.degree_centrality(G).values())
    max_c = max(deg_cent) if deg_cent else 0.0
    numerator = sum(max_c - c for c in deg_cent)
    max_possible = 2.0 * (n - 2)
    return float(np.clip(numerator / max_possible, 0.0, 1.0)) if max_possible > 0 else 0.0


def compute_centrality_metrics(G: nx.DiGraph) -> pd.DataFrame:
    nodes = list(G.nodes())
    if not nodes:
        return pd.DataFrame(
            columns=[
                "player",
                "short_name",
                "jersey_number",
                "position",
                "avg_x",
                "avg_y",
                "in_strength",
                "out_strength",
                "total_strength",
                "in_degree_centrality",
                "out_degree_centrality",
                "degree_centrality",
                "betweenness_centrality",
                "closeness_centrality",
                "eigenvector_centrality",
                "pagerank",
                "clustering_coefficient",
            ]
        )

    in_deg_c = nx.in_degree_centrality(G)
    out_deg_c = nx.out_degree_centrality(G)
    tot_deg_c = nx.degree_centrality(G)

    betweenness_c = (
        nx.betweenness_centrality(G, weight="distance", normalized=True)
        if G.number_of_edges() > 0
        else {n: 0.0 for n in nodes}
    )
    closeness_c = (
        nx.closeness_centrality(G, distance="distance")
        if G.number_of_edges() > 0
        else {n: 0.0 for n in nodes}
    )
    eigenvector_c = compute_safe_eigenvector_centrality(G, weight="weight")

    if G.number_of_edges() > 0:
        try:
            pagerank_c = nx.pagerank(G, weight="weight", max_iter=500)
        except nx.PowerIterationFailedConvergence:
            pagerank_c = {n: 1.0 / len(nodes) for n in nodes}
        clustering_c = nx.clustering(G, weight="weight")
    else:
        pagerank_c = {n: 1.0 / len(nodes) for n in nodes}
        clustering_c = {n: 0.0 for n in nodes}

    records: list[dict[str, Any]] = []
    for n in nodes:
        attrs = G.nodes[n]
        in_str = int(G.in_degree(n, weight="weight"))
        out_str = int(G.out_degree(n, weight="weight"))
        records.append(
            {
                "player": n,
                "short_name": attrs.get("short_name", n),
                "jersey_number": int(attrs.get("jersey_number", 0)),
                "position": attrs.get("position", "Unknown"),
                "avg_x": round(float(attrs.get("x", 60.0)), 2),
                "avg_y": round(float(attrs.get("y", 40.0)), 2),
                "in_strength": in_str,
                "out_strength": out_str,
                "total_strength": in_str + out_str,
                "in_degree_centrality": round(float(in_deg_c.get(n, 0.0)), 4),
                "out_degree_centrality": round(float(out_deg_c.get(n, 0.0)), 4),
                "degree_centrality": round(float(tot_deg_c.get(n, 0.0)), 4),
                "betweenness_centrality": round(float(betweenness_c.get(n, 0.0)), 4),
                "closeness_centrality": round(float(closeness_c.get(n, 0.0)), 4),
                "eigenvector_centrality": round(float(eigenvector_c.get(n, 0.0)), 4),
                "pagerank": round(float(pagerank_c.get(n, 0.0)), 4),
                "clustering_coefficient": round(float(clustering_c.get(n, 0.0)), 4),
            }
        )

    df = pd.DataFrame(records)
    return df.sort_values(
        by=["eigenvector_centrality", "betweenness_centrality", "total_strength"],
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)


def calculate_pass_motifs(passes_df: pd.DataFrame) -> dict[str, Any]:
    empty_result: dict[str, Any] = {
        "aba_count": 0,
        "abc_count": 0,
        "abca_count": 0,
        "total_motifs": 0,
        "aba_pct": 0.0,
        "abc_pct": 0.0,
        "abca_pct": 0.0,
        "top_triangles": [],
    }
    if passes_df is None or passes_df.empty:
        return empty_result

    required_cols = {"player", "pass_recipient"}
    if not required_cols.issubset(passes_df.columns):
        raise ValueError(
            f"calculate_pass_motifs için gerekli sütunlar eksik: {required_cols - set(passes_df.columns)}"
        )

    work_df = passes_df.copy()
    for col in ("minute", "second", "index"):
        if col not in work_df.columns:
            work_df[col] = np.arange(len(work_df), dtype=int)
        else:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce").fillna(0).astype(int)

    if "possession" not in work_df.columns:
        work_df["possession"] = 0
    else:
        work_df["possession"] = pd.to_numeric(work_df["possession"], errors="coerce").fillna(0).astype(int)

    work_df = work_df.sort_values(["minute", "second", "index"], kind="mergesort")

    aba_count = 0
    abc_count = 0
    abca_count = 0
    triangle_counter: Counter[tuple[str, str, str]] = Counter()

    for _, grp in work_df.groupby("possession", sort=True):
        chains: list[list[str]] = []
        current_chain: list[str] = []

        for passer, recipient in zip(grp["player"], grp["pass_recipient"]):
            if pd.isna(passer) or pd.isna(recipient):
                if len(current_chain) >= 3:
                    chains.append(current_chain)
                current_chain = []
                continue

            u = str(passer)
            v = str(recipient)
            if u == v:
                continue

            if not current_chain:
                current_chain = [u, v]
            elif current_chain[-1] == u:
                current_chain.append(v)
            else:
                if len(current_chain) >= 3:
                    chains.append(current_chain)
                current_chain = [u, v]

        if len(current_chain) >= 3:
            chains.append(current_chain)

        for chain in chains:
            for i in range(len(chain) - 2):
                a, b, c = chain[i], chain[i + 1], chain[i + 2]
                if a != b and c == a:
                    aba_count += 1
                elif len({a, b, c}) == 3:
                    abc_count += 1

            for i in range(len(chain) - 3):
                a, b, c, d = chain[i], chain[i + 1], chain[i + 2], chain[i + 3]
                if d == a and len({a, b, c}) == 3:
                    abca_count += 1
                    tri_key: tuple[str, str, str] = tuple(sorted((a, b, c)))
                    triangle_counter[tri_key] += 1

    total_motifs = aba_count + abc_count + abca_count
    if total_motifs > 0:
        aba_pct = round((aba_count / total_motifs) * 100.0, 2)
        abc_pct = round((abc_count / total_motifs) * 100.0, 2)
        abca_pct = round((abca_count / total_motifs) * 100.0, 2)
    else:
        aba_pct = abc_pct = abca_pct = 0.0

    sorted_triangles = sorted(
        triangle_counter.items(),
        key=lambda item: (-item[1], item[0]),
    )[:5]

    top_triangles = [
        {
            "players": tri_players,
            "short_names": tuple(format_player_short_name(p) for p in tri_players),
            "triangle_label": " ↔ ".join(format_player_short_name(p) for p in tri_players),
            "count": int(cnt),
        }
        for tri_players, cnt in sorted_triangles
    ]

    return {
        "aba_count": int(aba_count),
        "abc_count": int(abc_count),
        "abca_count": int(abca_count),
        "total_motifs": int(total_motifs),
        "aba_pct": aba_pct,
        "abc_pct": abc_pct,
        "abca_pct": abca_pct,
        "top_triangles": top_triangles,
    }


def calculate_resilience_metrics(G: nx.DiGraph) -> dict[str, Any]:
    if G is None or G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return {
            "directed_edge_connectivity": 0,
            "undirected_edge_connectivity": 0,
            "maximal_clique_size": 0,
            "maximal_cliques": [],
        }

    undirected_g = G.to_undirected()

    if G.number_of_nodes() < 2:
        directed_k = 0
        undirected_k = 0
    else:
        try:
            directed_k = int(nx.edge_connectivity(G))
        except nx.NetworkXException:
            directed_k = 0

        try:
            undirected_k = int(nx.edge_connectivity(undirected_g))
        except nx.NetworkXException:
            undirected_k = 0

    try:
        all_cliques = [sorted(str(node) for node in clique) for clique in nx.find_cliques(undirected_g)]
    except nx.NetworkXException:
        all_cliques = []

    max_clique_size = max((len(c) for c in all_cliques), default=0)
    if max_clique_size < 2:
        max_clique_size = 0
        maximal_cliques: list[list[str]] = []
    else:
        maximal_cliques = sorted(c for c in all_cliques if len(c) == max_clique_size)

    return {
        "directed_edge_connectivity": directed_k,
        "undirected_edge_connectivity": undirected_k,
        "maximal_clique_size": int(max_clique_size),
        "maximal_cliques": maximal_cliques,
    }


def compute_network_summary(
    G: nx.DiGraph,
    centrality_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    total_passes = int(sum(d.get("weight", 0) for _, _, d in G.edges(data=True)))

    density = float(nx.density(G)) if num_nodes > 1 else 0.0
    reciprocity = float(nx.reciprocity(G) or 0.0) if num_edges > 0 else 0.0
    avg_clustering = (
        float(nx.average_clustering(G, weight="weight"))
        if num_nodes > 0 and num_edges > 0
        else 0.0
    )
    global_efficiency = compute_weighted_global_efficiency(G)
    centralization = compute_degree_centralization(G)

    weak_comps = nx.number_weakly_connected_components(G) if num_nodes > 0 else 0
    strong_comps = nx.number_strongly_connected_components(G) if num_nodes > 0 else 0
    largest_scc = (
        max((len(c) for c in nx.strongly_connected_components(G)), default=0)
        if num_nodes > 0
        else 0
    )

    xs = np.array([float(G.nodes[n].get("x", 60.0)) for n in G.nodes()], dtype=float)
    ys = np.array([float(G.nodes[n].get("y", 40.0)) for n in G.nodes()], dtype=float)
    weights = np.array(
        [max(1, int(G.degree(n, weight="weight"))) for n in G.nodes()],
        dtype=float,
    )

    if len(xs) > 0:
        centroid_x = float(np.average(xs, weights=weights))
        centroid_y = float(np.average(ys, weights=weights))
        tactical_depth = float(np.max(xs) - np.min(xs))
        tactical_width = float(np.max(ys) - np.min(ys))
    else:
        centroid_x, centroid_y, tactical_depth, tactical_width = 60.0, 40.0, 0.0, 0.0

    if centrality_df is None:
        centrality_df = compute_centrality_metrics(G)

    if not centrality_df.empty:
        top_eigen = str(
            centrality_df.sort_values("eigenvector_centrality", ascending=False).iloc[0]["player"]
        )
        top_betw = str(
            centrality_df.sort_values("betweenness_centrality", ascending=False).iloc[0]["player"]
        )
        top_str = str(
            centrality_df.sort_values("total_strength", ascending=False).iloc[0]["player"]
        )
    else:
        top_eigen = top_betw = top_str = "Yok"

    resilience = calculate_resilience_metrics(G)

    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "total_passes": total_passes,
        "density": round(density, 4),
        "reciprocity": round(reciprocity, 4),
        "avg_clustering": round(avg_clustering, 4),
        "global_efficiency": round(global_efficiency, 4),
        "degree_centralization": round(centralization, 4),
        "weak_components": int(weak_comps),
        "strong_components": int(strong_comps),
        "largest_scc_size": int(largest_scc),
        "is_weakly_connected": bool(weak_comps == 1) if num_nodes > 0 else False,
        "team_centroid_x": round(centroid_x, 2),
        "team_centroid_y": round(centroid_y, 2),
        "tactical_depth": round(tactical_depth, 2),
        "tactical_width": round(tactical_width, 2),
        "top_eigenvector_player": top_eigen,
        "top_betweenness_player": top_betw,
        "top_strength_player": top_str,
        "directed_edge_connectivity": resilience["directed_edge_connectivity"],
        "undirected_edge_connectivity": resilience["undirected_edge_connectivity"],
        "maximal_clique_size": resilience["maximal_clique_size"],
        "maximal_cliques": resilience["maximal_cliques"],
    }


def select_primary_playmaker(centrality_df: pd.DataFrame) -> str:
    if centrality_df.empty:
        raise ValueError("Boş merkezilik tablosundan oyun kurucu seçilemez.")

    df = centrality_df.copy()
    max_str = float(df["total_strength"].max()) or 1.0
    norm_str = df["total_strength"] / max_str
    df["_composite"] = (
        0.40 * df["eigenvector_centrality"]
        + 0.35 * df["betweenness_centrality"]
        + 0.25 * norm_str
    )
    return str(df.sort_values("_composite", ascending=False).iloc[0]["player"])


def simulate_man_marking(
    G: nx.DiGraph,
    target_player: str | None = None,
) -> dict[str, Any]:
    if G.number_of_nodes() == 0:
        raise ValueError("Boş pas çizgesi üzerinde markaj simülasyonu çalıştırılamaz.")

    centrality_before = compute_centrality_metrics(G)
    summary_before = compute_network_summary(G, centrality_before)

    if target_player is None:
        target_player = select_primary_playmaker(centrality_before)

    if target_player not in G:
        raise ValueError(
            f"Markaj hedefi '{target_player}' çizgede bulunamadı. "
            f"Mevcut oyuncular: {list(G.nodes())}"
        )

    target_attrs = G.nodes[target_player]
    G_after = G.copy()
    G_after.remove_node(target_player)

    centrality_after = compute_centrality_metrics(G_after)
    summary_after = compute_network_summary(G_after, centrality_after)

    removed_passes = summary_before["total_passes"] - summary_after["total_passes"]
    pass_loss_pct = (
        (removed_passes / summary_before["total_passes"]) * 100.0
        if summary_before["total_passes"] > 0
        else 0.0
    )

    density_change_pct = (
        ((summary_after["density"] - summary_before["density"]) / summary_before["density"]) * 100.0
        if summary_before["density"] > 0
        else 0.0
    )

    efficiency_drop_pct = (
        (
            (summary_before["global_efficiency"] - summary_after["global_efficiency"])
            / summary_before["global_efficiency"]
        )
        * 100.0
        if summary_before["global_efficiency"] > 0
        else 0.0
    )

    before_sub = centrality_before[centrality_before["player"] != target_player][
        [
            "player",
            "short_name",
            "position",
            "eigenvector_centrality",
            "betweenness_centrality",
            "total_strength",
        ]
    ].rename(
        columns={
            "eigenvector_centrality": "eigenvector_before",
            "betweenness_centrality": "betweenness_before",
            "total_strength": "strength_before",
        }
    )

    after_sub = centrality_after[
        [
            "player",
            "eigenvector_centrality",
            "betweenness_centrality",
            "total_strength",
        ]
    ].rename(
        columns={
            "eigenvector_centrality": "eigenvector_after",
            "betweenness_centrality": "betweenness_after",
            "total_strength": "strength_after",
        }
    )

    comparison_df = pd.merge(before_sub, after_sub, on="player", how="inner")
    comparison_df["eigenvector_delta"] = (
        comparison_df["eigenvector_after"] - comparison_df["eigenvector_before"]
    ).round(4)
    comparison_df["betweenness_delta"] = (
        comparison_df["betweenness_after"] - comparison_df["betweenness_before"]
    ).round(4)
    comparison_df["passes_lost_with_marked"] = (
        comparison_df["strength_before"] - comparison_df["strength_after"]
    )
    comparison_df = comparison_df.sort_values(
        "eigenvector_after", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    new_playmaker = (
        select_primary_playmaker(centrality_after)
        if not centrality_after.empty
        else "Yok"
    )

    return {
        "target_player": target_player,
        "target_short_name": target_attrs.get("short_name", target_player),
        "target_jersey": int(target_attrs.get("jersey_number", 0)),
        "target_position": target_attrs.get("position", "Unknown"),
        "removed_passes": int(removed_passes),
        "pass_loss_pct": round(pass_loss_pct, 2),
        "density_before": summary_before["density"],
        "density_after": summary_after["density"],
        "density_change_pct": round(density_change_pct, 2),
        "efficiency_before": summary_before["global_efficiency"],
        "efficiency_after": summary_after["global_efficiency"],
        "efficiency_drop_pct": round(efficiency_drop_pct, 2),
        "clustering_before": summary_before["avg_clustering"],
        "clustering_after": summary_after["avg_clustering"],
        "weak_components_before": summary_before["weak_components"],
        "weak_components_after": summary_after["weak_components"],
        "largest_scc_before": summary_before["largest_scc_size"],
        "largest_scc_after": summary_after["largest_scc_size"],
        "is_fragmented": bool(
            summary_after["weak_components"] > summary_before["weak_components"]
        ),
        "new_playmaker": new_playmaker,
        "summary_before": summary_before,
        "summary_after": summary_after,
        "centrality_before": centrality_before,
        "centrality_after": centrality_after,
        "centrality_comparison_df": comparison_df,
        "graph_after": G_after,
    }


def rank_players_by_marking_impact(G: nx.DiGraph) -> pd.DataFrame:
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for player in G.nodes():
        sim = simulate_man_marking(G, target_player=player)
        frag_bonus = 10.0 if sim["is_fragmented"] else 0.0
        impact_score = (
            0.50 * max(0.0, sim["efficiency_drop_pct"])
            + 0.40 * sim["pass_loss_pct"]
            + 0.10 * max(0.0, -sim["density_change_pct"])
            + frag_bonus
        )
        rows.append(
            {
                "player": player,
                "short_name": sim["target_short_name"],
                "jersey_number": sim["target_jersey"],
                "position": sim["target_position"],
                "removed_passes": sim["removed_passes"],
                "pass_loss_pct": sim["pass_loss_pct"],
                "efficiency_drop_pct": sim["efficiency_drop_pct"],
                "density_before": sim["density_before"],
                "density_after": sim["density_after"],
                "density_change_pct": sim["density_change_pct"],
                "weak_components_after": sim["weak_components_after"],
                "is_fragmented": sim["is_fragmented"],
                "new_playmaker": sim["new_playmaker"],
                "tactical_impact_score": round(impact_score, 2),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("tactical_impact_score", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )

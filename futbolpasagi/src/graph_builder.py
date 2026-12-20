from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd

from src.preprocessing import PreprocessedPassData


def build_pass_network(
    player_positions_df: pd.DataFrame,
    pass_pairs_df: pd.DataFrame,
    min_pass_count: int = 1,
    graph_metadata: dict[str, Any] | None = None,
) -> nx.DiGraph:
    threshold = max(1, int(min_pass_count))
    meta = dict(graph_metadata or {})
    meta["min_pass_count"] = threshold
    G = nx.DiGraph(**meta)

    for _, row in player_positions_df.iterrows():
        player_name = str(row["player"])
        G.add_node(
            player_name,
            x=float(row["avg_x"]),
            y=float(row["avg_y"]),
            short_name=str(row.get("short_name", player_name)),
            jersey_number=int(row.get("jersey_number", 0)),
            position=str(row.get("position", "Unknown")),
            player_id=int(row.get("player_id", 0)),
            passes_made=int(row.get("passes_made", 0)),
            passes_received=int(row.get("passes_received", 0)),
            total_involvement=int(row.get("total_involvement", 0)),
        )

    if not pass_pairs_df.empty:
        filtered_edges = pass_pairs_df[pass_pairs_df["pass_count"] >= threshold]
        for _, edge in filtered_edges.iterrows():
            u = str(edge["passer"])
            v = str(edge["recipient"])
            if u == v or u not in G or v not in G:
                continue
            weight = int(edge["pass_count"])
            G.add_edge(
                u,
                v,
                weight=weight,
                pass_count=weight,
                distance=1.0 / float(weight),
                avg_pass_length=float(edge.get("avg_pass_length", 0.0)),
            )

    return G


def build_pass_network_from_preprocessed(
    preprocessed: PreprocessedPassData,
    min_pass_count: int = 1,
) -> nx.DiGraph:
    metadata = {
        "team_name": preprocessed.team_name,
        "formation": preprocessed.formation,
        "cutoff_minute": preprocessed.cutoff_minute,
        "cutoff_second": preprocessed.cutoff_second,
        "has_substitution": preprocessed.has_substitution,
        "first_sub_off": preprocessed.first_sub_off,
        "first_sub_on": preprocessed.first_sub_on,
    }
    return build_pass_network(
        player_positions_df=preprocessed.player_positions_df,
        pass_pairs_df=preprocessed.pass_pairs_df,
        min_pass_count=min_pass_count,
        graph_metadata=metadata,
    )


def get_pass_adjacency_matrix(G: nx.DiGraph, use_short_names: bool = True) -> pd.DataFrame:
    nodes = list(G.nodes())
    if not nodes:
        return pd.DataFrame()
    labels = [
        G.nodes[n].get("short_name", n) if use_short_names else n
        for n in nodes
    ]
    mat = nx.to_pandas_adjacency(G, nodelist=nodes, weight="weight", dtype=int)
    mat.index = labels
    mat.columns = labels
    return mat


def build_segment_pass_network(
    segment: dict[str, Any],
    team_name: str,
    min_pass_count: int = 2,
) -> tuple[nx.DiGraph, int, bool]:
    requested = max(1, int(min_pass_count))
    base_meta = {
        "team_name": team_name,
        "formation": segment.get("formation", "Bilinmiyor"),
        "segment_id": int(segment.get("segment_id", 1)),
        "segment_label": str(segment.get("label", "")),
        "start_minute": int(segment.get("start_minute", 0)),
        "end_minute": int(segment.get("end_minute", 90)),
        "duration_minutes": int(segment.get("duration_minutes", 90)),
        "players_in": list(segment.get("players_in", [])),
        "players_out": list(segment.get("players_out", [])),
        "requested_min_pass_count": requested,
        "min_pass_fallback": False,
    }

    G = build_pass_network(
        player_positions_df=segment["player_positions_df"],
        pass_pairs_df=segment["pass_pairs_df"],
        min_pass_count=requested,
        graph_metadata=base_meta,
    )

    is_short_or_sparse = (
        int(segment.get("duration_minutes", 0)) < 15
        or len(segment.get("passes_df", ())) < 25
        or G.number_of_edges() == 0
    )
    if (
        requested > 1
        and is_short_or_sparse
        and G.number_of_edges() == 0
        and not segment["pass_pairs_df"].empty
    ):
        fallback_meta = dict(base_meta)
        fallback_meta["min_pass_fallback"] = True
        G = build_pass_network(
            player_positions_df=segment["player_positions_df"],
            pass_pairs_df=segment["pass_pairs_df"],
            min_pass_count=1,
            graph_metadata=fallback_meta,
        )
        return G, 1, True

    return G, requested, False

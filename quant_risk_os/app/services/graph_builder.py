from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd


def build_transaction_graph(transactions: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    if transactions.empty:
        return graph

    grouped = (
        transactions.groupby(["sender_account_id", "receiver_account_id"], observed=True)
        .agg(edge_count=("transaction_id", "count"), edge_amount=("amount", "sum"), fraud_edges=("is_fraud", "sum"))
        .reset_index()
    )
    for row in grouped.itertuples(index=False):
        graph.add_edge(
            row.sender_account_id,
            row.receiver_account_id,
            weight=float(row.edge_amount),
            count=int(row.edge_count),
            fraud_edges=int(row.fraud_edges),
        )
    return graph


def compute_graph_features(
    transactions: pd.DataFrame,
    known_fraud_accounts: set[str] | None = None,
) -> pd.DataFrame:
    if transactions.empty:
        return pd.DataFrame(columns=["account_id"])

    graph = build_transaction_graph(transactions)
    undirected = graph.to_undirected()
    nodes = list(graph.nodes)

    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight") if graph.number_of_edges() else {}
    clustering = nx.clustering(undirected) if undirected.number_of_nodes() else {}
    components = list(nx.connected_components(undirected))
    component_size = {node: len(component) for component in components for node in component}

    if known_fraud_accounts is None:
        fraud_accounts = set(transactions.loc[transactions["is_fraud"], "sender_account_id"]) | set(
            transactions.loc[transactions["is_fraud"], "receiver_account_id"]
        )
    else:
        fraud_accounts = set(known_fraud_accounts)
    distance_to_fraud = _multi_source_distance(undirected, fraud_accounts, cutoff=4)
    cycle_accounts = _cycle_indicator_accounts(graph)

    out_degree = dict(graph.out_degree())
    in_degree = dict(graph.in_degree())
    weighted_out = dict(graph.out_degree(weight="weight"))
    weighted_in = dict(graph.in_degree(weight="weight"))

    features = pd.DataFrame(
        {
            "account_id": nodes,
            "sender_degree": [float(out_degree.get(node, 0)) for node in nodes],
            "receiver_degree": [float(in_degree.get(node, 0)) for node in nodes],
            "weighted_sender_degree": [float(weighted_out.get(node, 0.0)) for node in nodes],
            "weighted_receiver_degree": [float(weighted_in.get(node, 0.0)) for node in nodes],
            "pagerank": [float(pagerank.get(node, 0.0)) for node in nodes],
            "clustering_coefficient": [float(clustering.get(node, 0.0)) for node in nodes],
            "connected_component_size": [float(component_size.get(node, 1)) for node in nodes],
            "distance_to_known_fraud": [float(distance_to_fraud.get(node, 5)) for node in nodes],
            "cycle_indicator": [float(node in cycle_accounts) for node in nodes],
        }
    )
    return features


def graph_evidence_for_account(transactions: pd.DataFrame, account_id: str, max_neighbors: int = 8) -> dict[str, Any]:
    if transactions.empty:
        return {"account_id": account_id, "neighbors": [], "paths_to_fraud": [], "component_size": 0}

    graph = build_transaction_graph(transactions)
    if account_id not in graph:
        return {"account_id": account_id, "neighbors": [], "paths_to_fraud": [], "component_size": 0}

    undirected = graph.to_undirected()
    fraud_accounts = set(transactions.loc[transactions["is_fraud"], "sender_account_id"]) | set(
        transactions.loc[transactions["is_fraud"], "receiver_account_id"]
    )
    neighbors = []
    for neighbor in list(undirected.neighbors(account_id))[:max_neighbors]:
        edge_data = graph.get_edge_data(account_id, neighbor, default={}) or graph.get_edge_data(
            neighbor, account_id, default={}
        )
        neighbors.append(
            {
                "account_id": neighbor,
                "is_known_fraud": neighbor in fraud_accounts,
                "edge_count": int(edge_data.get("count", 0)),
                "edge_amount": round(float(edge_data.get("weight", 0.0)), 2),
            }
        )

    paths = []
    for fraud_node in list(fraud_accounts)[:100]:
        if fraud_node == account_id:
            continue
        try:
            path = nx.shortest_path(undirected, account_id, fraud_node)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if 1 < len(path) <= 4:
            paths.append(path)
        if len(paths) >= 3:
            break

    component_size = len(nx.node_connected_component(undirected, account_id))
    suspicious_neighbor_count = sum(1 for item in neighbors if item["is_known_fraud"])
    return {
        "account_id": account_id,
        "neighbors": neighbors,
        "paths_to_fraud": paths,
        "component_size": component_size,
        "suspicious_neighbor_count": suspicious_neighbor_count,
        "has_cycle_evidence": account_id in _cycle_indicator_accounts(graph),
    }


def _multi_source_distance(graph: nx.Graph, sources: set[str], cutoff: int = 4) -> dict[str, int]:
    if not sources:
        return {}
    distance = {source: 0 for source in sources if source in graph}
    queue: deque[str] = deque(distance)
    while queue:
        node = queue.popleft()
        if distance[node] >= cutoff:
            continue
        for neighbor in graph.neighbors(node):
            if neighbor not in distance:
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)
    return distance


def _cycle_indicator_accounts(graph: nx.DiGraph) -> set[str]:
    cycle_nodes: set[str] = set()
    for source, target in graph.edges:
        if graph.has_edge(target, source):
            cycle_nodes.add(source)
            cycle_nodes.add(target)

    sampled_nodes = list(graph.nodes)[:2_000]
    subgraph = graph.subgraph(sampled_nodes)
    try:
        for cycle in nx.simple_cycles(subgraph, length_bound=4):
            cycle_nodes.update(cycle)
            if len(cycle_nodes) > 2_000:
                break
    except TypeError:
        for cycle in nx.simple_cycles(subgraph):
            if len(cycle) <= 4:
                cycle_nodes.update(cycle)
            if len(cycle_nodes) > 2_000:
                break
    return cycle_nodes


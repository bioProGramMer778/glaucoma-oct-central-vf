"""Humphrey 24-2 grid coordinates, eight-region definitions, 4-connected cluster labeling, and severity-matched pairing."""

import csv
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import networkx as nx
import numpy as np

from .paths import VF_GRID_CSV

OPPOSITE_HEMIFIELDS = "opposite_hemifields"
SAME_HEMIFIELD_DIFF_RADIUS = "same_hemifield_different_radius"

# Standard Humphrey 24-2 8x9 grid column indices per row (omitting blind spots)
ROW_COLUMNS = (
    range(3, 7),
    range(2, 8),
    range(1, 9),
    (*range(7), 8),
    (*range(7), 8),
    range(1, 9),
    range(2, 8),
    range(3, 7),
)


@dataclass
class ClusterCase:
    """Single-eye 24-2 Total Deviation cluster representation for severity-matched pairing."""

    case_id: str
    md: float
    td: dict
    low_count: int
    largest_size: int
    main_cluster: Optional[tuple]
    exclusion: str

    @property
    def mean_cluster_td(self):
        return sum(self.td[p] for p in self.main_cluster) / len(self.main_cluster)

    @property
    def centroid(self):
        return tuple(sum(axis) / len(axis) for axis in zip(*self.main_cluster))

    @property
    def radius(self):
        return float(np.hypot(*self.centroid))

    @property
    def hemifield(self):
        return "upper" if self.centroid[1] > 0 else "lower"


def point_map(fieldnames):
    """Map released 52 TD column names onto fixation-centered 24-2 coordinates (temporal/superior positive)."""
    names = [f"td{i}" for i in range(1, 55) if i not in (25, 34)]
    actual = [name for name in fieldnames if name.startswith("td") and name[2:].isdigit()]
    if actual != names:
        raise ValueError("Summary table TD column names or order do not match standard 52-point layout")
    cells = [(row, col) for row, cols in enumerate(ROW_COLUMNS) for col in cols]
    return [
        {
            "td": name,
            "matrix_row": row + 1,
            "matrix_col": col + 1,
            "x_deg_temporal_positive": -27 + 6 * col,
            "y_deg_superior_positive": 21 - 6 * row,
        }
        for name, (row, col) in zip(names, cells)
    ]


def load_vf_grid(csv_path=VF_GRID_CSV):
    """Load the 52-location 24-2 coordinate dictionary and return (rows, positions)."""
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    positions = [(int(r["x_deg_temporal_positive"]), int(r["y_deg_superior_positive"])) for r in rows]
    return rows, positions


def find_clusters(low_points):
    """Group 6-degree horizontal/vertical neighbors within the same visual hemifield."""
    remaining = set(low_points)
    clusters = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        cluster = [start]
        for x, y in cluster:
            for dx, dy in ((-6, 0), (6, 0), (0, -6), (0, 6)):
                neighbor = (x + dx, y + dy)
                if neighbor in remaining and (y > 0) == (neighbor[1] > 0):
                    remaining.remove(neighbor)
                    cluster.append(neighbor)
        clusters.append(tuple(sorted(cluster)))
    return clusters


def select_cluster(case_id, md, td, threshold=-6.0):
    """Identify the unique largest (ties broken by deepest sum) qualifying cluster (>=3 points)."""
    low = [point for point, value in td.items() if value <= threshold]
    clusters = find_clusters(low)
    largest_size = max(map(len, clusters), default=0)
    if largest_size < 3:
        return ClusterCase(case_id, md, td, len(low), largest_size, None, "largest_cluster_under_3")
    largest = [cluster for cluster in clusters if len(cluster) == largest_size]
    deepest_sum = min(sum(td[point] for point in cluster) for cluster in largest)
    finalists = [cluster for cluster in largest if sum(td[point] for point in cluster) == deepest_sum]
    if len(finalists) > 1:
        return ClusterCase(case_id, md, td, len(low), largest_size, None, "tied_main_clusters")
    return ClusterCase(case_id, md, td, len(low), largest_size, finalists[0], "")


def build_pair_graph(cases, radial_gap=6.0, condition=lambda a, b: True):
    """Build severity-matched bipartite/non-overlapping graph maximizing independent pairs."""
    graph = nx.Graph()
    graph.add_nodes_from(cases)
    max_pairs = len(cases) // 2
    for a, b in combinations(cases.values(), 2):
        md_gap = abs(round(a.md * 100) - round(b.md * 100))
        count_gap = abs(a.low_count - b.low_count)
        if md_gap > 100 or count_gap > 2 or not condition(a, b):
            continue
        if a.hemifield != b.hemifield:
            category = OPPOSITE_HEMIFIELDS
        elif abs(a.radius - b.radius) >= radial_gap:
            category = SAME_HEMIFIELD_DIFF_RADIUS
        else:
            continue
        cost = md_gap * (2 * max_pairs + 1) + count_gap
        graph.add_edge(a.case_id, b.case_id, weight=-cost, category=category)
    return graph


def max_weight_matching(graph, category=None, prefer_same=False):
    """Compute maximum-cardinality minimum-cost non-overlapping eye pairs."""
    if category is not None:
        graph = graph.edge_subgraph(
            (a, b) for a, b, data in graph.edges(data=True) if data["category"] == category
        )
    if prefer_same and graph.number_of_edges():
        graph = graph.copy()
        priority = max(abs(data["weight"]) for _, _, data in graph.edges(data=True)) * len(graph) + 1
        for _, _, data in graph.edges(data=True):
            if data["category"] == SAME_HEMIFIELD_DIFF_RADIUS:
                data["weight"] += priority
    pairs = sorted(tuple(sorted(pair)) for pair in nx.max_weight_matching(graph, maxcardinality=True))
    return [(a, b, graph[a][b]["category"]) for a, b in pairs]


def zones(positions):
    """Partition 52 24-2 coordinates into 8 regions (4 central <=12 deg, 4 peripheral >12 deg) and adjacent pairs."""
    p = np.asarray(positions)
    x, y = p.T
    radial = np.hypot(x, y)
    regions = []
    for upper in (True, False):
        for temporal in (True, False):
            for central in (True, False):
                name = ("upper" if upper else "lower") + ("_temporal" if temporal else "_nasal")
                name += "_central" if central else "_peripheral"
                group = np.flatnonzero(((y > 0) == upper) & ((x > 0) == temporal) & ((radial <= 12) == central))
                pairs = [(a, b) for a in group for b in group if a < b and abs(p[a] - p[b]).sum() == 6]
                regions.append((name, np.array(pairs, dtype=int)))
    return regions


def regional_targets(y, positions, regions, cutoff=-6):
    """Label each of the 8 regions positive if it holds >=2 adjacent points from a qualifying (>=3-pt) cluster."""
    membership = []
    for row in y:
        clusters = find_clusters([p for p, td in zip(positions, row) if td <= cutoff])
        low = {p for group in clusters if len(group) >= 3 for p in group}
        membership.append([p in low for p in positions])
    return np.column_stack([np.any(np.array(membership)[:, pairs].all(axis=2), axis=1) for _, pairs in regions])


def regional_scores(y, regions):
    """Aggregate predicted 52-point TD severity scores into 8 region scores via max over adjacent pair minima."""
    return np.column_stack([np.max(np.min(-y[:, pairs], axis=2), axis=1) for _, pairs in regions])


def low_pair_masks(td, positions, regions, cutoff=-6):
    """Return per-region boolean masks over constituent adjacent pairs (used for repeat-VF concordance)."""
    membership = np.zeros(td.shape, dtype=bool)
    for i, values in enumerate(td):
        groups = find_clusters([point for point, value in zip(positions, values) if value <= cutoff])
        members = {point for group in groups if len(group) >= 3 for point in group}
        membership[i] = [point in members for point in positions]
    return [membership[:, pairs].all(axis=2) for _, pairs in regions]

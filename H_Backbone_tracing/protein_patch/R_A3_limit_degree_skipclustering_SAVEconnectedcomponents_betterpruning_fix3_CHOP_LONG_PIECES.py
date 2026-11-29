"""Protein patch tracer copied from the original CHOP_LONG_PIECES script."""

from collections import defaultdict, deque
import copy
import json
import os
from pathlib import Path

import numpy as np

from H_Backbone_tracing.common.density_pruning import (
    edge_density_score as _standard_edge_density_score,
    limit_edges_global as _standard_limit_edges_global,
)
from H_Backbone_tracing.common.graph import build_distance_graph, save_graph_pdb
from H_Backbone_tracing.common.volume import load_thresholded_coords


def point_to_segment_distance(p, a, b):
    """
    Distance from point p to segment a-b.
    """
    ab = b - a
    ap = p - a

    denom = np.dot(ab, ab)
    if denom == 0:
        return np.linalg.norm(p - a)

    t = np.dot(ap, ab) / denom
    t = np.clip(t, 0.0, 1.0)

    closest = a + t * ab
    return np.linalg.norm(p - closest)


def cylinder_voxel_count(voxels, a, b, radius):
    """
    Count voxels within a cylinder defined by segment a-b.
    """
    count = 0

    for p in voxels:
        if point_to_segment_distance(p, a, b) <= radius:
            count += 1

    return count


def cylinder_voxel_density(voxels, a, b, radius):
    """
    Returns voxel density inside cylinder:
    count / cylinder volume
    """

    ab = b - a
    L = np.linalg.norm(ab)
    if L == 0:
        return 0

    voxel_count = 0

    for p in voxels:
        # distance to segment axis
        ap = p - a
        ab_unit = ab / L

        t = np.dot(ap, ab_unit)
        if t < 0 or t > L:
            continue  # outside segment bounds

        closest = a + t * ab_unit
        dist = np.linalg.norm(p - closest)

        if dist <= radius:
            voxel_count += 1

    # cylinder volume
    volume = np.pi * radius**2 * L

    return voxel_count / volume


# Preserve the legacy metric argument while sharing the standard vectorized scorer.
def edge_density_score(coords, em_voxels, i, j, radius, metric="raw_count"):
    if metric not in {"raw_count", "normalized_by_length"}:
        raise ValueError("metric to be 'raw_count' or 'normalized_by_length'")

    normalized_score = _standard_edge_density_score(coords, em_voxels, i, j, radius)
    if metric == "normalized_by_length":
        return normalized_score

    length = float(np.linalg.norm(coords[j] - coords[i]))
    if length == 0:
        return 0
    return int(round(normalized_score * length))


def limit_edges_global(coords, edges, em_voxels, radius=2.0, max_degree=2):
    return _standard_limit_edges_global(
        coords,
        edges,
        em_voxels,
        radius=radius,
        max_degree=max_degree,
    )


def load_coords_from_pdb(pdb_path, atom_name="CA"):
    """
    Read coordinates from a PDB file.

    Parameters
    ----------
    pdb_path : str
        Path to clustered PDB file
    atom_name : str or None
        Atom name to read (e.g. "CA").
        If None, read all ATOM/HETATM records.

    Returns
    -------
    coords : (N, 3) ndarray
    """

    coords = []

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue

            if atom_name is not None:
                name = line[12:16].strip()
                if name != atom_name:
                    continue

            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append((z, y, x))   # the rest of the code uses z,y,x. Trivially easy to change to x,y,z; just change this line

    if not coords:
        raise ValueError(f"No atoms read from {pdb_path}")

    return np.asarray(coords, dtype=np.float32)


def get_connected_components(n_nodes, edges):
    """
    Returns list of components, each as a list of node indices.
    """

    adj = [[] for _ in range(n_nodes)]

    for e in edges:
        i, j = e[:2]
        adj[i].append(j)
        adj[j].append(i)

    visited = [False] * n_nodes
    components = []

    for start in range(n_nodes):
        if visited[start]:
            continue

        stack = [start]
        comp = []

        while stack:
            node = stack.pop()
            if visited[node]:
                continue

            visited[node] = True
            comp.append(node)

            for nei in adj[node]:
                if not visited[nei]:
                    stack.append(nei)

        components.append(comp)

    return components


def save_components_as_pdbs(coords, edges, components, output_dir, prefix="component"):
    os.makedirs(output_dir, exist_ok=True)
    output_paths = []
    for i, comp in enumerate(components):
        comp_set = set(comp)

        comp_coords = coords[comp]

        # remap indices (IMPORTANT)
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(comp)}

        comp_edges = []
        for e in edges:
            a, b = e[:2]
            if a in comp_set and b in comp_set:
                comp_edges.append((index_map[a], index_map[b]))

        out_path = os.path.join(output_dir, f"{prefix}_{i}.pdb")
        save_graph_pdb(comp_coords, comp_edges, out_path)
        output_paths.append(Path(out_path))
    return output_paths


def split_component(
    component,
    edges,
    max_piece_size,
    min_piece_size=1,
    strategy="best_parts",
    edge_scores=None,
):
    """Split an overlong degree-two component into contiguous pieces."""
    if max_piece_size is None:
        return [list(component)]
    if not isinstance(max_piece_size, int) or max_piece_size < 1:
        raise ValueError("max_piece_size must be a positive integer")
    if (
        not isinstance(min_piece_size, int)
        or min_piece_size < 1
        or min_piece_size > max_piece_size
    ):
        raise ValueError("min_piece_size must be an integer between 1 and max_piece_size")
    if strategy not in {"best_parts", "from_start", "from_end", "middle_out"}:
        raise ValueError(
            "strategy must be 'best_parts', 'from_start', 'from_end', or 'middle_out'"
        )
    if len(component) <= max_piece_size:
        return [list(component)]

    nodes = set(component)
    adjacency = {node: set() for node in nodes}
    for edge in edges:
        a, b = edge[:2]
        if a in nodes and b in nodes:
            adjacency[a].add(b)
            adjacency[b].add(a)

    if any(len(neighbors) > 2 for neighbors in adjacency.values()):
        raise ValueError("component splitting requires a degree-two path or cycle")

    scores = {
        (min(a, b), max(a, b)): score
        for (a, b), score in (edge_scores or {}).items()
    }

    def score_for(a, b):
        return scores.get((min(a, b), max(a, b)), 0.0)

    endpoints = [node for node, neighbors in adjacency.items() if len(neighbors) <= 1]
    if endpoints:
        start = min(endpoints)
    else:
        cycle_edges = [
            (a, b)
            for a in adjacency
            for b in adjacency[a]
            if a < b
        ]
        cut_edge = min(
            cycle_edges,
            key=lambda edge: (
                score_for(*edge) if strategy == "best_parts" else 0.0,
                edge,
            ),
        )
        adjacency[cut_edge[0]].remove(cut_edge[1])
        adjacency[cut_edge[1]].remove(cut_edge[0])
        start = min(cut_edge)

    ordered_nodes = []
    visited = set()
    previous = None
    current = start
    while current not in visited:
        visited.add(current)
        ordered_nodes.append(current)
        next_nodes = adjacency[current] - ({previous} if previous is not None else set())
        if not next_nodes:
            break
        previous, current = current, min(next_nodes)

    if len(ordered_nodes) != len(nodes):
        raise ValueError("could not order all nodes in the component")

    n_nodes = len(ordered_nodes)
    intervals = []

    if strategy == "from_start":
        intervals = [
            (start, min(start + max_piece_size, n_nodes))
            for start in range(0, n_nodes, max_piece_size)
        ]
    elif strategy == "from_end":
        intervals = [
            (max(0, end - max_piece_size), end)
            for end in range(n_nodes, 0, -max_piece_size)
        ]
    elif strategy == "middle_out":
        center_start = (n_nodes - max_piece_size) // 2
        center_end = center_start + max_piece_size
        intervals.append((center_start, center_end))

        left_end = center_start
        right_start = center_end
        while left_end > 0 or right_start < n_nodes:
            if left_end > 0:
                left_start = max(0, left_end - max_piece_size)
                intervals.append((left_start, left_end))
                left_end = left_start
            if right_start < n_nodes:
                right_end = min(n_nodes, right_start + max_piece_size)
                intervals.append((right_start, right_end))
                right_start = right_end
    else:
        edge_prefix = [0.0]
        for index in range(n_nodes - 1):
            edge_prefix.append(
                edge_prefix[-1]
                + score_for(ordered_nodes[index], ordered_nodes[index + 1])
            )

        # Each state stores retained-node count, edge support, piece count, and pieces.
        best = [None] * (n_nodes + 1)
        best[n_nodes] = (0, 0.0, 0, [])
        for start in range(n_nodes - 1, -1, -1):
            best_choice = best[start + 1]
            for size in range(max_piece_size, min_piece_size - 1, -1):
                end = start + size
                if end > n_nodes:
                    continue
                remaining = best[end]
                support = edge_prefix[end - 1] - edge_prefix[start]
                candidate = (
                    size + remaining[0],
                    support + remaining[1],
                    remaining[2] - 1,
                    [(start, end)] + remaining[3],
                )
                if candidate[:3] > best_choice[:3]:
                    best_choice = candidate
            best[start] = best_choice
        intervals = best[0][3]

    pieces = [
        ordered_nodes[start:end]
        for start, end in intervals
        if end - start >= min_piece_size
    ]
    return pieces


def repair_cycles(
    n_nodes,
    edges,
    superset_edges,
    edge_scores,
    max_degree=2,
    continuity_weight=0.25,  # 0.25
    continuity_depth=8,   # 4 might be too small, changed to 8, maybe increase continuity_weight too. make figure first, then crank this up to like 40, tried 20 and same result, might need to loosen the density improvement constraint
):

    def norm(e):
        a, b = e
        return (a, b) if a < b else (b, a)

    current_edges = {norm(e) for e in edges}
    superset_edges = {norm(e) for e in superset_edges}

    def build_adj(edge_set):
        adj = defaultdict(set)
        for u, v in edge_set:
            adj[u].add(v)
            adj[v].add(u)
        return adj

    def degrees(edge_set):
        deg = defaultdict(int)
        for u, v in edge_set:
            deg[u] += 1
            deg[v] += 1
        return deg

    def graph_density_score(edge_set):
        return sum(edge_scores.get(e, 0.0) for e in edge_set)

    def path_exists(adj, start, goal):
        if start == goal:
            return True

        q = deque([start])
        visited = {start}

        while q:
            node = q.popleft()

            for nbr in adj[node]:
                if nbr == goal:
                    return True

                if nbr not in visited:
                    visited.add(nbr)
                    q.append(nbr)

        return False

    def local_chain_length(adj, start, max_depth=4):
        """
        Count reachable nodes within a few hops.

        We deliberately cap this because:
        - 10 vs 12 residues isn't very important
        - distinguishes tiny fragments from long traces
        """

        q = deque([(start, 0)])
        visited = {start}
        count = 0

        while q:
            node, depth = q.popleft()

            if depth >= max_depth:
                continue

            for nbr in adj[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    count += 1
                    q.append((nbr, depth + 1))

        return count

    def continuity_bonus(adj, added_edges):
        """
        Reward repairs that attach to longer chains.
        """

        bonus = 0

        for u, v in added_edges:
            bonus += local_chain_length(adj, u, max_depth=continuity_depth)
            bonus += local_chain_length(adj, v, max_depth=continuity_depth)

            # bonus += min(local_chain_length(adj, u, max_depth=continuity_depth), continuity_depth)
            # bonus += min(local_chain_length(adj, v, max_depth=continuity_depth), continuity_depth)
            # print("u bonus:", local_chain_length(adj, u, max_depth=continuity_depth)); print("v bonus:", local_chain_length(adj, v, max_depth=continuity_depth))

        return bonus

    def find_cycle(edge_set):
        adj = build_adj(edge_set)
        deg = degrees(edge_set)

        visited = set()

        for start in range(n_nodes):

            if start in visited:
                continue

            stack = [start]
            comp_nodes = []

            while stack:
                node = stack.pop()

                if node in visited:
                    continue

                visited.add(node)
                comp_nodes.append(node)

                for nbr in adj[node]:
                    if nbr not in visited:
                        stack.append(nbr)

            if len(comp_nodes) > 2 and all(deg[n] == 2 for n in comp_nodes):

                cycle_edges = set()

                for n in comp_nodes:
                    for nbr in adj[n]:
                        cycle_edges.add(norm((n, nbr)))

                return list(cycle_edges)

        return None

    # # --------------------------------------------------
    # # MAIN LOOP
    # # --------------------------------------------------

    # while True:

    #     cycle_edges = find_cycle(current_edges)

    #     if cycle_edges is None:
    #         print("NO CYCLE FOUND")
    #         break
    #     print("FOUND CYCLE:", len(cycle_edges))

    #     base_adj = build_adj(current_edges)
    #     base_deg = degrees(current_edges)

    #     current_density = graph_density_score(current_edges)

    #     best_candidate = None
    #     best_repair_score = -np.inf

    #     # --------------------------------------------------
    #     # Try breaking EVERY edge in the cycle
    #     # --------------------------------------------------

    #     print("Trying cycle:", cycle_edges)
    #     for removed_edge in cycle_edges:

    #         trial = set(current_edges)
    #         trial.remove(removed_edge)

    #         deg = base_deg.copy()
    #         adj = copy.deepcopy(base_adj)

    #         u, v = removed_edge

    #         adj[u].remove(v)
    #         adj[v].remove(u)

    #         deg[u] -= 1
    #         deg[v] -= 1

    #         freed_nodes = (u, v)

    #         added_edges = []

    #         # ----------------------------------------------
    #         # Candidate replacement edges
    #         # ----------------------------------------------

    #         candidates = []

    #         for e in superset_edges:

    #             if e in trial:
    #                 continue

    #             x, y = e

    #             if x in freed_nodes or y in freed_nodes:
    #                 candidates.append(e)

    #         candidates.sort(
    #             key=lambda e: edge_scores.get(e, 0.0),
    #             reverse=True,
    #         )

    #         # ----------------------------------------------
    #         # Greedy refill
    #         # ----------------------------------------------

    #         for x, y in candidates:

    #             if deg[x] >= max_degree:
    #                 continue

    #             if deg[y] >= max_degree:
    #                 continue

    #             if path_exists(adj, x, y):
    #                 continue

    #             trial.add((x, y))

    #             adj[x].add(y)
    #             adj[y].add(x)

    #             deg[x] += 1
    #             deg[y] += 1

    #             added_edges.append((x, y))

    #         if not added_edges:
    #             print("no replacement edges")
    #             continue

    #         density_score = graph_density_score(trial)

    #         continuity_score = continuity_bonus(
    #             adj,
    #             added_edges,
    #         )

    #         repair_score = (
    #             density_score
    #             + continuity_weight * continuity_score
    #         )

    #         # Require at least no density regression
    #         if density_score < current_density:
    #             print("density regression", density_score - current_density)
    #             continue

    #         if repair_score > best_repair_score:
    #             best_repair_score = repair_score
    #             best_candidate = trial

    #         print("  break", removed_edge,
    #             "added", len(added_edges),
    #             "density", density_score,
    #             "density regression", density_score - current_density,
    #             "repair", repair_score)

    #     # --------------------------------------------------
    #     # No valid repair found
    #     # --------------------------------------------------

    #     if best_candidate is None:
    #         print("FAILED TO REPAIR CYCLE")
    #         break

    #     current_edges = best_candidate


    # --------------------------------------------------
    # NEW MAIN LOOP
    # --------------------------------------------------
    from itertools import combinations
    from math import inf

    while True:

        cycle_edges = find_cycle(current_edges)

        if cycle_edges is None:
            break

        base_adj = build_adj(current_edges)
        base_deg = degrees(current_edges)

        current_density = graph_density_score(current_edges)

        best_candidate = None
        best_repair_score = -inf

        cycle_edges = list(cycle_edges)

        # --------------------------------------------------
        # progressively try removing MORE edges from cycle
        # --------------------------------------------------
        max_remove = 3  # you can tune this (2 is usually enough)

        found_any_valid = False

        for k in range(1, max_remove + 1):

            if found_any_valid:
                break

            for removed_edges in combinations(cycle_edges, k):

                trial = set(current_edges)

                # adj = build_adj(current_edges)
                # deg = degrees(current_edges)
                deg = base_deg.copy()
                adj = copy.deepcopy(base_adj)

                freed_nodes = set()

                # -------------------------
                # remove k edges
                # -------------------------
                for u, v in removed_edges:
                    e = (u, v) if u < v else (v, u)

                    if e in trial:
                        trial.remove(e)

                    adj[u].discard(v)
                    adj[v].discard(u)

                    deg[u] -= 1
                    deg[v] -= 1

                    freed_nodes.add(u)
                    freed_nodes.add(v)

                # --------------------------------------------------
                # candidate edges (same logic as before)
                # --------------------------------------------------
                candidates = []
                for x, y in superset_edges:
                    if (x, y) in trial or (y, x) in trial:
                        continue
                    if x in freed_nodes or y in freed_nodes:
                        candidates.append((x, y))

                candidates.sort(
                    key=lambda e: edge_scores.get(e, 0.0),
                    reverse=True,
                )

                added_edges = []

                # --------------------------------------------------
                # greedy refill
                # --------------------------------------------------
                for x, y in candidates:

                    if deg[x] >= max_degree or deg[y] >= max_degree:
                        continue

                    if path_exists(adj, x, y):
                        continue

                    trial.add((x, y))
                    adj[x].add(y)
                    adj[y].add(x)

                    deg[x] += 1
                    deg[y] += 1

                    added_edges.append((x, y))

                # --------------------------------------------------
                # allow "pure deletion repair"
                # --------------------------------------------------
                density_score = graph_density_score(trial)

                continuity_score = continuity_bonus(adj, added_edges)

                repair_score = (
                    density_score
                    + continuity_weight * continuity_score
                )

                # accept even if no refill edges exist (IMPORTANT CHANGE)
                if density_score >= current_density or k > 1:

                    if repair_score > best_repair_score:
                        best_repair_score = repair_score
                        best_candidate = trial
                        found_any_valid = True

            # end combinations loop

        # --------------------------------------------------
        # no repair found at all
        # --------------------------------------------------
        if best_candidate is None:
            break

        current_edges = best_candidate

    return sorted(current_edges)

def main(
    use_clustered_pdb,
    ca_clustered_pdb_path,
    guardrail_scaffold_file,
    guardrail_threshold,
    guardrail_cylinder_radius,
    max_dist,
    max_degree,
    min_component_size,
    graph_output_dir,
    components_output_dir,
    verbose=False,
    max_piece_size=None,
    min_piece_size=None,
    split_strategy="best_parts",
):
    if max_piece_size is not None:
        if not isinstance(max_piece_size, int) or max_piece_size < 1:
            raise ValueError("max_piece_size must be a positive integer")
        min_piece_size = min_component_size if min_piece_size is None else min_piece_size
        if (
            not isinstance(min_piece_size, int)
            or min_piece_size < 1
            or min_piece_size > max_piece_size
        ):
            raise ValueError("min_piece_size must be an integer between 1 and max_piece_size")
        if split_strategy not in {"best_parts", "from_start", "from_end", "middle_out"}:
            raise ValueError(
                "split_strategy must be 'best_parts', 'from_start', 'from_end', or 'middle_out'"
            )

    # -------------------------------
    # INPUT COORDS
    # -------------------------------
    if use_clustered_pdb:
        centroids = load_coords_from_pdb(
            ca_clustered_pdb_path,
            # atom_name="C",   # CA, C, or None if not CA-only
            atom_name="CA",   # CA, C, or None if not CA-only
        )
        # print(centroids); assert(False)
        # print(np.shape(centroids)); assert(False)
        graph_file_output_dir = os.path.dirname(ca_clustered_pdb_path)
    else:
        raise Exception("This is not safe to run on the new RNA version of this script")
        # from R_A1_clustering_2stages_v2 import main as run_clustering
        # result = run_clustering()
        # centroids = result["centroids"]
        # graph_file_output_dir = result["output_dir"]

    # Overwrite graph file output_dir if one is given
    if graph_output_dir:
        graph_file_output_dir = graph_output_dir

    # -------------------------------
    # Superset graph
    # -------------------------------
    adjacency, edges = build_distance_graph(
        centroids,
        max_dist=max_dist,
        return_edge_lengths=True,
    )

    # read in cryoEM map mrc (normalized mrc or secondary_structure_4.mrc) for guardrail
    em_voxels = load_thresholded_coords(path=guardrail_scaffold_file, threshold=guardrail_threshold)

    # limited_edges = limit_node_degree(
    limited_edges, superset_edges, edge_scores = limit_edges_global(
        centroids,
        edges,
        em_voxels=em_voxels,
        radius=guardrail_cylinder_radius,
        max_degree=max_degree,
    )

    print(f"Degree-limited edges: {len(limited_edges)}")
    print(f"Superset edges: {len(superset_edges)}")
    print(f"Stored edge scores: {len(edge_scores)}")
    # the last two should satisfy len(edge_scores) == len(superset_edges) btw

    limited_edges = repair_cycles(
        n_nodes=len(centroids),
        edges=limited_edges,
        superset_edges=superset_edges,
        edge_scores=edge_scores,
        max_degree=2,
    )

    out_pdb = os.path.join(
        graph_file_output_dir,
        "superset_graph.pdb",
    )

    out_pdb2 = os.path.join(
        graph_file_output_dir,
        "superset_graph_degree_limited.pdb",
    )

    save_graph_pdb(centroids, edges, out_pdb)
    save_graph_pdb(centroids, limited_edges, out_pdb2)

    if verbose:
        print(f"Saved degree-limited graph (one giant connected component) to {out_pdb2}")
        print("Save connected components...")

    all_components = get_connected_components(len(centroids), limited_edges)
    component_count_before_filter = len(all_components)
    longest_component_length = max(map(len, all_components), default=0)

    if verbose:
        print(f"Found {component_count_before_filter} connected components")

    # Component size filter
    components = [c for c in all_components if len(c) >= min_component_size]
    retained_component_count = len(components)

    if verbose:
        print(f"Kept {len(components)} components (size >= {min_component_size})")

    if max_piece_size is not None:
        original_node_count = sum(len(component) for component in components)
        components = [
            piece
            for component in components
            for piece in split_component(
                component,
                limited_edges,
                max_piece_size=max_piece_size,
                min_piece_size=min_piece_size,
                strategy=split_strategy,
                edge_scores=edge_scores,
            )
        ]
        if verbose:
            retained_node_count = sum(len(component) for component in components)
            print(
                f"Split components with max size {max_piece_size} "
                f"(minimum piece size {min_piece_size}, strategy {split_strategy}); "
                f"discarded {original_node_count - retained_node_count} nodes"
            )

    component_paths = save_components_as_pdbs(
        coords=centroids,
        edges=limited_edges,
        components=components,
        output_dir=components_output_dir,
        prefix="cc"
    )
    filter_path = Path(graph_file_output_dir) / "trace_length_filter.json"
    filter_path.write_text(
        json.dumps(
            {
                "requested_min_trace_length": min_component_size,
                "effective_min_trace_length": min_component_size,
                "fallback_applied": False,
                "component_count_before_filter": component_count_before_filter,
                "longest_component_length": longest_component_length,
                "retained_component_count": retained_component_count,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return [Path(out_pdb), Path(out_pdb2), filter_path, *component_paths]


def trace_backbone_components(
    *,
    clustered_pdb_path: str | Path,
    scaffold_path: str | Path,
    max_distance: float,
    max_degree: int,
    min_component_size: int,
    graph_output_dir: str | Path,
    components_output_dir: str | Path,
    scaffold_threshold: float = 0.97,
    scaffold_cylinder_radius: float = 1.0,
    max_piece_size: int | None = 30,
    min_piece_size: int | None = None,
    split_strategy: str = "best_parts",
    verbose: bool = False,
) -> list[Path]:
    """Run the legacy patch tracer through the production pipeline contract."""

    return main(
        use_clustered_pdb=True,
        ca_clustered_pdb_path=str(clustered_pdb_path),
        guardrail_scaffold_file=str(scaffold_path),
        guardrail_threshold=scaffold_threshold,
        guardrail_cylinder_radius=scaffold_cylinder_radius,
        max_dist=max_distance,
        max_degree=max_degree,
        min_component_size=min_component_size,
        graph_output_dir=str(graph_output_dir),
        components_output_dir=str(components_output_dir),
        verbose=verbose,
        max_piece_size=max_piece_size,
        min_piece_size=min_piece_size,
        split_strategy=split_strategy,
    )


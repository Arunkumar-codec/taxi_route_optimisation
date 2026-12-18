"""Shortest-path routing algorithms: Dijkstra and A*.

Both algorithms work directly with the city graph and a selected edge cost
attribute (``distance_km`` or ``base_travel_time_min``). They return a
``RouteResult`` containing the path, the total route distance and the total
estimated travel time, and handle unreachable destinations by returning
``None``.

A* heuristic: for the grid, the Manhattan block distance between two
intersections is a lower bound on the number of road segments any path must
use. Multiplying it by the minimum per-segment cost in the graph yields an
admissible heuristic for both cost metrics, including non-uniform weights.
"""

import heapq
from dataclasses import dataclass

import networkx as nx

# Known edge cost attributes supported by the routing algorithms. Traffic
# (Phase 3) additionally writes ``current_travel_time_min`` to the graph,
# which routing can use as the cost metric when present.
KNOWN_COST_ATTRIBUTES = (
    "distance_km",
    "base_travel_time_min",
    "current_travel_time_min",
)

DEFAULT_COST_ATTRIBUTE = "base_travel_time_min"


@dataclass
class RouteResult:
    """Result of a shortest-path calculation."""

    path: list[int]
    distance_km: float
    travel_time_min: float


def _validate_input(graph: nx.Graph, start: int, goal: int, cost_attribute: str) -> None:
    """Validate graph nodes and the selected cost attribute."""
    if cost_attribute not in KNOWN_COST_ATTRIBUTES:
        raise ValueError(
            f"cost_attribute must be one of {KNOWN_COST_ATTRIBUTES}, "
            f"got '{cost_attribute}'"
        )
    if start not in graph:
        raise ValueError(f"Start intersection not in graph: {start}")
    if goal not in graph:
        raise ValueError(f"Goal intersection not in graph: {goal}")
    if graph.number_of_edges() == 0:
        raise ValueError("The graph has no roads")
    first_edge = next(iter(graph.edges(data=True)))[2]
    if cost_attribute not in first_edge:
        raise ValueError(
            f"Cost attribute '{cost_attribute}' is not present on the "
            "graph edges"
        )


def _route_result_from_path(
    graph: nx.Graph, path: list[int], cost_attribute: str = DEFAULT_COST_ATTRIBUTE
) -> RouteResult:
    """Sum distance and travel time along a valid path.

    Travel time is summed from the cost attribute when it is a time metric,
    so traffic-adjusted routing reports traffic-adjusted travel times.
    """
    distance_km = 0.0
    travel_time_min = 0.0
    for u, v in zip(path, path[1:]):
        edge = graph.edges[u, v]
        distance_km += edge["distance_km"]
        if cost_attribute in ("base_travel_time_min", "current_travel_time_min"):
            travel_time_min += edge[cost_attribute]
        else:
            travel_time_min += edge["base_travel_time_min"]
    return RouteResult(
        path=path,
        distance_km=distance_km,
        travel_time_min=travel_time_min,
    )


def _shortest_path_nodes(
    graph: nx.Graph,
    start: int,
    goal: int,
    cost_attribute: str,
    use_astar: bool,
) -> list[int] | None:
    """Shared shortest-path search over ``cost_attribute``.

    Returns the list of node ids, or ``None`` when the goal is unreachable.
    """
    _validate_input(graph, start, goal, cost_attribute)

    if start == goal:
        return [start]

    # Minimum per-segment cost in the graph, used for the admissible A*
    # heuristic (equal to Dijkstra's zero heuristic when use_astar is False).
    min_segment_cost = min(
        data[cost_attribute] for _, _, data in graph.edges(data=True)
    )

    row_coords = nx.get_node_attributes(graph, "row")
    col_coords = nx.get_node_attributes(graph, "col")

    def heuristic(node: int) -> float:
        """Admissible lower bound on the remaining cost.

        Uses the Manhattan block distance when the graph carries grid
        coordinates; otherwise falls back to 0 (plain Dijkstra behaviour).
        """
        if node in row_coords and goal in row_coords:
            manhattan_blocks = abs(row_coords[node] - row_coords[goal]) + abs(
                col_coords[node] - col_coords[goal]
            )
            return manhattan_blocks * min_segment_cost
        return 0.0

    # priority, node, tentative cost from start
    frontier: list[tuple[float, int, float]] = [(0.0, start, 0.0)]
    best_cost: dict[int, float] = {start: 0.0}
    predecessor: dict[int, int] = {}

    while frontier:
        priority, node, cost_so_far = heapq.heappop(frontier)
        if node == goal:
            # Reconstruct the path backwards via predecessors.
            path = [node]
            while node in predecessor:
                node = predecessor[node]
                path.append(node)
            path.reverse()
            return path
        if cost_so_far > best_cost.get(node, float("inf")):
            continue  # stale frontier entry
        for neighbour, edge in graph[node].items():
            new_cost = cost_so_far + edge[cost_attribute]
            if new_cost < best_cost.get(neighbour, float("inf")):
                best_cost[neighbour] = new_cost
                predecessor[neighbour] = node
                next_priority = (
                    new_cost + heuristic(neighbour) if use_astar else new_cost
                )
                heapq.heappush(frontier, (next_priority, neighbour, new_cost))

    return None  # goal unreachable


def dijkstra_route(
    graph: nx.Graph,
    start: int,
    goal: int,
    cost_attribute: str = DEFAULT_COST_ATTRIBUTE,
) -> RouteResult | None:
    """Compute the cheapest route with Dijkstra's algorithm.

    Returns ``None`` when the goal is unreachable from the start.
    """
    path = _shortest_path_nodes(graph, start, goal, cost_attribute, use_astar=False)
    if path is None:
        return None
    return _route_result_from_path(graph, path, cost_attribute)


def a_star_route(
    graph: nx.Graph,
    start: int,
    goal: int,
    cost_attribute: str = DEFAULT_COST_ATTRIBUTE,
) -> RouteResult | None:
    """Compute the cheapest route with A* search.

    Uses an admissible Manhattan-distance heuristic, so results match
    Dijkstra's optimal cost. Returns ``None`` when the goal is unreachable.
    """
    path = _shortest_path_nodes(graph, start, goal, cost_attribute, use_astar=True)
    if path is None:
        return None
    return _route_result_from_path(graph, path, cost_attribute)


def find_route(
    graph: nx.Graph,
    start: int,
    goal: int,
    algorithm: str = "dijkstra",
    cost_attribute: str = DEFAULT_COST_ATTRIBUTE,
) -> RouteResult | None:
    """Convenience dispatcher: ``algorithm`` is ``"dijkstra"`` or ``"a_star"``."""
    if algorithm == "dijkstra":
        return dijkstra_route(graph, start, goal, cost_attribute)
    if algorithm == "a_star":
        return a_star_route(graph, start, goal, cost_attribute)
    raise ValueError(f"Unknown routing algorithm: '{algorithm}'")

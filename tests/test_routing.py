"""Tests for Dijkstra and A* routing algorithms.

Covers: correct optimal costs on the city grid, agreement with NetworkX
reference results, agreement between Dijkstra and A*, non-uniform weights,
unreachable destinations and invalid inputs.
"""

import random

import networkx as nx
import pytest

from routing.algorithms import (
    a_star_route,
    dijkstra_route,
    find_route,
)
from routing.city_map import CityMap


@pytest.fixture
def city() -> CityMap:
    return CityMap()


@pytest.fixture
def rng() -> random.Random:
    # Fixed seed for reproducible random origin-destination pairs.
    return random.Random(42)


class TestDijkstra:
    def test_corner_to_corner_cost(self, city: CityMap) -> None:
        result = dijkstra_route(city.graph, 0, 99, "distance_km")
        # Any monotone grid path from corner to corner uses 18 road segments.
        assert result.path[0] == 0
        assert result.path[-1] == 99
        assert result.distance_km == pytest.approx(18.0)
        assert result.travel_time_min == pytest.approx(18.0 * 2.0)

    def test_adjacent_intersections(self, city: CityMap) -> None:
        result = dijkstra_route(city.graph, 0, 1, "distance_km")
        assert result.path == [0, 1]
        assert result.distance_km == pytest.approx(1.0)

    def test_same_start_and_goal(self, city: CityMap) -> None:
        result = dijkstra_route(city.graph, 42, 42, "distance_km")
        assert result.path == [42]
        assert result.distance_km == pytest.approx(0.0)
        assert result.travel_time_min == pytest.approx(0.0)

    def test_matches_networkx_reference(self, city: CityMap, rng) -> None:
        # Compare against NetworkX's own Dijkstra implementation for
        # random origin-destination pairs on the city graph.
        nodes = list(city.graph.nodes)
        for _ in range(25):
            start, goal = rng.sample(nodes, 2)
            expected_length = nx.shortest_path_length(
                city.graph, int(start), int(goal), weight="distance_km"
            )
            result = dijkstra_route(city.graph, int(start), int(goal), "distance_km")
            assert result.distance_km == pytest.approx(expected_length)

    def test_travel_time_metric(self, city: CityMap, rng) -> None:
        nodes = list(city.graph.nodes)
        for _ in range(25):
            start, goal = rng.sample(nodes, 2)
            expected = nx.shortest_path_length(
                city.graph, int(start), int(goal), weight="base_travel_time_min"
            )
            result = dijkstra_route(
                city.graph, int(start), int(goal), "base_travel_time_min"
            )
            assert result.travel_time_min == pytest.approx(expected)

    def test_unreachable_destination(self) -> None:
        # Disconnected two-node graph: routing must return None.
        graph = nx.Graph()
        graph.add_edge(0, 1, distance_km=1.0, base_travel_time_min=2.0)
        graph.add_node(2)
        assert dijkstra_route(graph, 0, 2, "distance_km") is None

    def test_invalid_inputs_raise(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            dijkstra_route(city.graph, 0, 999)
        with pytest.raises(ValueError):
            dijkstra_route(city.graph, 999, 0)
        with pytest.raises(ValueError):
            dijkstra_route(city.graph, 0, 1, "invalid_cost")


class TestAStar:
    def test_matches_dijkstra_on_uniform_grid(self, city: CityMap, rng) -> None:
        nodes = list(city.graph.nodes)
        for _ in range(25):
            start, goal = rng.sample(nodes, 2)
            dijkstra = dijkstra_route(
                city.graph, int(start), int(goal), "distance_km"
            )
            astar = a_star_route(city.graph, int(start), int(goal), "distance_km")
            assert astar.distance_km == pytest.approx(dijkstra.distance_km)
            assert astar.travel_time_min == pytest.approx(
                dijkstra.travel_time_min
            )

    def test_matches_dijkstra_with_non_uniform_weights(
        self, city: CityMap, rng
    ) -> None:
        # Perturb some road costs; A* must remain optimal and agree with
        # Dijkstra. The heuristic uses the minimum per-segment cost, so it
        # stays admissible under non-uniform weights.
        perturbed = city.graph.copy()
        for u, v in list(perturbed.edges):
            if rng.random() < 0.4:
                factor = rng.uniform(1.0, 3.0)
                perturbed[u][v]["distance_km"] *= factor
                perturbed[u][v]["base_travel_time_min"] *= factor
        nodes = list(perturbed.nodes)
        for _ in range(25):
            start, goal = rng.sample(nodes, 2)
            dijkstra = dijkstra_route(
                perturbed, int(start), int(goal), "base_travel_time_min"
            )
            astar = a_star_route(
                perturbed, int(start), int(goal), "base_travel_time_min"
            )
            assert astar.travel_time_min == pytest.approx(
                dijkstra.travel_time_min
            )

    def test_same_start_and_goal(self, city: CityMap) -> None:
        result = a_star_route(city.graph, 55, 55, "distance_km")
        assert result.path == [55]
        assert result.distance_km == pytest.approx(0.0)

    def test_unreachable_destination(self) -> None:
        graph = nx.Graph()
        graph.add_edge(0, 1, distance_km=1.0, base_travel_time_min=2.0)
        graph.add_node(2)
        assert a_star_route(graph, 0, 2, "distance_km") is None

    def test_invalid_inputs_raise(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            a_star_route(city.graph, 0, 999)
        with pytest.raises(ValueError):
            a_star_route(city.graph, 0, 1, "invalid_cost")


class TestKnownGraphExample:
    """Both algorithms on a small hand-built graph with a known optimum."""

    @pytest.fixture
    def weighted_graph(self) -> nx.Graph:
        # Chain 0-1-2 with cost 4 each, and shortcut 0-2 with cost 5.
        # Optimal route 0 -> 2 is the direct edge (5), not the chain (8).
        graph = nx.Graph()
        graph.add_edge(0, 1, distance_km=4.0, base_travel_time_min=4.0)
        graph.add_edge(1, 2, distance_km=4.0, base_travel_time_min=4.0)
        graph.add_edge(0, 2, distance_km=5.0, base_travel_time_min=5.0)
        return graph

    def test_dijkstra_finds_cheaper_multi_segment_path(self, weighted_graph) -> None:
        # Chain costs lowered: 0-1 (2) + 1-2 (2) = 4 beats direct 0-2 (5).
        weighted_graph[0][1]["distance_km"] = 2.0
        weighted_graph[1][2]["distance_km"] = 2.0
        result = dijkstra_route(weighted_graph, 0, 2, "distance_km")
        assert result.path == [0, 1, 2]
        assert result.distance_km == pytest.approx(4.0)

    def test_astar_finds_direct_shortcut(self, weighted_graph) -> None:
        result = a_star_route(weighted_graph, 0, 2, "distance_km")
        assert result.path == [0, 2]
        assert result.distance_km == pytest.approx(5.0)


class TestRouteDispatcher:
    def test_dispatches_by_name(self, city: CityMap) -> None:
        by_dijkstra = find_route(city.graph, 0, 99, "dijkstra", "distance_km")
        by_astar = find_route(city.graph, 0, 99, "a_star", "distance_km")
        assert by_dijkstra.distance_km == pytest.approx(by_astar.distance_km)

    def test_unknown_algorithm_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            find_route(city.graph, 0, 1, "floyd_warshall")


class TestRouteConsistency:
    def test_route_follows_valid_roads(self, city: CityMap, rng) -> None:
        nodes = list(city.graph.nodes)
        for _ in range(20):
            start, goal = rng.sample(nodes, 2)
            result = find_route(
                city.graph, int(start), int(goal), "dijkstra", "distance_km"
            )
            for u, v in zip(result.path, result.path[1:]):
                assert city.graph.has_edge(u, v)

    def test_route_distance_matches_path_length(self, city: CityMap) -> None:
        result = find_route(city.graph, 0, 99, "a_star", "distance_km")
        expected_segments = len(result.path) - 1
        assert result.distance_km == pytest.approx(float(expected_segments))

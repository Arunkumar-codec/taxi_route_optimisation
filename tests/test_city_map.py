"""Unit tests for the city map: grid, roads, zones and connectivity."""

import networkx as nx
import pytest

from config import GRID_SIZE, NUM_ZONES
from routing.city_map import CityMap


@pytest.fixture
def city() -> CityMap:
    return CityMap()


class TestCityGrid:
    def test_has_100_intersections(self, city: CityMap) -> None:
        assert city.graph.number_of_nodes() == GRID_SIZE * GRID_SIZE == 100

    def test_intersection_ids_are_unique_and_valid(self, city: CityMap) -> None:
        ids = sorted(city.graph.nodes)
        assert ids == list(range(GRID_SIZE * GRID_SIZE))

    def test_intersection_coordinates(self, city: CityMap) -> None:
        intersection = city.get_intersection(0)  # top-left corner
        assert (intersection.row, intersection.col) == (0, 0)
        intersection = city.get_intersection(99)  # bottom-right corner
        assert (intersection.row, intersection.col) == (
            GRID_SIZE - 1,
            GRID_SIZE - 1,
        )

    def test_invalid_intersection_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            city.get_intersection(100)
        with pytest.raises(ValueError):
            city.get_intersection(-1)


class TestRoads:
    def test_road_count_for_grid(self, city: CityMap) -> None:
        # A grid of n x n has 2 * n * (n - 1) undirected road segments.
        expected = 2 * GRID_SIZE * (GRID_SIZE - 1)
        assert city.graph.number_of_edges() == expected == 180

    def test_road_count_checks(self, city: CityMap) -> None:
        assert city.graph.number_of_edges() == 180

    def test_adjacent_intersections_connected(self, city: CityMap) -> None:
        assert city.graph.has_edge(0, 1)  # horizontal neighbour
        assert city.graph.has_edge(0, GRID_SIZE)  # vertical neighbour

    def test_diagonal_intersections_not_connected(self, city: CityMap) -> None:
        assert not city.graph.has_edge(0, GRID_SIZE + 1)

    def test_road_distance_and_travel_time(self, city: CityMap) -> None:
        road = city.get_road(0, 1)
        assert road.distance_km == 1.0
        # 1 km at 30 km/h = 2 minutes.
        assert road.base_travel_time_min == pytest.approx(2.0)

    def test_non_adjacent_road_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            city.get_road(0, 99)


class TestConnectivity:
    def test_network_is_connected(self, city: CityMap) -> None:
        assert city.is_connected() is True

    def test_all_intersections_reachable_from_corner(self, city: CityMap) -> None:
        reachable = nx.descendants(city.graph, 0) | {0}
        assert len(reachable) == GRID_SIZE * GRID_SIZE


class TestZones:
    def test_every_zone_is_populated(self, city: CityMap) -> None:
        for zone_id in range(NUM_ZONES):
            nodes = city.intersections_in_zone(zone_id)
            assert len(nodes) > 0, f"Zone {zone_id} has no intersections"

    def test_zone_mapping_covers_all_intersections(self, city: CityMap) -> None:
        zoned = sum(
            len(city.intersections_in_zone(zone_id)) for zone_id in range(NUM_ZONES)
        )
        assert zoned == GRID_SIZE * GRID_SIZE

    def test_invalid_zone_raises(self, city: CityMap) -> None:
        with pytest.raises(ValueError):
            city.intersections_in_zone(NUM_ZONES)
        with pytest.raises(ValueError):
            city.intersections_in_zone(-1)

    def test_adjacent_intersections_in_same_or_adjacent_zone_bands(
        self, city: CityMap
    ) -> None:
        # Neighbouring intersections belong to the same or adjacent zone
        # bands along each axis. Zone ids themselves can jump by
        # zones_per_side across a horizontal band boundary, so the raw id
        # difference is not the right check.
        side = city.zones_per_side
        for u, v in city.graph.edges:
            zone_u = city.graph.nodes[u]["zone_id"]
            zone_v = city.graph.nodes[v]["zone_id"]
            row_u, col_u = divmod(zone_u, side)
            row_v, col_v = divmod(zone_v, side)
            assert abs(row_u - row_v) <= 1
            assert abs(col_u - col_v) <= 1

    def test_zone_centroids_lie_in_their_zone(self, city: CityMap) -> None:
        for zone_id in range(NUM_ZONES):
            centroid = city.zone_centroid(zone_id)
            assert centroid in city.graph
            assert city.graph.nodes[centroid]["zone_id"] == zone_id

    def test_zone_centroid_is_a_valid_node(self, city: CityMap) -> None:
        assert city.zone_centroid(0) == 11
        with pytest.raises(ValueError):
            city.zone_centroid(NUM_ZONES)

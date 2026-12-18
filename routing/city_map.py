"""City map module.

Builds the simulated city as a graph:

- A GRID_SIZE x GRID_SIZE grid of intersections (default 10 x 10 = 100).
- Roads connect horizontally and vertically adjacent intersections.
- Each road has a distance (km) and a base travel time (minutes).
- The city is divided into NUM_ZONES fleet management zones (default 16,
  arranged as a 4 x 4 grid of zone bands).
"""

from dataclasses import dataclass

import networkx as nx

import config
from config import (
    BLOCK_DISTANCE_KM,
    DEFAULT_SPEED_KMH,
    GRID_SIZE,
    NUM_ZONES,
)


@dataclass
class Intersection:
    """A city intersection (graph node)."""

    node_id: int
    row: int
    col: int
    zone_id: int


@dataclass
class Road:
    """A road segment connecting two adjacent intersections (undirected)."""

    from_id: int
    to_id: int
    distance_km: float
    base_travel_time_min: float


class CityMap:
    """The city road network as an undirected NetworkX graph.

    Node attributes: ``row``, ``col``, ``zone_id``.
    Edge attributes: ``distance_km``, ``base_travel_time_min``.
    """

    def __init__(
        self,
        grid_size: int = GRID_SIZE,
        num_zones: int = NUM_ZONES,
        block_distance_km: float = BLOCK_DISTANCE_KM,
        speed_kmh: float = DEFAULT_SPEED_KMH,
    ) -> None:
        config.validate_config()
        if grid_size != GRID_SIZE or num_zones != NUM_ZONES:
            # Keep custom sizes working but still validate the pair.
            zones_per_side = int(num_zones ** 0.5)
            if zones_per_side * zones_per_side != num_zones:
                raise ValueError(
                    f"num_zones must be a perfect square, got {num_zones}"
                )
        self.grid_size = grid_size
        self.num_zones = num_zones
        self.zones_per_side = int(num_zones ** 0.5)
        self.block_distance_km = block_distance_km
        self.speed_kmh = speed_kmh
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _zone_id(self, row: int, col: int) -> int:
        """Map an intersection coordinate to its fleet management zone.

        The city is divided into ``zones_per_side x zones_per_side`` zone
        bands. With the default 10 x 10 grid and 16 zones the split points
        are at 2.5, 5.0 and 7.5, giving bands of widths 3, 2, 3, 2
        intersections per axis (documented simulation assumption).
        """
        zone_size = self.grid_size / self.zones_per_side
        zone_col = min(int(col / zone_size), self.zones_per_side - 1)
        zone_row = min(int(row / zone_size), self.zones_per_side - 1)
        return zone_row * self.zones_per_side + zone_col

    def _node_id(self, row: int, col: int) -> int:
        """Unique intersection id from a grid coordinate."""
        return row * self.grid_size + col

    def _build_graph(self) -> nx.Graph:
        """Build the grid graph with intersections, roads and zones."""
        graph = nx.Graph()

        # Create intersections (nodes).
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                node_id = self._node_id(row, col)
                graph.add_node(
                    node_id,
                    row=row,
                    col=col,
                    zone_id=self._zone_id(row, col),
                )

        # Create roads (edges) between horizontally/vertically adjacent
        # intersections. No diagonal roads.
        base_travel_time_min = self.block_distance_km / self.speed_kmh * 60.0
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                node_id = self._node_id(row, col)
                neighbours = []
                if col + 1 < self.grid_size:  # east
                    neighbours.append(self._node_id(row, col + 1))
                if row + 1 < self.grid_size:  # south
                    neighbours.append(self._node_id(row + 1, col))
                for neighbour in neighbours:
                    graph.add_edge(
                        node_id,
                        neighbour,
                        distance_km=self.block_distance_km,
                        base_travel_time_min=base_travel_time_min,
                    )
        return graph

    # ------------------------------------------------------------------
    # Access helpers
    # ------------------------------------------------------------------

    @property
    def intersections(self) -> dict[int, Intersection]:
        """All intersections keyed by node id."""
        return {
            node_id: Intersection(
                node_id=node_id,
                row=data["row"],
                col=data["col"],
                zone_id=data["zone_id"],
            )
            for node_id, data in self.graph.nodes(data=True)
        }

    def get_intersection(self, node_id: int) -> Intersection:
        """Return an intersection, raising if the node id is invalid."""
        if node_id not in self.graph:
            raise ValueError(f"Invalid intersection id: {node_id}")
        data = self.graph.nodes[node_id]
        return Intersection(
            node_id=node_id,
            row=data["row"],
            col=data["col"],
            zone_id=data["zone_id"],
        )

    def get_road(self, u: int, v: int) -> Road:
        """Return the road between two adjacent intersections."""
        if not self.graph.has_edge(u, v):
            raise ValueError(f"No direct road between {u} and {v}")
        data = self.graph.edges[u, v]
        return Road(
            from_id=u,
            to_id=v,
            distance_km=data["distance_km"],
            base_travel_time_min=data["base_travel_time_min"],
        )

    def intersections_in_zone(self, zone_id: int) -> list[int]:
        """Return the node ids of all intersections belonging to a zone."""
        if not 0 <= zone_id < self.num_zones:
            raise ValueError(f"Invalid zone id: {zone_id}")
        return [
            node_id
            for node_id, data in self.graph.nodes(data=True)
            if data["zone_id"] == zone_id
        ]

    def zone_centroid(self, zone_id: int) -> int:
        """Return the central intersection of a zone.

        The centroid is the intersection closest to the zone band's centre
        and is used as the repositioning target for RL repositioning
        actions (Phase 4).
        """
        if not 0 <= zone_id < self.num_zones:
            raise ValueError(f"Invalid zone id: {zone_id}")
        zone_row = zone_id // self.zones_per_side
        zone_col = zone_id % self.zones_per_side
        band_width = self.grid_size / self.zones_per_side
        center_row = min(
            int(zone_row * band_width + band_width / 2), self.grid_size - 1
        )
        center_col = min(
            int(zone_col * band_width + band_width / 2), self.grid_size - 1
        )
        return center_row * self.grid_size + center_col

    def is_connected(self) -> bool:
        """Check that the whole road network is connected."""
        return nx.is_connected(self.graph)

    def __repr__(self) -> str:
        return (
            f"CityMap(grid={self.grid_size}x{self.grid_size}, "
            f"intersections={self.graph.number_of_nodes()}, "
            f"roads={self.graph.number_of_edges()}, "
            f"zones={self.num_zones})"
        )

"""SVG rendering of the live fleet simulation.

The drawing uses only the environment's actual current state: road traffic
conditions, taxi statuses, taxi edge progress and remaining routes, and
active passenger requests. No positions or events are invented.
"""

from __future__ import annotations

from simulation.entities import RequestStatus, TaxiStatus

TAXI_COLORS: dict[str, str] = {
    TaxiStatus.IDLE.value: "#1f77b4",
    TaxiStatus.TO_PICKUP.value: "#ff9f1c",
    TaxiStatus.OCCUPIED.value: "#2ca02c",
    TaxiStatus.REPOSITIONING.value: "#9467bd",
}

TRAFFIC_COLORS: dict[str, str] = {
    "off": "#9aa0a6",
    "low": "#2ca02c",
    "medium": "#ff7f0e",
    "high": "#d62728",
}

REQUEST_COLORS: dict[str, str] = {
    RequestStatus.WAITING.value: "#d62728",
    RequestStatus.ASSIGNED.value: "#17becf",
}


def _node_xy(
    node: int, city, margin: float, scale: float
) -> tuple[float, float]:
    data = city.graph.nodes[node]
    return margin + data["col"] * scale, margin + data["row"] * scale


def _taxi_xy(
    taxi, city, margin: float, scale: float
) -> tuple[float, float]:
    """Interpolate a taxi's actual position along its current road edge."""
    x0, y0 = _node_xy(taxi.current_node, city, margin, scale)
    if taxi.route_nodes and taxi.edge_time_min > 0:
        fraction = min(
            max(taxi.edge_progress_min / taxi.edge_time_min, 0.0), 1.0
        )
        x1, y1 = _node_xy(taxi.route_nodes[0], city, margin, scale)
        x0 += (x1 - x0) * fraction
        y0 += (y1 - y0) * fraction
    # Small deterministic offset so taxis sharing a node stay visible.
    x0 += ((taxi.taxi_id % 3) - 1) * 4.5
    y0 += (((taxi.taxi_id // 3) % 3) - 1) * 4.5
    return x0, y0


def render_city_svg(env, width: int = 780, height: int = 780) -> str:
    """Render the city grid, traffic, routes, requests and taxis as SVG."""
    city = env.city
    grid = city.grid_size
    margin = 42.0
    scale = (min(width, height) - 2 * margin) / (grid - 1)
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {width} {height}" width="100%" '
            f'role="img" aria-label="Live taxi fleet city grid">'
        ),
        (
            f'<rect x="0" y="0" width="{width}" height="{height}" '
            f'fill="#ffffff" rx="12"/>'
        ),
    ]

    manager = env.simulator.traffic_manager
    for u, v in city.graph.edges:
        condition = (
            manager.road_condition(u, v).name if manager else "off"
        )
        x1, y1 = _node_xy(u, city, margin, scale)
        x2, y2 = _node_xy(v, city, margin, scale)
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" '
            f'y2="{y2:.1f}" stroke="{TRAFFIC_COLORS[condition]}" '
            f'stroke-width="{2.2 if manager else 1.4}" '
            f'stroke-linecap="round" opacity="0.75"/>'
        )

    for node in city.graph.nodes:
        x, y = _node_xy(node, city, margin, scale)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4" '
            f'fill="#495057"/>'
        )

    for zone in range(city.num_zones):
        node = city.zone_centroid(zone)
        x, y = _node_xy(node, city, margin, scale)
        parts.append(
            f'<text x="{x:.1f}" y="{y - 9:.1f}" font-size="9" '
            f'fill="#adb5bd" text-anchor="middle">Z{zone}</text>'
        )

    # Remaining routes for every taxi.
    for taxi in env.simulator.taxis:
        if not taxi.route_nodes:
            continue
        x0, y0 = _taxi_xy(taxi, city, margin, scale)
        points = [f"{x0:.1f},{y0:.1f}"]
        for node in taxi.route_nodes:
            x, y = _node_xy(node, city, margin, scale)
            points.append(f"{x:.1f},{y:.1f}")
        color = TAXI_COLORS[taxi.status.value]
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" '
            f'stroke="{color}" stroke-width="2" opacity="0.65" '
            f'stroke-dasharray="5 4" stroke-linecap="round"/>'
        )

    # Active passenger requests at their pickup intersections.
    for request in env.simulator.requests:
        if request.status not in (
            RequestStatus.WAITING,
            RequestStatus.ASSIGNED,
        ):
            continue
        x, y = _node_xy(request.pickup_node, city, margin, scale)
        x += ((request.request_id % 3) - 1) * 5
        y += (((request.request_id // 3) % 3) - 1) * 5
        color = REQUEST_COLORS[request.status.value]
        fill = color if request.status == RequestStatus.WAITING else "none"
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" '
            f'fill="{fill}" stroke="{color}" stroke-width="2">'
            f'<title>Request {request.request_id}: '
            f"{request.status.value}, pickup {request.pickup_node}, "
            f"destination {request.destination_node}</title></circle>"
        )

    # Taxis on top of roads and requests.
    for taxi in env.simulator.taxis:
        x, y = _taxi_xy(taxi, city, margin, scale)
        color = TAXI_COLORS[taxi.status.value]
        passenger = (
            f", passenger {taxi.passenger_request_id}"
            if taxi.passenger_request_id is not None
            else ""
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9.5" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1.6">'
            f"<title>Taxi {taxi.taxi_id}: {taxi.status.value}, "
            f"node {taxi.current_node}{passenger}, "
            f"{taxi.total_distance_km:.1f} km</title></circle>"
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 3.2:.1f}" font-size="9" '
            f'fill="#ffffff" font-weight="bold" text-anchor="middle" '
            f'font-family="sans-serif">{taxi.taxi_id}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def legend_html() -> str:
    """HTML legend matching the SVG colours."""
    taxi_items = "".join(
        (
            f'<span style="display:inline-flex;align-items:center;'
            f'gap:5px;margin-right:16px;">'
            f'<span style="width:12px;height:12px;border-radius:50%;'
            f'background:{color};display:inline-block;"></span>'
            f"{status.replace('_', ' ').title()}</span>"
        )
        for status, color in TAXI_COLORS.items()
    )
    traffic_items = "".join(
        (
            f'<span style="display:inline-flex;align-items:center;'
            f'gap:5px;margin-right:16px;">'
            f'<span style="width:18px;height:3px;'
            f'background:{color};display:inline-block;"></span>'
            f"{name.title()}</span>"
        )
        for name, color in TRAFFIC_COLORS.items()
        if name != "off"
    )
    return (
        '<div style="font-size:0.85rem;line-height:2;color:#495057;">'
        f"<div><strong>Taxis:</strong> {taxi_items}</div>"
        f"<div><strong>Traffic:</strong> {traffic_items}"
        '<span style="display:inline-flex;align-items:center;gap:5px;">'
        '<span style="width:10px;height:10px;border-radius:50%;'
        'background:#d62728;display:inline-block;"></span>Waiting request'
        "</span>"
        '<span style="display:inline-flex;align-items:center;gap:5px;'
        'margin-left:16px;">'
        '<span style="width:10px;height:10px;border-radius:50%;'
        'border:2px solid #17becf;display:inline-block;"></span>'
        "Assigned request</span></div>"
        "</div>"
    )

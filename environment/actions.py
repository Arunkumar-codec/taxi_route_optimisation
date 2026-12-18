"""Action definitions for the taxi fleet RL environment.

The fleet action space has 18 discrete actions:

    Action 0       Dispatch the best feasible taxi-request pair.
    Actions 1-16   Reposition an eligible idle taxi toward one of the
                   16 zones (zone id = action - 1).
    Action 17      Wait (advance the simulation without a decision).

The zone actions derive from ``config.NUM_ZONES`` so the action space
stays consistent with the city configuration.
"""

import config

# Action ids (derived from the configured number of zones).
DISPATCH_ACTION: int = 0
REPOSITION_ACTION_START: int = 1
WAIT_ACTION: int = REPOSITION_ACTION_START + config.NUM_ZONES  # 17
NUM_ACTIONS: int = WAIT_ACTION + 1  # 18


def action_to_zone(action: int) -> int | None:
    """Return the zone id of a repositioning action, else ``None``."""
    if REPOSITION_ACTION_START <= action < WAIT_ACTION:
        return action - REPOSITION_ACTION_START
    return None


def describe_action(action: int) -> str:
    """Human-readable description of an action (documentation helper)."""
    if action == DISPATCH_ACTION:
        return "dispatch best feasible taxi-request pair"
    zone = action_to_zone(action)
    if zone is not None:
        return f"reposition eligible idle taxi toward zone {zone}"
    if action == WAIT_ACTION:
        return "wait"
    raise ValueError(f"Unknown action id: {action}")

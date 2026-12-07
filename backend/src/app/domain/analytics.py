"""The state of the ML analytics nodes (SRS §9.3, §15 F1).

Each ML node sends a heartbeat every 5 s. A node that stops is "lost":
the screens show that analytics is lost, and no events are made up for it.
"""

import re
from enum import StrEnum


class AnalyticsNodeStatus(StrEnum):
    ONLINE = "online"
    LOST = "lost"


class AnalyticsStatus(StrEnum):
    """Analytics as the screens show it (SRS §9.3 analytics.status_changed)."""

    AVAILABLE = "available"
    LOST = "lost"


class AnalyticsLossReason(StrEnum):
    """Why a node is lost; shown with analytics.status_changed."""

    # No heartbeat within the timeout.
    HEARTBEAT_TIMEOUT = "heartbeat_timeout"
    # The broker delivered the node's Last Will: its connection ended.
    NODE_OFFLINE = "node_offline"


# ML's format for node_id and run_id (heartbeat.schema.json).
NODE_ID_PATTERN = r"^[A-Za-z0-9._:\-]{1,128}$"
_NODE_ID = re.compile(NODE_ID_PATTERN)


def node_id_valid(value: str) -> bool:
    # fullmatch: "$" alone would also accept a trailing newline.
    return _NODE_ID.fullmatch(value) is not None

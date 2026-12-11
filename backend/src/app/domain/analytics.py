"""The state of the ML analytics nodes (SRS §9.3, §15 F1).

Each ML node sends a heartbeat every 5 s. A node that stops is "lost":
the screens show that analytics is lost, and no events are made up for it.
"""

import re
from enum import StrEnum
from typing import Literal, get_args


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


# Why analytics is lost when there is no node at all: none has sent a
# heartbeat yet (e.g. just after a start), or the last one was removed.
# Only shown (API, realtime): it is never a node's reason, so it is never
# stored. One alias for the type and the value, so the two cannot drift.
NoHeartbeatYet = Literal["no_heartbeat_yet"]
NO_HEARTBEAT_YET: NoHeartbeatYet = get_args(NoHeartbeatYet)[0]


# ML's format for node_id and run_id (heartbeat.schema.json).
NODE_ID_PATTERN = r"^[A-Za-z0-9._:\-]{1,128}$"
_NODE_ID = re.compile(NODE_ID_PATTERN)


def node_id_valid(value: str) -> bool:
    # fullmatch: "$" alone would also accept a trailing newline.
    return _NODE_ID.fullmatch(value) is not None

from enum import Enum


class RouteEnum(Enum):
    IN_SCOPE = "in_scope"
    OTHER_PROJECT = "other_project"
    OUT_OF_SCOPE = "out_of_scope"


class AnswerSourceEnum(Enum):
    """Where the final answer of a question came from."""
    GENERATED = "generated"
    CACHE = "cache"
    ROUTER_BLOCKED = "router_blocked"
    NO_CONTEXT = "no_context"
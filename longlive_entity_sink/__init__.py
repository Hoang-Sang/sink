"""Non-invasive Elastic Compositional Entity Sink integration for LongLive (Wan2.1-T2V-1.3B)."""

from .ll_patch import LongLiveEntitySinkRunner, attach_longlive_entity_sink, detach_longlive_entity_sink

__all__ = [
    "LongLiveEntitySinkRunner",
    "attach_longlive_entity_sink",
    "detach_longlive_entity_sink",
]

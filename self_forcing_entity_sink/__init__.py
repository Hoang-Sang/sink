"""Non-invasive Elastic Compositional Entity Sink integration for Self-Forcing (Wan2.1-T2V-1.3B)."""

from .sf_patch import (
    SelfForcingEntitySinkRunner,
    attach_self_forcing_entity_sink,
    detach_self_forcing_entity_sink,
)

__all__ = [
    "SelfForcingEntitySinkRunner",
    "attach_self_forcing_entity_sink",
    "detach_self_forcing_entity_sink",
]

"""Optional Langfuse observations for an advisory request."""

import logging
import os
from contextlib import ExitStack, contextmanager

logger = logging.getLogger(__name__)


def _enabled():
    return (
        os.getenv("LANGFUSE_TRACING_ENABLED", "true").lower() == "true"
        and os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    )


def capture_content():
    return os.getenv("BIOSHIELD_TRACE_CONTENT", "false").lower() == "true"


@contextmanager
def observation(name, kind, **attributes):
    """Keep telemetry failures and raw provider exception messages out of requests/traces."""
    span = None
    stack = ExitStack()
    if _enabled():
        try:
            from langfuse import get_client

            span = stack.enter_context(get_client().start_as_current_observation(
                name=name, as_type=kind, **attributes
            ))
        except Exception:
            logger.warning("Could not start Langfuse observation %s", name)
    try:
        yield span
    except Exception as exc:
        update(span, level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        try:
            stack.close()
        except Exception:
            logger.warning("Could not finish Langfuse observation %s", name)


def update(span, **attributes):
    if span is not None:
        try:
            span.update(**attributes)
        except Exception:
            logger.warning("Could not update Langfuse observation")


def record_usage(usage):
    if not isinstance(usage, dict) or not _enabled():
        return
    counts = {key: usage[field] for key, field in (
        ("input", "prompt_tokens"), ("output", "completion_tokens"), ("total", "total_tokens")
    ) if isinstance(usage.get(field), int)}
    if counts:
        try:
            from langfuse import get_client

            get_client().update_current_generation(usage_details=counts)
        except Exception:
            logger.warning("Could not record Langfuse token usage")

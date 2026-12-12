"""Expose the configured memory provider to the model (gh #257).

``memory.provider`` (for example the bundled ``markdown`` provider) was built and
attached to the graph, but nothing called :meth:`MemoryProvider.recall`, so the
model never saw the notes. :class:`ProviderRecallMiddleware` adds one tool,
``memory_recall``, that searches the provider on demand.

A tool, not text in the system prompt: recalling on every user message and putting
the result in the prompt would change the prompt each turn, which invalidates the
prompt cache for the whole conversation after it, and a keyword search on every
message mostly injects sections that don't matter. The model calls the tool when
the notes are relevant, which is what "surfaces relevant sections on demand" means.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import StructuredTool

from langstage_hermes.memory.provider import MemoryProvider, NoopMemoryProvider

logger = logging.getLogger(__name__)

TOOL_NAME = "memory_recall"

_DESCRIPTION = (
    "Search the user's long-form notes (the configured memory provider: {name}) for "
    "sections relevant to a query, such as procedures, runbooks, project background or "
    "conventions. Use it when the user asks about something their notes may cover. "
    "Pass a few specific keywords. Returns the matching sections with their source."
)


def make_recall_tool(provider: MemoryProvider) -> StructuredTool:
    """The ``memory_recall`` tool over ``provider.recall``."""
    name = getattr(provider, "name", "") or type(provider).__name__

    def memory_recall(query: str) -> str:
        try:
            sections = provider.recall(query)
        except Exception as exc:  # a provider failure is a tool result, not a crashed turn
            logger.warning("memory provider %s: recall failed: %s", name, exc)
            return f"Recall failed ({type(exc).__name__}: {exc})."
        if not sections:
            return f"No notes match {query!r}."
        return "\n\n---\n\n".join(sections)

    return StructuredTool.from_function(
        memory_recall,
        name=TOOL_NAME,
        description=_DESCRIPTION.format(name=name),
    )


def wants_recall(provider: MemoryProvider | None) -> bool:
    """Whether ``provider`` has anything to recall (the no-op provider doesn't)."""
    return provider is not None and not isinstance(provider, NoopMemoryProvider)


class ProviderRecallMiddleware(AgentMiddleware):
    """Adds ``memory_recall`` for a configured, non-no-op memory provider."""

    def __init__(self, provider: MemoryProvider, *, session_id: str | None = None) -> None:
        super().__init__()
        self.provider = provider
        self.tools: list[Any] = [make_recall_tool(provider)]
        if session_id:
            try:
                provider.setup_session(session_id)
            except Exception as exc:
                logger.warning("memory provider: setup_session failed: %s", exc)


__all__ = ["TOOL_NAME", "ProviderRecallMiddleware", "make_recall_tool", "wants_recall"]

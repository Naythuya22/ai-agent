"""Shared chat-engine surface (Phase C).

``LLM`` (LiteRT local) and ``HTTPLLM`` (terminal proxy) both satisfy
``ChatEngine``. Callers should depend on this surface — load / ask /
create_chat / context / status — not on LiteRT internals. The local
engine object behind ``LLM._engine`` is an implementation detail;
open a conversation through ``LLM.create_conversation`` instead.

Swapping the local engine later (llama.cpp, MediaPipe, ONNX, …)
means providing these methods; nothing outside this contract needs
to know which library is underneath.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ChatEngine(Protocol):
    """Duck-typed surface shared by every agent-facing engine."""

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def ask(self, prompt: str) -> str: ...

    def create_chat(self, system_provider=None, initial_messages=None): ...

    def context_usage(self, messages) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def backend_used(self) -> str | None: ...

    @property
    def load_time(self) -> float: ...

    @property
    def context_size(self) -> int: ...


@runtime_checkable
class ConversationFactory(Protocol):
    """Local engines that can open a multi-turn tool conversation.

    ``HTTPLLM`` does not implement this — the HTTP path never builds
    a local conversation object.
    """

    def create_conversation(self, **kwargs) -> Any: ...

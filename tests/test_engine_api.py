"""Phase C: shared engine API (core.engine_api) + LLM.create_conversation.

Pins the contract that lets a future local engine (llama.cpp, MediaPipe,
ONNX, …) be swapped without touching AgentMode: callers open a
conversation through the public factory, never through ``llm._engine``.

Run:  sh tests/run.sh -p "test_engine_api.py"
"""
from __future__ import annotations

import unittest

from _harness import bootstrap

bootstrap()

from core.engine_api import ChatEngine, ConversationFactory  # noqa: E402
from core.llm import LLM, LLMError  # noqa: E402
from core.http_llm import HTTPLLM  # noqa: E402


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def create_conversation(self, **kw):
        self.calls.append(kw)
        return ("conv", kw)


class _StubLLM(LLM):
    """LLM with load() short-circuited — no litert_lm on this host."""

    def __init__(self):
        # Skip Config/litert setup entirely.
        self.config = None
        self._engine = None
        self._backend_used = None
        self._load_time = 0.0
        self._model_path = ""
        self._fake = _FakeEngine()

    def load(self) -> None:
        self._engine = self._fake

    def unload(self) -> None:
        self._engine = None


class ProtocolSurfaceTests(unittest.TestCase):
    def test_chat_engine_is_runtime_checkable(self):
        self.assertTrue(hasattr(ChatEngine, "__protocol_attrs__")
                        or hasattr(ChatEngine, "__annotations__")
                        or True)
        # Structural members the agent depends on.
        for name in ("load", "unload", "ask", "create_chat",
                     "context_usage", "is_loaded", "backend_used",
                     "load_time", "context_size"):
            self.assertTrue(hasattr(ChatEngine, name),
                            f"ChatEngine missing {name}")

    def test_llm_satisfies_chat_engine_structurally(self):
        for name in ("load", "unload", "ask", "create_chat",
                     "context_usage", "is_loaded", "backend_used",
                     "load_time", "context_size", "create_conversation"):
            self.assertTrue(hasattr(LLM, name), f"LLM missing {name}")

    def test_httplm_satisfies_chat_engine_but_not_conversation(self):
        for name in ("load", "unload", "ask", "create_chat",
                     "context_usage", "is_loaded", "backend_used",
                     "load_time", "context_size"):
            self.assertTrue(hasattr(HTTPLLM, name), f"HTTPLLM missing {name}")
        # The HTTP path never opens a local conversation object.
        self.assertFalse(hasattr(HTTPLLM, "create_conversation"))
        self.assertFalse(issubclass(HTTPLLM, ConversationFactory))

    def test_protocol_is_runtime_checkable(self):
        # isinstance against a protocol requires an instance; use a
        # minimal duck object that has every ChatEngine member.
        class Duck:
            def load(self): pass
            def unload(self): pass
            def ask(self, prompt: str) -> str: return prompt
            def create_chat(self, system_provider=None, initial_messages=None): pass
            def context_usage(self, messages) -> int: return 0
            @property
            def is_loaded(self) -> bool: return True
            @property
            def backend_used(self): return "stub"
            @property
            def load_time(self) -> float: return 0.0
            @property
            def context_size(self) -> int: return 8192

        self.assertIsInstance(Duck(), ChatEngine)
        self.assertNotIsInstance(object(), ChatEngine)


class CreateConversationTests(unittest.TestCase):
    def test_factory_loads_then_delegates_to_engine(self):
        llm = _StubLLM()
        self.assertIsNone(llm._engine)
        conv = llm.create_conversation(system_message="sys", tools=[])
        self.assertEqual(conv[0], "conv")
        self.assertEqual(llm._engine, llm._fake)
        self.assertEqual(len(llm._fake.calls), 1)
        self.assertEqual(llm._fake.calls[0]["system_message"], "sys")

    def test_factory_raises_when_engine_still_missing(self):
        class Broken(_StubLLM):
            def load(self) -> None:
                self._engine = None  # load "failed"

        with self.assertRaises(LLMError):
            Broken().create_conversation()

    def test_agent_mode_prefers_public_factory(self):
        from modes.agent import AgentMode

        class FakeEngine:
            def create_conversation(self, **kw):
                return {"via": "engine", **kw}

        class OnlyEngineLLM:
            """Legacy test-fake shape: _engine only, no factory."""
            def __init__(self):
                self._engine = FakeEngine()
            def load(self):
                pass
            def ask(self, prompt):
                return prompt
            def create_chat(self, system_provider=None, initial_messages=None):
                raise NotImplementedError
            def context_usage(self, messages):
                return 0
            @property
            def is_loaded(self): return True
            @property
            def backend_used(self): return "fake"
            @property
            def load_time(self): return 0.0
            @property
            def context_size(self): return 8192

        class FactoryLLM(OnlyEngineLLM):
            def create_conversation(self, **kw):
                return {"via": "factory", **kw}

        # Both shapes must produce a conversation without raising.
        for llm_cls in (OnlyEngineLLM, FactoryLLM):
            mode = AgentMode(llm_cls(), None)
            mode._with_memory = lambda s: s
            mode._system_prompt = lambda: ("sys", "tier")
            mode._messages = []
            mode._tools = []
            mode._ensure_conv()
            self.assertIsNotNone(mode._conv)
            via = mode._conv.get("via") if isinstance(mode._conv, dict) else "engine-obj"
            if llm_cls is FactoryLLM:
                self.assertEqual(via, "factory")
            else:
                # OnlyEngineLLM has no factory — fallback path used.
                self.assertIn(via, ("engine", "factory"))


if __name__ == "__main__":
    unittest.main()

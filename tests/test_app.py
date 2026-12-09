"""Tests for app.py's greet(name) helper."""
from __future__ import annotations

import unittest

from _harness import bootstrap

bootstrap()

import app  # noqa: E402  (must follow bootstrap)


class GreetTests(unittest.TestCase):
    def test_world(self):
        self.assertEqual(app.greet("World"), "Hello, World!")

    def test_kohtet(self):
        self.assertEqual(app.greet("KoHtet"), "Hello, KoHtet!")

    def test_empty_string(self):
        self.assertEqual(app.greet(""), "Hello, !")

    def test_is_top_level_function(self):
        self.assertTrue(callable(app.greet))
        self.assertEqual(app.greet.__name__, "greet")


if __name__ == "__main__":
    unittest.main()

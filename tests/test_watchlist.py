"""Unit tests for watchlist routing, ticker extraction, and the sample research flow.

These tests stub service boundaries and do not call Databricks, market-data APIs,
an LLM, or a database.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_PATH = PROJECT_ROOT / "app" / "agent.py"
DEMO_PATH = PROJECT_ROOT / "examples" / "demo_research_flow.py"


def load_agent_module():
    """Load app/agent.py without importing external service integrations."""
    stubs = {
        name: types.ModuleType(name)
        for name in ("massive_api", "db", "embeddings")
    }
    module_name = "stock_research_agent_under_test"
    spec = importlib.util.spec_from_file_location(module_name, AGENT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load dashboard agent from {AGENT_PATH}")

    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


agent = load_agent_module()


class WatchlistIntentTests(unittest.TestCase):
    def test_add_ticker_request_routes_to_add_handler(self):
        self.assertEqual(
            agent._classify_intent("add aapl to my watchlist"),
            "add_ticker",
        )

    def test_show_watchlist_request_routes_to_list_handler(self):
        self.assertEqual(
            agent._classify_intent("show my watchlist"),
            "list_watchlist",
        )

    def test_remove_ticker_request_routes_to_remove_handler(self):
        self.assertEqual(
            agent._classify_intent("remove tsla from my watchlist"),
            "remove_ticker",
        )


class TickerExtractionTests(unittest.TestCase):
    def test_extracts_ticker_from_watchlist_request(self):
        self.assertEqual(
            agent._extract_tickers("Add AAPL to my watchlist"),
            ["AAPL"],
        )

    def test_extracts_multiple_tickers_from_comparison(self):
        self.assertEqual(
            agent._extract_tickers("Compare AAPL and MSFT"),
            ["AAPL", "MSFT"],
        )

    def test_returns_no_tickers_when_message_has_no_symbol(self):
        self.assertEqual(
            agent._extract_tickers("Show my watchlist"),
            [],
        )


class ResearchFlowDemoTests(unittest.TestCase):
    def test_demo_runs_agent_flow_and_labels_fixture_data(self):
        result = subprocess.run(
            [sys.executable, str(DEMO_PATH)],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("DEMO ONLY", result.stdout)
        self.assertIn("Request: Summarize AAPL performance", result.stdout)
        self.assertIn("**AAPL** — $193.25", result.stdout)
        self.assertIn("Return: +7.36%", result.stdout)


if __name__ == "__main__":
    unittest.main()

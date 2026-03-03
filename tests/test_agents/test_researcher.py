"""Tests for the researcher agent."""

from unittest.mock import MagicMock, patch

import pytest

from agent_nexus.tools.calculator import calculator, get_current_datetime
from agent_nexus.tools.web_search import get_search_tool


class TestCalculatorTool:
    """Tests for the calculator tool."""

    def test_basic_addition(self):
        result = calculator.invoke("2 + 2")
        assert result == "4"

    def test_multiplication(self):
        result = calculator.invoke("7 * 8")
        assert result == "56"

    def test_sqrt(self):
        result = calculator.invoke("sqrt(16)")
        assert result == "4.0"

    def test_invalid_expression(self):
        result = calculator.invoke("undefined_var")
        assert "Error" in result

    def test_power(self):
        result = calculator.invoke("2 ** 10")
        assert result == "1024"

    def test_rejects_code_injection(self):
        result = calculator.invoke("__import__('os').system('echo hacked')")
        assert "Error" in result

    def test_rejects_attribute_access(self):
        result = calculator.invoke("().__class__.__bases__[0]")
        assert "Error" in result


class TestDateTimeTool:
    """Tests for the get_current_datetime tool."""

    def test_returns_utc_string(self):
        result = get_current_datetime.invoke("")
        assert "UTC" in result
        assert "-" in result  # date format


class TestWebSearchTool:
    """Tests for the web search tool factory."""

    def test_creates_search_tool(self):
        tool = get_search_tool()
        assert tool.name == "web_search"
        assert "search" in tool.description.lower()

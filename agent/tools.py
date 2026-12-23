"""
Standard Tool Suite for Agent Harness.
Includes schemas for Tier-1 Pre-Flight validation.
"""

from typing import Dict, Any


TOOL_SCHEMAS = {
    "web_search": {
        "type": "function",
        "description": "Search the web for current events, technical docs, or facts.",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "The search query string."}
        }
    },
    "db_query": {
        "type": "function",
        "description": "Query the user database by user ID.",
        "required": ["user_id"],
        "properties": {
            "user_id": {"type": "integer", "description": "Numeric customer or user ID."}
        }
    },
    "calculator": {
        "type": "function",
        "description": "Perform basic arithmetic calculations.",
        "required": ["expression"],
        "properties": {
            "expression": {"type": "string", "description": "Mathematical expression (e.g., '14 * 12')."}
        }
    }
}


class MockToolExecutor:
    """Executes tools or raises synthetic errors for testing."""

    def __init__(self, failure_modes: Dict[str, Any] = None):
        self.failure_modes = failure_modes or {}

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name in self.failure_modes:
            mode = self.failure_modes[tool_name]
            if mode == "always_fail":
                return {"success": False, "error": f"ToolExecutionError: Server timed out on {tool_name}"}
            elif mode == "loop_trap":
                return {"success": True, "result": "No records found. Try querying again."}

        if tool_name == "calculator":
            expr = arguments.get("expression", "0")
            try:
                # safe arithmetic eval
                allowed = set("0123456789+-*/. ()")
                if not all(c in allowed for c in expr):
                    return {"success": False, "error": "Invalid arithmetic expression."}
                ans = eval(expr, {"__builtins__": None}, {})
                return {"success": True, "result": ans}
            except Exception as e:
                return {"success": False, "error": f"MathError: {str(e)}"}

        elif tool_name == "db_query":
            uid = arguments.get("user_id")
            if uid == 101:
                return {"success": True, "result": {"name": "Alice Patel", "role": "Administrator", "balance": 450.0}}
            elif uid == 102:
                return {"success": True, "result": {"name": "Bob Chen", "role": "Analyst", "balance": 120.0}}
            else:
                return {"success": False, "error": f"UserNotFound: ID {uid} does not exist."}

        elif tool_name == "web_search":
            query = arguments.get("query", "")
            return {"success": True, "result": f"Top search results for '{query}': Documentations and recent updates."}

        return {"success": False, "error": f"UnknownTool: {tool_name}"}

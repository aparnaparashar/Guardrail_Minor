"""
Tier-1 Static Pre-Flight Contract & Schema Validator.
Validates tool names, arguments, and schemas BEFORE tool execution.
Addresses the Step-1 Cold-Start Bottleneck (78.7% of agent failures).
"""

import json
from typing import Dict, Any, Tuple, Optional, List


class SchemaValidator:
    """Pre-flight deterministic schema and contract checker."""

    def __init__(self, tool_registry: Optional[Dict[str, Dict[str, Any]]] = None):
        self.registry = tool_registry or {}

    def register_tool(self, name: str, schema: Dict[str, Any]):
        """Register a tool and its expected input parameter schema."""
        self.registry[name] = schema

    def validate_tool_call(self, tool_name: str, arguments: Any) -> Tuple[bool, Optional[str]]:
        """
        Validates tool existence, argument formatting, and type constraints.
        Returns: (is_valid, error_message)
        """
        if not tool_name or not isinstance(tool_name, str):
            return False, "InvalidToolName: Tool name must be a non-empty string."

        if self.registry and tool_name not in self.registry:
            valid_names = list(self.registry.keys())
            return False, f"UnknownTool: Tool '{tool_name}' does not exist in registry. Available tools: {valid_names}"

        # Parse arguments if JSON string
        args = arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception as e:
                return False, f"MalformedArgumentsJSON: Arguments must be valid JSON: {str(e)}"

        if not isinstance(args, dict):
            return False, f"InvalidArgumentType: Tool arguments must be a JSON dictionary, got {type(args).__name__}"

        # Schema constraint check if registered
        schema = self.registry.get(tool_name)
        if schema:
            required_params = schema.get("required", [])
            for req in required_params:
                if req not in args:
                    return False, f"MissingRequiredArgument: Missing parameter '{req}' for tool '{tool_name}'."

            properties = schema.get("properties", {})
            for param, val in args.items():
                if param in properties:
                    expected_type = properties[param].get("type")
                    if expected_type == "integer" and not isinstance(val, int):
                        return False, f"TypeMismatch: Parameter '{param}' expects integer, got {type(val).__name__}."
                    elif expected_type == "number" and not isinstance(val, (int, float)):
                        return False, f"TypeMismatch: Parameter '{param}' expects numeric value, got {type(val).__name__}."
                    elif expected_type == "string" and not isinstance(val, str):
                        return False, f"TypeMismatch: Parameter '{param}' expects string, got {type(val).__name__}."

        return True, None

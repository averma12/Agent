"""
Tool registry for managing and registering tools.
"""
from typing import Dict, List, Callable, Any
from .models import ToolDefinition, ParameterDefinition


class ToolRegistry:
    """Registry for managing agent tools."""

    def __init__(self):
        self.tools: Dict[str, Dict] = {}
        self.tool_functions: Dict[str, Callable] = {}

    def register_tool(
        self,
        definition: ToolDefinition,
        function: Callable
    ) -> None:
        """
        Register a tool with its definition and implementation.

        Args:
            definition: ToolDefinition with metadata
            function: The actual function to execute
        """
        tool_config = {
            'name': definition.name,
            'description': definition.description,
            'when_to_use': definition.when_to_use,
            'returns': definition.returns,
            'parameters': {}
        }

        # Convert ParameterDefinition objects to dict
        for param_name, param_def in definition.parameters.items():
            if isinstance(param_def, ParameterDefinition):
                tool_config['parameters'][param_name] = {
                    'type': param_def.type,
                    'description': param_def.description,
                    'required': param_def.required,
                    'default': param_def.default,
                    'enum': param_def.enum
                }
            else:
                tool_config['parameters'][param_name] = param_def

        self.tools[definition.name] = tool_config
        self.tool_functions[definition.name] = function

    def get_tool(self, name: str) -> Dict:
        """Get tool configuration by name."""
        return self.tools.get(name)

    def get_tool_function(self, name: str) -> Callable:
        """Get tool function by name."""
        return self.tool_functions.get(name)

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self.tools.keys())

    def build_system_prompt(self, task_description: str = "") -> str:
        """
        Build a system prompt that includes all registered tools.

        Args:
            task_description: Optional task description to include

        Returns:
            Complete system prompt with tool descriptions
        """
        prompt = "You are an AI agent capable of using tools to accomplish tasks.\n\n"

        if task_description:
            prompt += f"TASK: {task_description}\n\n"

        prompt += "GUIDELINES:\n"
        prompt += "1. Think step-by-step about the problem\n"
        prompt += "2. Choose the most appropriate tool for each step\n"
        prompt += "3. Validate your approach regularly\n"
        prompt += "4. Be confident in your final answer\n\n"

        prompt += "AVAILABLE TOOLS:\n"
        prompt += "=" * 50 + "\n\n"

        for tool_name, tool_config in self.tools.items():
            prompt += f"Tool: {tool_name}\n"
            prompt += f"Description: {tool_config['description']}\n"
            prompt += f"When to use: {tool_config['when_to_use']}\n"
            prompt += f"Returns: {tool_config['returns']}\n"
            prompt += "Parameters:\n"

            if tool_config['parameters']:
                for param_name, param_info in tool_config['parameters'].items():
                    required = " (REQUIRED)" if param_info.get('required', False) else ""
                    default = f" [default: {param_info.get('default')}]" if param_info.get('default') is not None else ""
                    prompt += f"  - {param_name} ({param_info['type']}){required}: {param_info['description']}{default}\n"
            else:
                prompt += "  None\n"

            prompt += "\n" + "-" * 50 + "\n\n"

        prompt += "OUTPUT FORMAT:\n"
        prompt += "You must respond with valid JSON matching this schema:\n"
        prompt += "{\n"
        prompt += '  "status": "in_progress" or "complete",\n'
        prompt += '  "thought": "your reasoning about what to do next",\n'
        prompt += '  "action": {"tool": "tool_name", "parameters": {...}} or null,\n'
        prompt += '  "observation": "result from previous action" or null,\n'
        prompt += '  "plan": "your current plan" or null,\n'
        prompt += '  "confidence": 0.0 to 1.0,\n'
        prompt += '  "final_answer": "your final answer when complete" or null,\n'
        prompt += '  "final_sources": ["source1", "source2"] or []\n'
        prompt += "}\n\n"

        prompt += "IMPORTANT:\n"
        prompt += "- Set status to 'complete' only when you have the final answer\n"
        prompt += "- Include your reasoning in 'thought' for every step\n"
        prompt += "- Provide 'observation' after tools execute\n"
        prompt += "- Keep 'plan' updated with your strategy\n"

        return prompt

    def get_tools_config(self) -> Dict:
        """Get all tools configuration."""
        return self.tools

    def __len__(self) -> int:
        """Return number of registered tools."""
        return len(self.tools)

    def __contains__(self, tool_name: str) -> bool:
        """Check if a tool is registered."""
        return tool_name in self.tools


# Global registry instance
_global_registry = ToolRegistry()


def get_global_registry() -> ToolRegistry:
    """Get the global tool registry."""
    return _global_registry


def register_tool(definition: ToolDefinition, function: Callable) -> None:
    """
    Register a tool to the global registry.

    Args:
        definition: ToolDefinition with metadata
        function: The actual function to execute
    """
    _global_registry.register_tool(definition, function)

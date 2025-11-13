"""
Meta Agent Framework

A flexible framework for creating AI agents with tool execution,
reflection, and multi-agent orchestration capabilities.
"""

from .models import (
    ToolDefinition,
    ParameterDefinition,
    Action,
    AgentResponse,
    AgentError,
    AgentState,
    OrchestratorTask,
    OrchestratorResponse,
    validate_tool_call
)

from .tool_registry import (
    ToolRegistry,
    get_global_registry,
    register_tool
)

from .agent import Agent
from .orchestrator import Orchestrator
from .prompts import (
    get_reflection_prompt,
    get_summarization_prompt,
    get_orchestrator_prompt
)

__all__ = [
    # Models
    'ToolDefinition',
    'ParameterDefinition',
    'Action',
    'AgentResponse',
    'AgentError',
    'AgentState',
    'OrchestratorTask',
    'OrchestratorResponse',
    'validate_tool_call',

    # Tool Registry
    'ToolRegistry',
    'get_global_registry',
    'register_tool',

    # Agents
    'Agent',
    'Orchestrator',

    # Prompts
    'get_reflection_prompt',
    'get_summarization_prompt',
    'get_orchestrator_prompt',
]

__version__ = '0.1.0'

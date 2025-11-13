"""
Core Pydantic models for the meta agent framework.
"""
from typing import Dict, List, Optional, Union, Any, Callable
from pydantic import BaseModel, Field
from enum import Enum


class ParameterDefinition(BaseModel):
    """Definition of a tool parameter."""
    type: str  # "string", "integer", "boolean", "array", "object", etc.
    description: str
    required: bool = False
    default: Optional[Any] = None
    enum: Optional[List[Any]] = None  # For constrained values


class ToolDefinition(BaseModel):
    """Pydantic schema for tool definition."""
    name: str = Field(..., description="Unique name of the tool")
    description: str = Field(..., description="What the tool does")
    parameters: Dict[str, ParameterDefinition] = Field(
        default_factory=dict,
        description="Parameters the tool accepts"
    )
    when_to_use: str = Field(..., description="Guidance on when to use this tool")
    returns: str = Field(default="string", description="Return type description")

    class Config:
        json_schema_extra = {
            "example": {
                "name": "search",
                "description": "Search for information in a knowledge base",
                "parameters": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                        "required": True
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return",
                        "required": False,
                        "default": 10
                    }
                },
                "when_to_use": "Use when you need to find information about a topic",
                "returns": "List of search results"
            }
        }


class Action(BaseModel):
    """Action to be taken by the agent."""
    tool: str = Field(..., description="Name of the tool to use")
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parameters to pass to the tool"
    )


class AgentResponse(BaseModel):
    """Response from an agent at each step."""
    status: str = Field(..., description="'in_progress' or 'complete'")
    thought: str = Field(..., description="Agent's reasoning about the current step")
    action: Optional[Action] = Field(None, description="Action to take, if any")
    observation: Union[Optional[str], Optional[Dict]] = Field(
        None,
        description="Result from the last action"
    )
    plan: Optional[str] = Field(None, description="Current plan or strategy")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence level 0-1")
    final_answer: Optional[Union[str, Dict, List[str], List[Dict]]] = Field(
        None,
        description="Final answer when status is 'complete'"
    )
    final_sources: List[str] = Field(
        default_factory=list,
        description="Sources used to derive the final answer"
    )


class AgentError(Enum):
    """Enumeration of possible agent errors."""
    INVALID_TOOL = "invalid_tool"
    INVALID_PARAMETERS = "invalid_parameters"
    TOOL_EXECUTION_FAILED = "tool_execution_failed"
    LLM_PARSE_ERROR = "llm_parse_error"
    MAX_STEPS_REACHED = "max_steps_reached"


class AgentState(BaseModel):
    """Internal state of an agent."""
    step: int = 0
    history: List[AgentResponse] = Field(default_factory=list)
    reflections: List[str] = Field(default_factory=list)
    has_reflected: bool = False
    task: str = ""
    context: Dict[str, Any] = Field(default_factory=dict)


class OrchestratorTask(BaseModel):
    """Task to be assigned to a sub-agent."""
    agent_id: str = Field(..., description="Unique identifier for this agent instance")
    task_description: str = Field(..., description="What the agent should accomplish")
    tools: List[str] = Field(..., description="Tools available to this agent")
    max_steps: int = Field(default=10, description="Maximum steps for this agent")
    priority: int = Field(default=1, description="Priority level (higher = more important)")
    dependencies: List[str] = Field(
        default_factory=list,
        description="Agent IDs that must complete before this one"
    )


class OrchestratorResponse(BaseModel):
    """Response from the orchestrator."""
    status: str  # "in_progress", "complete", "failed"
    active_agents: List[str] = Field(default_factory=list)
    completed_agents: List[str] = Field(default_factory=list)
    failed_agents: List[str] = Field(default_factory=list)
    current_step: int
    thought: str
    next_action: Optional[str] = None
    final_result: Optional[Dict[str, Any]] = None
    agent_results: Dict[str, Any] = Field(default_factory=dict)


def validate_tool_call(
    tool_name: str,
    parameters: Dict,
    tools_config: Dict
) -> Optional[str]:
    """
    Validate tool call before execution - only check required parameters.

    Args:
        tool_name: Name of the tool to validate
        parameters: Parameters provided for the tool
        tools_config: Configuration of all available tools

    Returns:
        Error message if validation fails, None if valid
    """
    if tool_name not in tools_config:
        return f"Invalid tool: {tool_name}"

    tool_params = tools_config[tool_name]['parameters']
    required_params = [
        param_name
        for param_name, param_info in tool_params.items()
        if param_info.get('required', False)
    ]

    # Only check for missing required parameters
    missing_params = [
        param
        for param in required_params
        if param not in parameters
    ]

    if missing_params:
        return f"Missing required parameters: {missing_params}"

    return None

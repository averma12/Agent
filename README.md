# Meta Agent Framework

A flexible Python framework for creating AI agents with tool execution, reflection, and multi-agent orchestration capabilities.

## Features

- **Tool Definition & Registration**: Define tools using Pydantic schemas with clear parameter specifications
- **Agent Execution Loop**: Autonomous agents that can use tools to accomplish tasks
- **Reflection Mechanism**: Agents reflect on their progress at the midpoint to adjust their approach
- **Automatic Summarization**: When max_steps is reached, agents summarize their findings
- **Multi-Agent Orchestration**: Orchestrator can spawn and coordinate multiple specialized agents
- **Structured Responses**: Every step returns a structured JSON response with status, thought, action, and observation

## Architecture

```
meta_agent/
├── models.py           # Pydantic models for tools, responses, and state
├── tool_registry.py    # Tool registration and system prompt building
├── agent.py            # Main Agent class with reflection and summarization
├── orchestrator.py     # Orchestrator for multi-agent coordination
└── prompts.py          # Prompts for reflection and summarization

examples/
├── example_tools.py    # Example tool implementations
└── example_usage.py    # Usage examples
```

## Quick Start

### 1. Define a Tool

```python
from meta_agent import ToolDefinition, ParameterDefinition

calculator_tool = ToolDefinition(
    name="calculator",
    description="Perform basic arithmetic operations",
    parameters={
        "operation": ParameterDefinition(
            type="string",
            description="The operation to perform",
            required=True,
            enum=["add", "subtract", "multiply", "divide"]
        ),
        "a": ParameterDefinition(
            type="number",
            description="First number",
            required=True
        ),
        "b": ParameterDefinition(
            type="number",
            description="Second number",
            required=True
        )
    },
    when_to_use="Use when you need to perform mathematical calculations",
    returns="Dictionary with operation result"
)

def calculator(operation: str, a: float, b: float):
    operations = {
        'add': lambda x, y: x + y,
        'subtract': lambda x, y: x - y,
        'multiply': lambda x, y: x * y,
        'divide': lambda x, y: x / y if y != 0 else 'Error: Division by zero'
    }
    return {"result": operations[operation](a, b)}
```

### 2. Register the Tool

```python
from meta_agent import register_tool

register_tool(calculator_tool, calculator)
```

### 3. Create and Run an Agent

```python
from meta_agent import Agent, get_global_registry

# Create agent
agent = Agent(
    agent_id="my_agent",
    task="Calculate 10 + 5",
    tool_registry=get_global_registry(),
    max_steps=10,
    llm_function=your_llm_function  # Your LLM API call
)

# Run agent
result = agent.run()
print(result.final_answer)
```

### 4. Provide Context to Your Agent

```python
from meta_agent import Agent, get_global_registry

# Provide context about user preferences, environment, or previous results
context = {
    "user_preferences": {
        "precision": "high",
        "format": "decimal"
    },
    "environment": {
        "timezone": "UTC",
        "locale": "en-US"
    },
    "previous_results": {
        "last_calculation": 42
    }
}

# Create agent with context
agent = Agent(
    agent_id="my_agent",
    task="Calculate 25 + 17 according to user preferences",
    tool_registry=get_global_registry(),
    max_steps=10,
    llm_function=your_llm_function,
    input_context=context  # Context will be included in prompts
)

# You can also update context during execution
agent.update_context({"runtime_info": "Additional context"})

# Or replace context entirely
agent.set_context({"new": "context"})
```

### 5. Use the Orchestrator for Multi-Agent Tasks

```python
from meta_agent import Orchestrator, get_global_registry

orchestrator = Orchestrator(
    overall_task="Research and analyze data",
    tool_registry=get_global_registry(),
    max_orchestrator_steps=20,
    max_agent_steps=10,
    llm_function=your_llm_function
)

result = orchestrator.run()
```

## Core Concepts

### Input Context

You can provide contextual information to agents that will be included in every prompt:

- **User preferences**: Settings, formatting preferences, locale information
- **Environment state**: Timezone, system configuration, runtime parameters
- **Previous results**: Results from earlier tasks or sessions
- **Domain knowledge**: Relevant facts, constraints, or business rules

The context is included in the `AVAILABLE CONTEXT` section of prompts and helps the agent make more informed decisions.

### AgentResponse

Every step of the agent returns a structured response:

```python
{
    "status": "in_progress",  # or "complete"
    "thought": "I need to calculate the sum...",
    "action": {
        "tool": "calculator",
        "parameters": {"operation": "add", "a": 10, "b": 5}
    },
    "observation": "Result: 15",
    "plan": "Use calculator then analyze result",
    "confidence": 0.9,
    "final_answer": null,  # Set when status is "complete"
    "final_sources": []
}
```

### Reflection

At `max_steps / 2`, the agent automatically reflects on its progress:

- Assesses if it's on the right track
- Identifies any issues
- Revises its approach if needed
- Plans remaining steps

### Summarization

When `max_steps` is reached without completion, the agent:

- Summarizes what it accomplished
- Lists incomplete items
- Provides its best answer based on current findings
- Offers recommendations for completion

### Tool Validation

Before execution, all tool calls are validated:

```python
from meta_agent import validate_tool_call

error = validate_tool_call(tool_name, parameters, tools_config)
if error:
    print(f"Validation error: {error}")
```

## Error Handling

The framework includes structured error types:

```python
class AgentError(Enum):
    INVALID_TOOL = "invalid_tool"
    INVALID_PARAMETERS = "invalid_parameters"
    TOOL_EXECUTION_FAILED = "tool_execution_failed"
    LLM_PARSE_ERROR = "llm_parse_error"
    MAX_STEPS_REACHED = "max_steps_reached"
```

## Examples

See the `examples/` directory for:

- `example_tools.py`: Sample tool implementations (calculator, search, web scraper, data analyzer)
- `example_usage.py`: Complete usage examples including single agents and orchestration

Run examples:

```bash
python examples/example_usage.py
```

## LLM Integration

The framework is LLM-agnostic. You need to provide an `llm_function` that:

- Takes a prompt string as input
- Returns a JSON string matching the expected schema

Example with OpenAI:

```python
import openai
import json

def openai_llm(prompt: str) -> str:
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content
```

Example with Anthropic Claude:

```python
import anthropic

def claude_llm(prompt: str) -> str:
    client = anthropic.Anthropic(api_key="your-key")
    message = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text
```

## Requirements

- Python 3.8+
- pydantic >= 2.0

Install dependencies:

```bash
pip install -r requirements.txt
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
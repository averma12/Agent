"""
Example usage of the meta agent framework.

This demonstrates:
1. Creating and registering tools
2. Running a single agent
3. Using the orchestrator for multi-agent coordination
"""
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meta_agent import (
    Agent,
    Orchestrator,
    ToolRegistry,
    get_global_registry
)
from examples.example_tools import register_example_tools


def mock_llm_function(prompt: str) -> str:
    """
    Mock LLM function for demonstration.

    In production, replace this with actual LLM API calls
    (e.g., OpenAI, Anthropic, etc.)
    """
    print("\n" + "=" * 80)
    print("LLM PROMPT:")
    print("=" * 80)
    print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
    print("=" * 80)

    # Simulate different responses based on what's in the prompt
    if "calculator" in prompt.lower() and "add" in prompt.lower():
        response = {
            "status": "in_progress",
            "thought": "I need to use the calculator to add two numbers",
            "action": {
                "tool": "calculator",
                "parameters": {
                    "operation": "add",
                    "a": 10,
                    "b": 5
                }
            },
            "plan": "Use calculator to perform addition",
            "confidence": 0.9
        }
    elif "search" in prompt.lower():
        response = {
            "status": "in_progress",
            "thought": "I should search for information",
            "action": {
                "tool": "search",
                "parameters": {
                    "query": "artificial intelligence",
                    "limit": 3
                }
            },
            "plan": "Search for relevant information",
            "confidence": 0.85
        }
    elif "observation" in prompt.lower() or "PREVIOUS STEP" in prompt:
        # This means we got a result and should complete
        response = {
            "status": "complete",
            "thought": "I have successfully completed the task",
            "confidence": 0.95,
            "final_answer": "Task completed successfully based on tool execution",
            "final_sources": ["calculator_tool", "search_tool"]
        }
    else:
        # Default response
        response = {
            "status": "complete",
            "thought": "Completing task with default response",
            "confidence": 0.5,
            "final_answer": "Task completed"
        }

    return json.dumps(response)


def example_single_agent():
    """Example of running a single agent."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Single Agent Execution")
    print("=" * 80 + "\n")

    # Register tools
    register_example_tools()
    registry = get_global_registry()

    print(f"Registered {len(registry)} tools:")
    for tool_name in registry.list_tools():
        print(f"  - {tool_name}")

    # Create an agent
    agent = Agent(
        agent_id="math_agent",
        task="Calculate the sum of 10 and 5",
        tool_registry=registry,
        max_steps=5,
        llm_function=mock_llm_function
    )

    # Run the agent
    print("\nRunning agent...")
    result = agent.run()

    print("\n" + "=" * 80)
    print("FINAL RESULT:")
    print("=" * 80)
    print(json.dumps(result.model_dump(), indent=2))

    # Show history
    print("\n" + "=" * 80)
    print("EXECUTION HISTORY:")
    print("=" * 80)
    for i, step in enumerate(agent.get_history(), 1):
        print(f"\nStep {i}:")
        print(f"  Thought: {step.thought}")
        if step.action:
            print(f"  Action: {step.action.tool}")
        if step.observation:
            print(f"  Observation: {step.observation}")


def example_orchestrator():
    """Example of using the orchestrator with multiple agents."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Orchestrator with Multiple Agents")
    print("=" * 80 + "\n")

    # Register tools
    registry = get_global_registry()

    # Create orchestrator
    orchestrator = Orchestrator(
        overall_task="Research AI and perform calculations",
        tool_registry=registry,
        max_orchestrator_steps=10,
        max_agent_steps=5,
        llm_function=mock_llm_function
    )

    # Manually spawn some agents for demonstration
    print("Spawning agents...\n")

    # Agent 1: Research
    orchestrator._spawn_agent({
        'agent_id': 'research_agent',
        'task_description': 'Search for information about AI',
        'tools': ['search'],
        'max_steps': 3,
        'dependencies': []
    })

    # Agent 2: Calculator
    orchestrator._spawn_agent({
        'agent_id': 'calc_agent',
        'task_description': 'Calculate 100 + 200',
        'tools': ['calculator'],
        'max_steps': 3,
        'dependencies': []
    })

    print("\n" + "=" * 80)
    print("ORCHESTRATOR RESULTS:")
    print("=" * 80)

    results = orchestrator._finalize_results()
    print(json.dumps(results.model_dump(), indent=2))

    # Show individual agent histories
    print("\n" + "=" * 80)
    print("INDIVIDUAL AGENT HISTORIES:")
    print("=" * 80)

    for agent_id in orchestrator.completed_agents:
        history = orchestrator.get_agent_history(agent_id)
        if history:
            print(f"\n{agent_id}:")
            for i, step in enumerate(history, 1):
                print(f"  Step {i}: {step.thought[:80]}...")


def example_reflection():
    """Example showing reflection at midpoint."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Agent with Reflection")
    print("=" * 80 + "\n")

    registry = get_global_registry()

    # Create agent with enough steps to trigger reflection
    agent = Agent(
        agent_id="reflection_agent",
        task="Perform multiple calculations and analyze results",
        tool_registry=registry,
        max_steps=10,  # Reflection will happen at step 5
        llm_function=mock_llm_function
    )

    result = agent.run()

    print("\n" + "=" * 80)
    print("REFLECTIONS:")
    print("=" * 80)

    state = agent.get_state()
    for i, reflection in enumerate(state.reflections, 1):
        print(f"\nReflection {i}:")
        print(reflection)


def example_with_context():
    """Example showing how to use input context."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Agent with Input Context")
    print("=" * 80 + "\n")

    registry = get_global_registry()

    # Provide context about the user or environment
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
            "last_calculation": 42,
            "last_search": "machine learning"
        }
    }

    # Create agent with context
    agent = Agent(
        agent_id="context_agent",
        task="Calculate 25 + 17 and format according to user preferences",
        tool_registry=registry,
        max_steps=5,
        llm_function=mock_llm_function,
        input_context=context
    )

    print("Provided context:")
    print(json.dumps(context, indent=2))

    result = agent.run()

    print("\n" + "=" * 80)
    print("RESULT WITH CONTEXT:")
    print("=" * 80)
    print(json.dumps(result.model_dump(), indent=2))

    # You can also update context during execution
    agent.update_context({"runtime_info": "Updated during execution"})
    print("\nUpdated context:")
    print(json.dumps(agent.get_state().context, indent=2))


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("META AGENT FRAMEWORK - EXAMPLES")
    print("=" * 80)

    # Example 1: Single Agent
    example_single_agent()

    # Example 2: Orchestrator
    example_orchestrator()

    # Example 3: Reflection
    example_reflection()

    # Example 4: Context Usage
    example_with_context()

    print("\n" + "=" * 80)
    print("ALL EXAMPLES COMPLETED")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

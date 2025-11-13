"""
Simple test to verify the meta agent framework works correctly.
"""
import json
import sys
from meta_agent import (
    ToolDefinition,
    ParameterDefinition,
    ToolRegistry,
    Agent,
    Orchestrator,
    validate_tool_call
)


def test_tool_definition():
    """Test creating a tool definition."""
    print("Testing ToolDefinition...")

    tool = ToolDefinition(
        name="test_tool",
        description="A test tool",
        parameters={
            "param1": ParameterDefinition(
                type="string",
                description="First parameter",
                required=True
            )
        },
        when_to_use="For testing",
        returns="string"
    )

    assert tool.name == "test_tool"
    assert "param1" in tool.parameters
    print("✓ ToolDefinition works")


def test_tool_registry():
    """Test tool registration."""
    print("\nTesting ToolRegistry...")

    registry = ToolRegistry()

    def dummy_func(x: int) -> int:
        return x * 2

    tool = ToolDefinition(
        name="dummy",
        description="Dummy tool",
        parameters={
            "x": ParameterDefinition(
                type="integer",
                description="Input number",
                required=True
            )
        },
        when_to_use="For testing",
        returns="integer"
    )

    registry.register_tool(tool, dummy_func)

    assert "dummy" in registry
    assert len(registry) == 1
    assert registry.get_tool_function("dummy")(5) == 10

    print("✓ ToolRegistry works")


def test_validate_tool_call():
    """Test tool validation."""
    print("\nTesting validate_tool_call...")

    tools_config = {
        "test": {
            "parameters": {
                "required_param": {
                    "type": "string",
                    "required": True
                },
                "optional_param": {
                    "type": "integer",
                    "required": False
                }
            }
        }
    }

    # Valid call
    error = validate_tool_call("test", {"required_param": "value"}, tools_config)
    assert error is None, f"Expected no error, got: {error}"

    # Missing required parameter
    error = validate_tool_call("test", {}, tools_config)
    assert error is not None, "Expected error for missing required parameter"

    # Invalid tool
    error = validate_tool_call("nonexistent", {}, tools_config)
    assert error is not None, "Expected error for invalid tool"

    print("✓ validate_tool_call works")


def test_system_prompt_generation():
    """Test system prompt generation."""
    print("\nTesting system prompt generation...")

    registry = ToolRegistry()

    tool = ToolDefinition(
        name="calculator",
        description="Perform calculations",
        parameters={
            "operation": ParameterDefinition(
                type="string",
                description="Operation to perform",
                required=True,
                enum=["add", "subtract"]
            )
        },
        when_to_use="For math",
        returns="number"
    )

    registry.register_tool(tool, lambda operation: 0)

    prompt = registry.build_system_prompt("Calculate something")

    assert "calculator" in prompt
    assert "Perform calculations" in prompt
    assert "TASK: Calculate something" in prompt
    assert "operation" in prompt

    print("✓ System prompt generation works")


def test_agent_creation():
    """Test creating an agent."""
    print("\nTesting Agent creation...")

    registry = ToolRegistry()

    def simple_llm(prompt: str) -> str:
        return json.dumps({
            "status": "complete",
            "thought": "Test thought",
            "confidence": 1.0,
            "final_answer": "Test answer"
        })

    tool = ToolDefinition(
        name="test",
        description="Test",
        parameters={},
        when_to_use="Always",
        returns="string"
    )

    registry.register_tool(tool, lambda: "result")

    agent = Agent(
        agent_id="test_agent",
        task="Test task",
        tool_registry=registry,
        max_steps=5,
        llm_function=simple_llm
    )

    assert agent.agent_id == "test_agent"
    assert agent.task == "Test task"
    assert agent.max_steps == 5

    print("✓ Agent creation works")


def test_agent_run():
    """Test running an agent."""
    print("\nTesting Agent run...")

    registry = ToolRegistry()

    def simple_llm(prompt: str) -> str:
        return json.dumps({
            "status": "complete",
            "thought": "Completing task",
            "confidence": 1.0,
            "final_answer": "Task completed successfully"
        })

    agent = Agent(
        agent_id="test_agent",
        task="Test task",
        tool_registry=registry,
        max_steps=3,
        llm_function=simple_llm
    )

    result = agent.run()

    assert result.status == "complete"
    assert result.final_answer == "Task completed successfully"
    assert result.confidence == 1.0

    print("✓ Agent run works")


def test_orchestrator_creation():
    """Test creating an orchestrator."""
    print("\nTesting Orchestrator creation...")

    registry = ToolRegistry()

    def simple_llm(prompt: str) -> str:
        return json.dumps({
            "status": "complete",
            "thought": "Done",
            "next_action": "complete",
            "final_result": {"done": True}
        })

    orchestrator = Orchestrator(
        overall_task="Test orchestration",
        tool_registry=registry,
        max_orchestrator_steps=5,
        max_agent_steps=3,
        llm_function=simple_llm
    )

    assert orchestrator.overall_task == "Test orchestration"
    assert orchestrator.max_orchestrator_steps == 5

    print("✓ Orchestrator creation works")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("META AGENT FRAMEWORK - TESTS")
    print("=" * 60)

    tests = [
        test_tool_definition,
        test_tool_registry,
        test_validate_tool_call,
        test_system_prompt_generation,
        test_agent_creation,
        test_agent_run,
        test_orchestrator_creation
    ]

    failed = []

    for test in tests:
        try:
            test()
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed.append((test.__name__, e))
        except Exception as e:
            print(f"✗ {test.__name__} ERROR: {e}")
            failed.append((test.__name__, e))

    print("\n" + "=" * 60)

    if failed:
        print(f"FAILED: {len(failed)} tests failed")
        for name, error in failed:
            print(f"  - {name}: {error}")
        sys.exit(1)
    else:
        print(f"SUCCESS: All {len(tests)} tests passed!")
        print("=" * 60)


if __name__ == "__main__":
    run_all_tests()

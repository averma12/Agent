"""
Main Agent class with reflection and summarization capabilities.
"""
import json
import logging
from typing import Optional, Dict, Any, Callable
from .models import (
    AgentResponse,
    AgentError,
    AgentState,
    Action,
    validate_tool_call
)
from .tool_registry import ToolRegistry
from .prompts import get_reflection_prompt, get_summarization_prompt


logger = logging.getLogger(__name__)


class Agent:
    """
    Meta Agent with tool execution, reflection, and summarization.
    """

    def __init__(
        self,
        agent_id: str,
        task: str,
        tool_registry: ToolRegistry,
        max_steps: int = 10,
        llm_function: Optional[Callable] = None,
        input_context: Optional[Dict] = None
    ):
        """
        Initialize the agent.

        Args:
            agent_id: Unique identifier for this agent
            task: The task to accomplish
            tool_registry: Registry of available tools
            max_steps: Maximum number of steps allowed
            llm_function: Function to call LLM (takes prompt, returns JSON string)
            input_context: Optional context information to provide to the agent
        """
        self.agent_id = agent_id
        self.task = task
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.llm_function = llm_function or self._default_llm

        self.state = AgentState(task=task, context=input_context or {})
        self.system_prompt = tool_registry.build_system_prompt(task)

    def _default_llm(self, prompt: str) -> str:
        """
        Default LLM function (placeholder).

        In production, this should call your actual LLM API.
        """
        logger.warning("Using default LLM function - implement your own!")
        return json.dumps({
            "status": "complete",
            "thought": "No LLM configured",
            "confidence": 0.0,
            "final_answer": "Please configure an LLM function"
        })

    def run(self) -> AgentResponse:
        """
        Main execution loop with reflection and summarization.

        Returns:
            Final AgentResponse
        """
        logger.info(f"Agent {self.agent_id} starting task: {self.task}")

        current_response = None

        while self.state.step < self.max_steps:
            self.state.step += 1
            logger.info(f"Agent {self.agent_id} - Step {self.state.step}/{self.max_steps}")

            # Check if we should reflect
            if self.state.step == self.max_steps // 2 and not self.state.has_reflected:
                reflection = self._perform_reflection()
                logger.info(f"Reflection: {reflection}")
                self.state.has_reflected = True

            # Execute step
            try:
                current_response = self._execute_step(current_response)
                self.state.history.append(current_response)

                # Check if complete
                if current_response.status == "complete":
                    logger.info(f"Agent {self.agent_id} completed task")
                    return current_response

            except Exception as e:
                logger.error(f"Error in step {self.state.step}: {e}")
                error_response = AgentResponse(
                    status="complete",
                    thought=f"Error occurred: {str(e)}",
                    confidence=0.0,
                    final_answer=f"Task failed due to error: {str(e)}"
                )
                self.state.history.append(error_response)
                return error_response

        # Max steps reached - summarize
        logger.info(f"Agent {self.agent_id} reached max steps, summarizing...")
        summary = self._perform_summarization()
        return summary

    def _execute_step(self, previous_response: Optional[AgentResponse]) -> AgentResponse:
        """
        Execute a single step of the agent.

        Args:
            previous_response: Response from the previous step

        Returns:
            AgentResponse for this step
        """
        # Build the prompt for this step
        prompt = self._build_step_prompt(previous_response)

        # Call LLM
        try:
            llm_output = self.llm_function(prompt)
            response_data = json.loads(llm_output)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM output: {e}")
            return AgentResponse(
                status="in_progress",
                thought=f"LLM parse error: {str(e)}",
                confidence=0.0,
                observation={"error": AgentError.LLM_PARSE_ERROR.value}
            )

        # Parse response
        try:
            response = AgentResponse(**response_data)
        except Exception as e:
            logger.error(f"Failed to create AgentResponse: {e}")
            return AgentResponse(
                status="in_progress",
                thought=f"Response validation error: {str(e)}",
                confidence=0.0
            )

        # If there's an action, execute it
        if response.action:
            observation = self._execute_action(response.action)
            response.observation = observation

        return response

    def _execute_action(self, action: Action) -> Any:
        """
        Execute a tool action.

        Args:
            action: Action to execute

        Returns:
            Result of the action or error message
        """
        tool_name = action.tool
        parameters = action.parameters

        # Validate the tool call
        error = validate_tool_call(
            tool_name,
            parameters,
            self.tool_registry.get_tools_config()
        )

        if error:
            logger.error(f"Tool validation failed: {error}")
            return {"error": error, "error_type": AgentError.INVALID_PARAMETERS.value}

        # Get the tool function
        tool_function = self.tool_registry.get_tool_function(tool_name)

        if not tool_function:
            logger.error(f"Tool function not found: {tool_name}")
            return {
                "error": f"Tool {tool_name} not found",
                "error_type": AgentError.INVALID_TOOL.value
            }

        # Execute the tool
        try:
            result = tool_function(**parameters)
            logger.info(f"Tool {tool_name} executed successfully")
            return result
        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            return {
                "error": str(e),
                "error_type": AgentError.TOOL_EXECUTION_FAILED.value
            }

    def _build_step_prompt(
        self,
        previous_response: Optional[AgentResponse],
        input_context: Optional[Dict] = None
    ) -> str:
        """
        Build the prompt for the current step.

        Args:
            previous_response: Previous step's response
            input_context: Optional context information to include in the prompt

        Returns:
            Complete prompt string
        """
        prompt = self.system_prompt + "\n\n"
        prompt += "=" * 60 + "\n"
        prompt += f"CURRENT STEP: {self.state.step}/{self.max_steps}\n"
        prompt += "=" * 60 + "\n\n"

        # Add context if available (from parameter or state)
        context = input_context or self.state.context
        if context:
            prompt += "AVAILABLE CONTEXT:\n"
            prompt += f"{json.dumps(context, indent=2)}\n\n"

        if previous_response:
            prompt += "PREVIOUS STEP:\n"
            prompt += f"Thought: {previous_response.thought}\n"
            if previous_response.action:
                prompt += f"Action: {previous_response.action.tool} "
                prompt += f"with {previous_response.action.parameters}\n"
            if previous_response.observation:
                prompt += f"Observation: {previous_response.observation}\n"
            prompt += f"Confidence: {previous_response.confidence}\n\n"

        if self.state.history:
            prompt += f"HISTORY (last 3 steps):\n"
            for step in self.state.history[-3:]:
                prompt += f"- {step.thought[:100]}...\n"
            prompt += "\n"

        prompt += "What is your next step? Respond with JSON following the output format.\n"

        return prompt

    def _perform_reflection(self) -> Dict[str, Any]:
        """
        Perform reflection at the midpoint.

        Returns:
            Reflection results as dict
        """
        reflection_prompt = get_reflection_prompt(
            self.task,
            self.state.history,
            self.state.step,
            self.max_steps
        )

        try:
            llm_output = self.llm_function(reflection_prompt)
            reflection_data = json.loads(llm_output)
            self.state.reflections.append(json.dumps(reflection_data))
            return reflection_data
        except Exception as e:
            logger.error(f"Reflection failed: {e}")
            return {"error": str(e)}

    def _perform_summarization(self) -> AgentResponse:
        """
        Perform summarization when max_steps is reached.

        Returns:
            Final AgentResponse with summary
        """
        summary_prompt = get_summarization_prompt(
            self.task,
            self.state.history,
            self.max_steps
        )

        try:
            llm_output = self.llm_function(summary_prompt)
            summary_data = json.loads(llm_output)

            # Ensure it's marked as complete
            summary_data['status'] = 'complete'

            return AgentResponse(**summary_data)
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return AgentResponse(
                status="complete",
                thought=f"Summarization error: {str(e)}",
                confidence=0.0,
                final_answer="Task incomplete due to max steps",
                observation={"error": AgentError.MAX_STEPS_REACHED.value}
            )

    def get_history(self) -> list:
        """Get the agent's execution history."""
        return self.state.history

    def get_state(self) -> AgentState:
        """Get the current agent state."""
        return self.state

    def set_context(self, context: Dict[str, Any]) -> None:
        """
        Set or update the agent's context.

        Args:
            context: Context dictionary to set
        """
        self.state.context = context

    def update_context(self, context: Dict[str, Any]) -> None:
        """
        Update the agent's context (merge with existing).

        Args:
            context: Context dictionary to merge with existing context
        """
        self.state.context.update(context)

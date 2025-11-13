"""
Orchestrator agent for coordinating multiple sub-agents.
"""
import json
import logging
from typing import Dict, List, Optional, Callable, Any
from .models import OrchestratorTask, OrchestratorResponse, AgentResponse
from .agent import Agent
from .tool_registry import ToolRegistry
from .prompts import get_orchestrator_prompt


logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Meta-agent that spawns and coordinates multiple sub-agents.
    """

    def __init__(
        self,
        overall_task: str,
        tool_registry: ToolRegistry,
        max_orchestrator_steps: int = 20,
        max_agent_steps: int = 10,
        llm_function: Optional[Callable] = None
    ):
        """
        Initialize the orchestrator.

        Args:
            overall_task: The overall task to accomplish
            tool_registry: Registry of available tools
            max_orchestrator_steps: Maximum orchestrator steps
            max_agent_steps: Default max steps for sub-agents
            llm_function: Function to call LLM
        """
        self.overall_task = overall_task
        self.tool_registry = tool_registry
        self.max_orchestrator_steps = max_orchestrator_steps
        self.max_agent_steps = max_agent_steps
        self.llm_function = llm_function or self._default_llm

        # State tracking
        self.agents: Dict[str, Agent] = {}
        self.agent_results: Dict[str, Any] = {}
        self.active_agents: List[str] = []
        self.completed_agents: List[str] = []
        self.failed_agents: List[str] = []
        self.pending_tasks: List[OrchestratorTask] = []

        self.current_step = 0

    def _default_llm(self, prompt: str) -> str:
        """Default LLM placeholder."""
        logger.warning("Using default LLM function - implement your own!")
        return json.dumps({
            "status": "complete",
            "thought": "No LLM configured",
            "next_action": "complete",
            "final_result": {"message": "Please configure an LLM function"}
        })

    def run(self) -> OrchestratorResponse:
        """
        Main orchestration loop.

        Returns:
            Final OrchestratorResponse
        """
        logger.info(f"Orchestrator starting task: {self.overall_task}")

        while self.current_step < self.max_orchestrator_steps:
            self.current_step += 1
            logger.info(f"Orchestrator step {self.current_step}/{self.max_orchestrator_steps}")

            # Check on active agents
            self._check_agent_statuses()

            # Get next action from orchestrator LLM
            try:
                action = self._decide_next_action()

                if action['next_action'] == 'complete':
                    return self._finalize_results()

                elif action['next_action'] == 'spawn_agent':
                    self._spawn_agent(action.get('new_agent'))

                elif action['next_action'] == 'wait':
                    logger.info("Orchestrator waiting for agents to complete")
                    # Could add async wait here

                elif action['next_action'] == 'synthesize':
                    # Synthesize results from completed agents
                    synthesized = self._synthesize_results()
                    logger.info(f"Synthesized results: {synthesized}")

            except Exception as e:
                logger.error(f"Orchestrator error: {e}")
                return OrchestratorResponse(
                    status="failed",
                    current_step=self.current_step,
                    thought=f"Orchestrator failed: {str(e)}",
                    agent_results=self.agent_results
                )

        # Max steps reached
        logger.warning("Orchestrator reached max steps")
        return self._finalize_results()

    def _decide_next_action(self) -> Dict[str, Any]:
        """
        Use LLM to decide the next orchestration action.

        Returns:
            Action dict with next_action and optional new_agent
        """
        prompt = get_orchestrator_prompt(
            self.overall_task,
            self.agent_results,
            self.active_agents,
            self.tool_registry.list_tools()
        )

        try:
            llm_output = self.llm_function(prompt)
            action_data = json.loads(llm_output)
            return action_data
        except Exception as e:
            logger.error(f"Failed to get orchestrator action: {e}")
            return {
                "status": "complete",
                "next_action": "complete",
                "thought": f"Error: {str(e)}"
            }

    def _spawn_agent(self, agent_config: Optional[Dict]) -> None:
        """
        Spawn a new sub-agent.

        Args:
            agent_config: Configuration for the new agent
        """
        if not agent_config:
            logger.warning("No agent config provided for spawning")
            return

        agent_id = agent_config.get('agent_id', f'agent_{len(self.agents)}')
        task = agent_config.get('task_description', '')
        tools = agent_config.get('tools', self.tool_registry.list_tools())
        max_steps = agent_config.get('max_steps', self.max_agent_steps)
        dependencies = agent_config.get('dependencies', [])

        # Check dependencies
        for dep_id in dependencies:
            if dep_id not in self.completed_agents:
                logger.info(f"Agent {agent_id} waiting on dependency {dep_id}")
                self.pending_tasks.append(OrchestratorTask(
                    agent_id=agent_id,
                    task_description=task,
                    tools=tools,
                    max_steps=max_steps,
                    dependencies=dependencies
                ))
                return

        # Create tool registry subset if needed
        agent_registry = self._create_agent_registry(tools)

        # Create and start agent
        agent = Agent(
            agent_id=agent_id,
            task=task,
            tool_registry=agent_registry,
            max_steps=max_steps,
            llm_function=self.llm_function
        )

        self.agents[agent_id] = agent
        self.active_agents.append(agent_id)

        logger.info(f"Spawned agent {agent_id} with task: {task}")

        # Run agent (in production, this could be async)
        try:
            result = agent.run()
            self._handle_agent_completion(agent_id, result)
        except Exception as e:
            logger.error(f"Agent {agent_id} failed: {e}")
            self._handle_agent_failure(agent_id, str(e))

    def _create_agent_registry(self, tool_names: List[str]) -> ToolRegistry:
        """
        Create a tool registry subset for an agent.

        Args:
            tool_names: List of tool names to include

        Returns:
            New ToolRegistry with specified tools
        """
        agent_registry = ToolRegistry()

        for tool_name in tool_names:
            if tool_name in self.tool_registry:
                tool_config = self.tool_registry.get_tool(tool_name)
                tool_function = self.tool_registry.get_tool_function(tool_name)

                # Recreate ToolDefinition from config
                from .models import ToolDefinition, ParameterDefinition

                params = {}
                for param_name, param_info in tool_config.get('parameters', {}).items():
                    params[param_name] = ParameterDefinition(**param_info)

                definition = ToolDefinition(
                    name=tool_config['name'],
                    description=tool_config['description'],
                    when_to_use=tool_config['when_to_use'],
                    returns=tool_config.get('returns', 'string'),
                    parameters=params
                )

                agent_registry.register_tool(definition, tool_function)

        return agent_registry

    def _check_agent_statuses(self) -> None:
        """Check status of all active agents."""
        # In a real implementation with async agents,
        # this would poll their status
        pass

    def _handle_agent_completion(self, agent_id: str, result: AgentResponse) -> None:
        """
        Handle completion of a sub-agent.

        Args:
            agent_id: ID of the completed agent
            result: Final AgentResponse from the agent
        """
        logger.info(f"Agent {agent_id} completed")

        if agent_id in self.active_agents:
            self.active_agents.remove(agent_id)

        self.completed_agents.append(agent_id)
        self.agent_results[agent_id] = result.model_dump()

        # Check if any pending tasks can now run
        self._check_pending_tasks()

    def _handle_agent_failure(self, agent_id: str, error: str) -> None:
        """
        Handle failure of a sub-agent.

        Args:
            agent_id: ID of the failed agent
            error: Error message
        """
        logger.error(f"Agent {agent_id} failed: {error}")

        if agent_id in self.active_agents:
            self.active_agents.remove(agent_id)

        self.failed_agents.append(agent_id)
        self.agent_results[agent_id] = {
            "status": "failed",
            "error": error
        }

    def _check_pending_tasks(self) -> None:
        """Check if any pending tasks can now be executed."""
        tasks_to_spawn = []

        for task in self.pending_tasks[:]:
            # Check if all dependencies are met
            deps_met = all(
                dep in self.completed_agents
                for dep in task.dependencies
            )

            if deps_met:
                tasks_to_spawn.append(task)
                self.pending_tasks.remove(task)

        # Spawn tasks whose dependencies are met
        for task in tasks_to_spawn:
            self._spawn_agent({
                'agent_id': task.agent_id,
                'task_description': task.task_description,
                'tools': task.tools,
                'max_steps': task.max_steps,
                'dependencies': task.dependencies
            })

    def _synthesize_results(self) -> Dict[str, Any]:
        """
        Synthesize results from multiple agents.

        Returns:
            Synthesized results
        """
        synthesis = {
            "completed_agents": len(self.completed_agents),
            "failed_agents": len(self.failed_agents),
            "results": {}
        }

        for agent_id in self.completed_agents:
            result = self.agent_results.get(agent_id, {})
            synthesis["results"][agent_id] = {
                "final_answer": result.get("final_answer"),
                "confidence": result.get("confidence", 0.0)
            }

        return synthesis

    def _finalize_results(self) -> OrchestratorResponse:
        """
        Finalize and return orchestrator results.

        Returns:
            Final OrchestratorResponse
        """
        synthesized = self._synthesize_results()

        return OrchestratorResponse(
            status="complete",
            active_agents=self.active_agents,
            completed_agents=self.completed_agents,
            failed_agents=self.failed_agents,
            current_step=self.current_step,
            thought="Orchestration complete",
            final_result=synthesized,
            agent_results=self.agent_results
        )

    def get_agent_history(self, agent_id: str) -> Optional[List[AgentResponse]]:
        """
        Get execution history of a specific agent.

        Args:
            agent_id: ID of the agent

        Returns:
            List of AgentResponses or None if agent not found
        """
        agent = self.agents.get(agent_id)
        if agent:
            return agent.get_history()
        return None

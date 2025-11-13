"""
Prompts for agent reflection and summarization.
"""


def get_reflection_prompt(
    task: str,
    history: list,
    current_step: int,
    max_steps: int
) -> str:
    """
    Generate a reflection prompt at the midpoint of execution.

    Args:
        task: The original task
        history: List of AgentResponse objects from previous steps
        current_step: Current step number
        max_steps: Maximum allowed steps

    Returns:
        Reflection prompt string
    """
    prompt = f"""
REFLECTION CHECKPOINT - Step {current_step}/{max_steps}

You have reached the midpoint of your execution. It's time to reflect on your progress.

ORIGINAL TASK:
{task}

YOUR PROGRESS SO FAR:
"""

    for i, step in enumerate(history, 1):
        prompt += f"\nStep {i}:\n"
        prompt += f"  Thought: {step.thought}\n"
        if step.action:
            prompt += f"  Action: {step.action.tool} with {step.action.parameters}\n"
        if step.observation:
            obs_str = str(step.observation)[:200]  # Truncate long observations
            prompt += f"  Observation: {obs_str}...\n"

    prompt += f"""

REFLECTION QUESTIONS:
1. Are you on the right track to solve this task?
2. Have you made meaningful progress?
3. Do you need to change your approach?
4. Can you complete this task in the remaining {max_steps - current_step} steps?
5. What should you focus on in the remaining steps?

INSTRUCTIONS:
Based on your reflection, respond with:
1. An honest assessment of your progress (0.0 to 1.0)
2. Any changes needed to your approach
3. A revised plan for the remaining steps

Respond in JSON format:
{{
  "progress_assessment": 0.0 to 1.0,
  "on_right_track": true or false,
  "issues_identified": ["issue1", "issue2", ...],
  "revised_approach": "description of any changes to your approach",
  "remaining_steps_plan": "concrete plan for remaining steps"
}}
"""
    return prompt


def get_summarization_prompt(
    task: str,
    history: list,
    max_steps: int
) -> str:
    """
    Generate a summarization prompt when max_steps is reached.

    Args:
        task: The original task
        history: List of AgentResponse objects from all steps
        max_steps: Maximum steps that were allowed

    Returns:
        Summarization prompt string
    """
    prompt = f"""
MAXIMUM STEPS REACHED - Summarization Required

You have reached the maximum allowed steps ({max_steps}) for this task.

ORIGINAL TASK:
{task}

COMPLETE EXECUTION HISTORY:
"""

    for i, step in enumerate(history, 1):
        prompt += f"\nStep {i}:\n"
        prompt += f"  Thought: {step.thought}\n"
        if step.action:
            prompt += f"  Action: {step.action.tool}({step.action.parameters})\n"
        if step.observation:
            obs_str = str(step.observation)[:300]
            prompt += f"  Observation: {obs_str}\n"
        if step.plan:
            prompt += f"  Plan: {step.plan}\n"
        prompt += f"  Confidence: {step.confidence}\n"

    prompt += """

SUMMARIZATION INSTRUCTIONS:
Since you've reached the maximum steps, please provide:

1. A summary of what you accomplished
2. What you discovered or learned
3. What remains incomplete or unresolved
4. Your best answer based on current findings (even if incomplete)
5. Recommendations for how to complete this task

Respond in JSON format:
{
  "status": "complete",
  "thought": "final summary of your work",
  "final_answer": "your best answer based on current findings",
  "accomplishments": ["thing1", "thing2", ...],
  "incomplete_items": ["item1", "item2", ...],
  "recommendations": "how to complete this task",
  "confidence": 0.0 to 1.0,
  "final_sources": ["source1", "source2", ...]
}
"""
    return prompt


def get_orchestrator_prompt(
    overall_task: str,
    agent_results: dict,
    active_agents: list,
    available_tools: list
) -> str:
    """
    Generate prompt for the orchestrator agent.

    Args:
        overall_task: The overall task to accomplish
        agent_results: Results from completed agents
        active_agents: Currently active agent IDs
        available_tools: List of available tools

    Returns:
        Orchestrator prompt string
    """
    prompt = f"""
You are an Orchestrator Agent responsible for coordinating multiple sub-agents to accomplish complex tasks.

OVERALL TASK:
{overall_task}

AVAILABLE TOOLS FOR SUB-AGENTS:
{', '.join(available_tools)}

CURRENTLY ACTIVE AGENTS:
{', '.join(active_agents) if active_agents else 'None'}

COMPLETED AGENT RESULTS:
"""

    if agent_results:
        for agent_id, result in agent_results.items():
            prompt += f"\n{agent_id}:\n"
            prompt += f"  Status: {result.get('status', 'unknown')}\n"
            prompt += f"  Answer: {str(result.get('final_answer', 'N/A'))[:200]}\n"
            prompt += f"  Confidence: {result.get('confidence', 0.0)}\n"
    else:
        prompt += "None yet\n"

    prompt += """

YOUR RESPONSIBILITIES:
1. Break down the overall task into sub-tasks
2. Assign sub-tasks to specialized agents
3. Monitor agent progress
4. Coordinate dependencies between agents
5. Synthesize results from multiple agents
6. Decide when the overall task is complete

AGENT SPAWNING:
When you need to spawn a new agent, specify:
- agent_id: unique identifier
- task_description: what the agent should do
- tools: list of tools it can use
- max_steps: maximum steps for the agent
- dependencies: other agents that must complete first

RESPONSE FORMAT:
{
  "status": "in_progress" or "complete",
  "thought": "your reasoning about orchestration",
  "next_action": "spawn_agent" or "wait" or "synthesize" or "complete",
  "new_agent": {
    "agent_id": "agent_name",
    "task_description": "...",
    "tools": ["tool1", "tool2"],
    "max_steps": 10,
    "dependencies": []
  } or null,
  "final_result": {...} or null
}
"""
    return prompt

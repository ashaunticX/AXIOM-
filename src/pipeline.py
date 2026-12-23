"""Multi-agent LangGraph research report pipeline with REAL LLM calls.

Pipeline stages:
1. Planner: Breaks a research topic into 3 parallel sub-tasks
2. Workers: Execute sub-tasks concurrently via LangGraph fan-out (real LLM calls)
3. Judge: Evaluates all outputs via LLM with structured output, synthesizes final report
4. Output: Clean terminal dashboard showing the full lifecycle with quality metrics
"""

from __future__ import annotations

import asyncio
import os
import sys
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from dataclasses import dataclass
from operator import or_

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
import logging

# Import config
from src.config import get_config, WorkerConfig, PipelineConfig

# Configure logging for retry visibility
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration & Models
# ---------------------------------------------------------------------------


class PipelineStage(Enum):
    PLANNING = "planning"
    WORKERS = "workers"
    JUDGING = "judging"
    COMPLETE = "complete"
    FAILED = "failed"


class WorkerId(str, Enum):
    W1 = "W1"
    W2 = "W2"
    W3 = "W3"


class Task(TypedDict):
    id: str
    description: str
    assignee: WorkerId
    status: str  # "pending", "completed", "failed"
    result: Optional[str]
    retry_count: int
    max_retries: int


class JudgeResult(BaseModel):
    """Structured output from the LLM judge."""
    confidence_score: int = Field(ge=1, le=10, description="Confidence score 1-10")
    notes: str = Field(description="Evaluation notes")
    recommendations: List[str] = Field(default_factory=list, description="Actionable recommendations")


class PipelineState(TypedDict):
    topic: str
    stage: PipelineStage
    planned_tasks: List[Task]
    worker_results: Annotated[Dict[WorkerId, Optional[str]], or_]
    judge_score: Optional[int]
    judge_notes: str
    final_report: str
    judge_result: Dict[str, Any]
    error: Optional[str]
    completed: bool


# ---------------------------------------------------------------------------
# LLM Client Setup
# ---------------------------------------------------------------------------


def get_anthropic_client():
    """Get or create Anthropic client from environment."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable not set. "
            "Please set it to run the pipeline with real LLM calls."
        )
    try:
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        raise ImportError("anthropic package not installed. Run: pip install anthropic")


# ---------------------------------------------------------------------------
# Node: Planner (uses LLM to decompose topic)
# ---------------------------------------------------------------------------


async def planner_node(state: PipelineState) -> Dict[str, Any]:
    """Node 1: Use LLM to plan the research report by breaking topic into 3 sub-tasks."""
    topic: str = state["topic"]
    print(f"[PLANNER] Analyzing topic: {topic}")

    client = get_anthropic_client()
    config = get_config()

    # Use LLM to generate 3 focused research sub-tasks
    prompt = f"""You are a research planner. Break down the following topic into exactly 3 focused sub-tasks for parallel research.

Topic: {topic}

Generate 3 distinct sub-tasks that together provide comprehensive coverage. Each task should be specific and actionable for a research agent.

Return ONLY a JSON array with this exact structure:
[
  {{"id": "T1", "description": "Analyze the core technical foundations of {topic}"}},
  {{"id": "T2", "description": "Survey recent breakthroughs and trends in {topic}"}},
  {{"id": "T3", "description": "Identify real-world applications and case studies of {topic}"}}
]"""

    try:
        response = await asyncio.to_thread(
            client.messages.create,
            model="claude-3-5-haiku-20241022",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )
        import json
        tasks_data = json.loads(response.content[0].text)
    except Exception as e:
        print(f"[PLANNER] LLM call failed, using fallback: {e}")
        # Fallback to structured defaults
        tasks_data = [
            {"id": "T1", "description": f"Analyze the core technical foundations of {topic}"},
            {"id": "T2", "description": f"Survey recent breakthroughs and trends in {topic}"},
            {"id": "T3", "description": f"Identify real-world applications and case studies of {topic}"},
        ]

    # Get worker configs for retry settings
    worker_configs = {w.id: w for w in config.workers}

    tasks: List[Task] = []
    for i, task_data in enumerate(tasks_data):
        worker_id = WorkerId(f"W{i+1}")
        w_config = worker_configs.get(worker_id.value)
        max_retries = w_config.max_retries if w_config else config.max_retries

        tasks.append({
            "id": task_data["id"],
            "description": task_data["description"],
            "assignee": worker_id,
            "status": "pending",
            "result": None,
            "retry_count": 0,
            "max_retries": max_retries,
        })

    print(
        "[PLANNER] Decomposed into 3 tasks:"
        + "\n  T1 (" + tasks[0]["assignee"] + "): " + tasks[0]["description"]
        + "\n  T2 (" + tasks[1]["assignee"] + "): " + tasks[1]["description"]
        + "\n  T3 (" + tasks[2]["assignee"] + "): " + tasks[2]["description"]
    )

    return {
        "stage": PipelineStage.WORKERS,
        "planned_tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Worker with Real LLM + Exponential Backoff Retry
# ---------------------------------------------------------------------------


@dataclass
class WorkerContext:
    """Context passed to worker for execution."""
    worker_id: WorkerId
    task_description: str
    max_retries: int
    worker_name: str


async def execute_worker_with_retry(ctx: WorkerContext) -> str:
    """Execute worker LLM call with exponential backoff retry."""
    client = get_anthropic_client()
    config = get_config()

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(ctx.max_retries + 1),  # +1 for initial attempt
        retry=retry_if_exception_type((Exception,)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _call_llm():
        prompt = f"""You are {ctx.worker_name}, a specialized research agent.

Research Task: {ctx.task_description}

Provide a comprehensive, well-structured research response covering:
1. Key findings and insights
2. Specific details, metrics, or examples where applicable
3. Current state of the art / latest developments
4. Critical challenges or open questions

Be thorough but concise. Target 300-500 words of high-quality research content."""

        response = await asyncio.to_thread(
            client.messages.create,
            model="claude-3-5-sonnet-20241022",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    return await _call_llm()


def _worker_node_factory(worker_id: WorkerId):
    """Factory to create a worker node for a specific worker ID."""
    config = get_config()
    worker_configs = {w.id: w for w in config.workers}
    w_config = worker_configs.get(worker_id.value)

    async def worker_node(state: PipelineState) -> Dict[str, Any]:
        """Execute a worker's sub-task with retry logic via LLM."""
        # Find the task assigned to this worker
        task: Optional[Task] = None
        for t in state["planned_tasks"]:
            if t["assignee"] == worker_id:
                task = t
                break

        if task is None:
            print(f"[WORKER {worker_id}] No task assigned!")
            return {}

        print(f"[WORKER {worker_id}] Starting: {task['description']}")

        # Check if we've exhausted retries
        if task["status"] == "failed" and task["retry_count"] >= task["max_retries"]:
            print(f"[WORKER {worker_id}] Exhausted retries, marking as permanent failure")
            return {"worker_results": {worker_id: None}}

        try:
            ctx = WorkerContext(
                worker_id=worker_id,
                task_description=task["description"],
                max_retries=task["max_retries"],
                worker_name=w_config.name if w_config else f"Worker {worker_id}",
            )

            result = await execute_worker_with_retry(ctx)
            task["status"] = "completed"
            task["result"] = result
            task["retry_count"] = 0  # reset on success
            print(f"[WORKER {worker_id}] OK Completed ({len(result)} chars)")

        except Exception as e:
            # Increment retry count
            task["retry_count"] = task.get("retry_count", 0) + 1
            task["status"] = "failed"
            task["result"] = None
            print(f"[WORKER {worker_id}] FAIL (attempt {task['retry_count']}): {e}")

            # If under max retries, signal to retry by returning None result
            if task["retry_count"] <= task["max_retries"]:
                existing_results = state.get("worker_results", {})
                new_results = dict(existing_results)
                new_results[worker_id] = None
                return {"worker_results": new_results}

        # Success or permanent failure
        existing_results = state.get("worker_results", {})
        new_results = dict(existing_results)
        new_results[worker_id] = task["result"]
        return {"worker_results": new_results}

    return worker_node


# ---------------------------------------------------------------------------
# Node: Judge (LLM with structured output)
# ---------------------------------------------------------------------------


async def judge_node(state: PipelineState) -> Dict[str, Any]:
    """Node 3: Use LLM with structured output to evaluate all worker outputs."""
    print("[JUDGE] Evaluating all worker outputs via LLM...")

    client = get_anthropic_client()
    worker_results: Dict[WorkerId, Optional[str]] = state["worker_results"]
    tasks: List[Task] = state["planned_tasks"]

    # Build context for judge
    results_text = ""
    completed_count = 0
    failed_ids: List[WorkerId] = []

    for task in tasks:
        wid: WorkerId = task["assignee"]
        result: Optional[str] = worker_results.get(wid)
        if result is not None and result != "":
            completed_count += 1
            results_text += f"\n=== {wid.upper()} ({task['id']}) ===\n{result}\n"
        else:
            failed_ids.append(wid)
            results_text += f"\n=== {wid.upper()} ({task['id']}) ===\n[FAILED / MISSING]\n"

    # LLM Judge with structured output
    judge_prompt = f"""You are an expert research evaluator. Assess the quality and completeness of the following parallel research outputs.

Research Topic: {state['topic']}

Worker Outputs:
{results_text}

Evaluate and return a JSON object with this exact structure:
{{
  "confidence_score": <integer 1-10>,
  "notes": "<string: your evaluation summary>",
  "recommendations": ["<string>", "..."]
}}

Scoring guidelines:
- 10: All workers succeeded with high-quality, comprehensive outputs
- 8-9: All succeeded, minor gaps in depth
- 6-7: One worker failed but two strong outputs available
- 4-5: One worker failed, remaining outputs have gaps
- 2-3: Multiple workers failed, insufficient data
- 1: Complete failure

Notes should explain the score rationale. Recommendations should be actionable."""

    try:
        response = await asyncio.to_thread(
            client.messages.create,
            model="claude-3-5-sonnet-20241022",
            max_tokens=1500,
            messages=[{"role": "user", "content": judge_prompt}],
        )

        import json
        judge_data = json.loads(response.content[0].text)

        # Validate and create structured result
        judge_result = JudgeResult(**judge_data)
        score = judge_result.confidence_score
        notes = judge_result.notes
        recommendations = judge_result.recommendations

    except Exception as e:
        print(f"[JUDGE] LLM evaluation failed, using fallback: {e}")
        # Fallback scoring logic
        if len(failed_ids) == 0:
            score = 10
            notes = "All workers succeeded. Full confidence in aggregated report."
            recommendations = []
        elif len(failed_ids) == 1:
            score = 6
            notes = (
                f"One worker failed ({', '.join(str(f) for f in failed_ids)}), "
                f"but two successful outputs were available. Report synthesized from "
                f"partial data with a noted gap."
            )
            recommendations = [
                "Re-run the failed worker's sub-task",
                "Accept the partial report with a disclaimer",
            ]
        else:
            score = 2
            notes = (
                f"Multiple workers failed ({', '.join(str(f) for f in failed_ids)}). "
                f"Insufficient data for a reliable report."
            )
            recommendations = [
                "Retry all failed workers",
                "Fall back to a summary of only the successful workers",
            ]

    # Build synthesized report from successful workers
    synthesized_parts = []
    for task in tasks:
        wid: WorkerId = task["assignee"]
        result: Optional[str] = worker_results.get(wid)
        if result is not None and result != "":
            synthesized_parts.append(f"=== {wid.upper()} ===\n{result}")
        else:
            synthesized_parts.append(f"=== {wid.upper()} ===\n[FAILED / MISSING]")

    synthesized = "\n\n".join(synthesized_parts) if synthesized_parts else "[No successful outputs to synthesize]"

    print(f"[JUDGE] Score: {score}/10")
    print(f"[JUDGE] Notes: {notes}")
    if recommendations:
        print(f"[JUDGE] Recommendations: {', '.join(recommendations)}")

    judge_result_dict = {
        "confidence_score": score,
        "final_report": synthesized,
        "recommendations": recommendations,
    }

    return {
        "stage": PipelineStage.COMPLETE,
        "judge_score": score,
        "judge_notes": notes,
        "final_report": synthesized,
        "recommendations": recommendations,
        "judge_result": judge_result_dict,
    }


# ---------------------------------------------------------------------------
# LangGraph StateGraph builder (TRUE PARALLEL FAN-OUT)
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """Build the LangGraph StateGraph with TRUE parallel worker execution."""
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("worker_w1", _worker_node_factory(WorkerId.W1))
    graph.add_node("worker_w2", _worker_node_factory(WorkerId.W2))
    graph.add_node("worker_w3", _worker_node_factory(WorkerId.W3))
    graph.add_node("judge", judge_node)

    # Edges: Planner -> Parallel Workers (TRUE FAN-OUT) -> Judge
    graph.add_edge("planner", "worker_w1")
    graph.add_edge("planner", "worker_w2")
    graph.add_edge("planner", "worker_w3")
    graph.add_edge("worker_w1", "judge")
    graph.add_edge("worker_w2", "judge")
    graph.add_edge("worker_w3", "judge")
    graph.add_edge("judge", END)

    # Set entry point
    graph.set_entry_point("planner")

    return graph


def compile_graph() -> Any:
    """Compile the graph with checkpointing for resilience."""
    graph = build_graph()
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Async Pipeline Runner (uses compiled StateGraph for TRUE parallelism)
# ---------------------------------------------------------------------------


async def run_pipeline_async(topic: str) -> PipelineState:
    """Execute the pipeline using compiled StateGraph for TRUE parallel execution."""
    print("=" * 70)
    print("  AXIOM MULTI-AGENT RESEARCH PIPELINE (Real LLM + True Parallel)")
    print("=" * 70)
    print(f"  Topic: {topic}")
    print("=" * 70 + "\n")

    compiled_graph = compile_graph()

    # Initial state
    initial_state: PipelineState = {
        "topic": topic,
        "stage": PipelineStage.PLANNING,
        "planned_tasks": [],
        "worker_results": {},
        "judge_score": None,
        "judge_notes": "",
        "final_report": "",
        "judge_result": {},
        "error": None,
        "completed": False,
    }

    # Configure for parallel execution
    config = {"configurable": {"thread_id": f"pipeline-{topic[:20]}"}}

    print("[EXECUTING] Running compiled StateGraph with parallel fan-out...\n")

    try:
        # Stream execution to see progress
        final_state = None
        async for chunk in compiled_graph.astream(initial_state, config=config):
            for node_name, node_output in chunk.items():
                if node_output:
                    # Update state incrementally
                    for key, value in node_output.items():
                        initial_state[key] = value
                    print(f"[GRAPH] Completed node: {node_name}")
        final_state = initial_state

    except Exception as e:
        print(f"[ERROR] Pipeline execution failed: {e}")
        return {
            **initial_state,
            "error": str(e),
            "stage": PipelineStage.FAILED,
            "completed": False,
        }

    # Print final output
    print("\n" + "=" * 70)
    print("  FINAL OUTPUT / SYNTHESIZED REPORT")
    print("=" * 70)
    print(final_state.get("final_report", "[No report generated]"))

    print("\n" + "=" * 70)
    print("  PIPELINE SUMMARY")
    print("=" * 70)
    print(f"  Topic: {final_state.get('topic', topic)}")
    print(f"  Judge Score: {final_state.get('judge_score', 'N/A')}/10")
    print(f"  Judge Notes: {final_state.get('judge_notes', 'N/A')}")
    completed_tasks = sum(1 for t in final_state.get("planned_tasks", []) if t.get("status") == "completed")
    print(f"  Workers completed: {completed_tasks}/3")
    if final_state.get("judge_score", 10) < 10:
        failed = [t["assignee"] for t in final_state.get("planned_tasks", []) if t.get("status") == "failed"]
        print(f"  Failed workers: {', '.join(str(f) for f in failed)}")
    print("=" * 70 + "\n")

    return {
        "topic": final_state.get("topic", topic),
        "stage": final_state.get("stage", PipelineStage.COMPLETE),
        "planned_tasks": final_state.get("planned_tasks", []),
        "worker_results": final_state.get("worker_results", {}),
        "judge_score": final_state.get("judge_score"),
        "judge_notes": final_state.get("judge_notes", ""),
        "final_report": final_state.get("final_report", ""),
        "judge_result": final_state.get("judge_result", {}),
        "error": final_state.get("error"),
        "completed": True,
    }


# ---------------------------------------------------------------------------
# Sync wrapper for CLI
# ---------------------------------------------------------------------------


def run_pipeline(topic: str) -> PipelineState:
    """Sync wrapper for CLI entry point."""
    return asyncio.run(run_pipeline_async(topic))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/pipeline.py <research-topic>")
        print("\nExample:")
        print('  python src/pipeline.py "latest trends in quantum computing"')
        print("\nRequires: ANTHROPIC_API_KEY environment variable set")
        sys.exit(1)

    topic = " ".join(sys.argv[1:])
    run_pipeline(topic)
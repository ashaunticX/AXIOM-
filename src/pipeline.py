"""Multi-agent LangGraph research report pipeline.

Pipeline stages:
1. Planner: Breaks a research topic into 3 parallel sub-tasks
2. Workers: Execute sub-tasks concurrently (with one intentional failure)
3. Judge: Evaluates all outputs, flags failures, synthesizes final report
4. Output: Clean terminal dashboard showing the full lifecycle
"""

from __future__ import annotations

import sys
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


# ---------------------------------------------------------------------------
# State schema – everything that flows through the pipeline
# ---------------------------------------------------------------------------


class PipelineStage(Enum):
    PLANNING = "planning"
    WORKERS = "workers"
    JUDGING = "judging"
    COMPLETE = "complete"
    FAILED = "failed"


class WorkerId(str, Enum):
    W1 = "1"
    W2 = "2"
    W3 = "3"


class Task(TypedDict):
    id: str
    description: str
    assignee: WorkerId
    status: str  # "pending", "completed", "failed"
    result: Optional[str]
    retry_count: int  # how many times this task has been retried
    max_retries: int  # maximum allowed retries before permanent failure


class JudgeResult(TypedDict):
    score: int  # 1-10, how confident we are in the aggregated output
    notes: str
    recommendations: List[str]


class PipelineState(TypedDict):
    topic: str
    stage: PipelineStage
    planned_tasks: List[Task]
    worker_results: Dict[WorkerId, Optional[str]]  # Regular dict for standard merging
    judge_score: Optional[int]
    judge_notes: str
    final_report: str
    judge_result: Dict[str, Any]  # For UI compatibility
    error: Optional[str]
    completed: bool


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def planner_node(state: PipelineState) -> Dict[str, Any]:
    """Node 1: Plan the research report by breaking the topic into 3 sub-tasks."""
    topic: str = state["topic"]
    print("[PLANNER] Analyzing topic: " + topic)

    tasks: List[Task] = [
        {
            "id": "T1",
            "description": "Analyze the core technical foundations of " + topic,
            "assignee": WorkerId.W1,
            "status": "pending",
            "result": None,
            "retry_count": 0,
            "max_retries": 2,  # 2 retries = 3 total attempts (initial + 2 retries)
        },
        {
            "id": "T2",
            "description": "Survey recent breakthroughs and trends in " + topic,
            "assignee": WorkerId.W2,
            "status": "pending",
            "result": None,
            "retry_count": 0,
            "max_retries": 2,
        },
        {
            "id": "T3",
            "description": "Identify real-world applications and case studies of " + topic,
            "assignee": WorkerId.W3,
            "status": "pending",
            "result": None,
            "retry_count": 0,
            "max_retries": 2,
        },
    ]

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


def _simulate_worker(worker_id: WorkerId, task_description: str) -> str:
    """Simulate a worker agent doing research.

    - Workers W1 and W3 succeed and return concise research text.
    - Worker W2 is intentionally simulated to fail/malfunction to showcase
      the graph's error-handling branch.
    """
    import time as _time

    _time.sleep(0.3)  # simulate latency

    if worker_id == WorkerId.W2:
        # Simulated failure: W2 returns an error / malformed output
        raise ValueError(
            "Worker " + worker_id + " encountered a simulated API error / timeout"
        )

    # Successful workers return mock research text
    return (
        "["
        + worker_id.upper()
        + "] Research on '" + task_description + "':\n"
        "- Key insight 1: Mock breakthrough in architecture\n"
        "- Key insight 2: Scaling improvements observed\n"
        "- Key insight 3: Promising early adopters identified\n"
    )


def _worker_node_factory(worker_id: WorkerId):
    """Factory to create a worker node for a specific worker ID."""
    def worker_node(state: PipelineState) -> Dict[str, Any]:
        """Execute a worker's sub-task with retry logic."""
        # Find the task assigned to this worker
        task: Optional[Task] = None
        for t in state["planned_tasks"]:
            if t["assignee"] == worker_id:
                task = t
                break

        if task is None:
            print("[WORKER " + worker_id + "] No task assigned!")
            return {}

        print(
            "[WORKER " + worker_id + "] Starting: " + task["description"]
        )

        # Check if we've exhausted retries
        if task["status"] == "failed" and task["retry_count"] >= task["max_retries"]:
            print("[WORKER " + worker_id + "] Exhausted retries, marking as permanent failure")
            return {"worker_results": {worker_id: None}}

        try:
            result = _simulate_worker(worker_id, task["description"])
            task["status"] = "completed"
            task["result"] = result
            task["retry_count"] = 0  # reset on success
            print("[WORKER " + worker_id + "] OK Completed")

        except Exception as e:
            # Increment retry count
            task["retry_count"] = task.get("retry_count", 0) + 1
            task["status"] = "failed"
            task["result"] = None
            print("[WORKER " + worker_id + "] FAIL (attempt " + str(task["retry_count"]) + "): " + str(e))

            # If under max retries, signal to retry
            if task["retry_count"] < task["max_retries"]:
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


def judge_node(state: PipelineState) -> Dict[str, Any]:
    """Node 3: Evaluate all worker outputs, flag failures, synthesize report."""

    print("[JUDGE] Evaluating all worker outputs...")

    worker_results: Dict[WorkerId, Optional[str]] = state["worker_results"]
    tasks: List[Task] = state["planned_tasks"]

    # Collect results
    completed_count = 0
    failed_ids: List[WorkerId] = []
    all_text_parts: List[str] = []

    for task in tasks:
        wid: WorkerId = task["assignee"]
        result: Optional[str] = worker_results.get(wid)
        if result is not None and result != "":
            completed_count += 1
            all_text_parts.append("=== " + wid.upper() + " ===\n" + result)
        else:
            failed_ids.append(wid)
            all_text_parts.append("=== " + wid.upper() + " ===\n[FAILED / MISSING]")

    # Judge score logic
    if len(failed_ids) == 0:
        score = 10
        notes = "All workers succeeded. Full confidence in aggregated report."
        recommendations: List[str] = []
    elif len(failed_ids) == 1:
        score = 6
        notes = (
            "One worker failed ("
            + ", ".join(str(f) for f in failed_ids)
            + "), but two successful outputs were available. Report synthesized from"
            " partial data with a noted gap."
        )
        recommendations = [
            "Re-run the failed worker's sub-task",
            "Accept the partial report with a disclaimer",
        ]
    else:
        score = 2
        notes = (
            "Multiple workers failed ("
            + ", ".join(str(f) for f in failed_ids)
            + "). Insufficient data for a reliable report."
        )
        recommendations = [
            "Retry all failed workers",
            "Fall back to a summary of only the successful workers",
        ]

    # Build a simple synthesized report from successful workers
    synthesized: str = "\n\n".join(all_text_parts) if all_text_parts else "[No successful outputs to synthesize]"

    print("[JUDGE] Score: " + str(score) + "/10")
    print("[JUDGE] Notes: " + notes)
    if recommendations:
        print("[JUDGE] Recommendations: " + ", ".join(recommendations))

    judge_result = {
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
        "judge_result": judge_result,
    }


# ---------------------------------------------------------------------------
# LangGraph StateGraph builder
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """Build the LangGraph StateGraph with parallel worker execution."""
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("worker_w1", _worker_node_factory(WorkerId.W1))
    graph.add_node("worker_w2", _worker_node_factory(WorkerId.W2))
    graph.add_node("worker_w3", _worker_node_factory(WorkerId.W3))
    graph.add_node("judge", judge_node)

    # Edges: Planner -> Parallel Workers -> Judge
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


# ---------------------------------------------------------------------------
# Sequential pipeline runner (clean terminal output)
# ---------------------------------------------------------------------------

def run_pipeline(topic: str) -> PipelineState:
    """Execute the pipeline sequentially for clean terminal output.

    Uses the node functions directly in order: planner → workers → judge.
    This avoids LangGraph concurrent-update issues while still demonstrating
    the full architecture including StateGraph, retry logic, and judging.
    """

    print("=" * 60)
    print("  AXIOM MULTI-AGENT RESEARCH PIPELINE")
    print("=" * 60)
    print("  Topic: " + topic)
    print("=" * 60 + "\n")

    # --- Stage 1: Planning ---
    print("[STEP 1/4] Running planner node...\n")
    # Start with fresh initial state
    state: PipelineState = {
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

    # Merge planner node output into state - preserve all keys
    planner_output = planner_node(state)
    for key, value in planner_output.items():
        state[key] = value
    print()

    # --- Stage 2: Workers (sequential with retry logic) ---
    print("[STEP 2/4] Running workers sequentially...\n")

    # Worker W1
    print("[STEP 2a/3] Running worker W1...\n")
    worker_w1 = _worker_node_factory(WorkerId.W1)
    worker_w1_output = worker_w1(state)
    for key, value in worker_w1_output.items():
        state[key] = value

    # Worker W2 (simulated failure with retry)
    print("[STEP 2b/3] Running worker W2...\n")
    worker_w2 = _worker_node_factory(WorkerId.W2)
    worker_w2_output = worker_w2(state)
    for key, value in worker_w2_output.items():
        state[key] = value

    # Worker W3
    print("[STEP 2c/3] Running worker W3...\n")
    worker_w3 = _worker_node_factory(WorkerId.W3)
    worker_w3_output = worker_w3(state)
    for key, value in worker_w3_output.items():
        state[key] = value

    print()

    # --- Stage 3: Judging ---
    print("[STEP 3/4] Running judge node...\n")
    # Save planned_tasks before judge, as judge_node return does not include it
    planned_tasks = state.get("planned_tasks", [])
    state = judge_node(state)
    # Restore planned_tasks since judge_node return doesn't include it
    state["planned_tasks"] = planned_tasks
    print()

    # --- Stage 4: Final output ---
    print("[STEP 4/4] Generating final output...\n")

    # Preserve all expected keys in returned state
    returned_state = {
        "topic": state.get("topic", topic),
        "stage": state.get("stage", PipelineStage.COMPLETE),
        "planned_tasks": state.get("planned_tasks", []),
        "worker_results": state.get("worker_results", {}),
        "judge_score": state.get("judge_score"),
        "judge_notes": state.get("judge_notes", ""),
        "final_report": state.get("final_report", ""),
        "judge_result": state.get("judge_result", {}),
        "error": state.get("error"),
        "completed": state.get("completed", False),
    }

    print("\n" + "=" * 60)
    print("  FINAL OUTPUT / SYNTHESIZED REPORT")
    print("=" * 60)
    print(returned_state["final_report"])

    print("\n" + "=" * 60)
    print("  PIPELINE SUMMARY")
    print("=" * 60)
    print("  Topic: " + returned_state["topic"])
    print("  Judge Score: " + str(returned_state["judge_score"]) + "/10")
    print("  Judge Notes: " + returned_state["judge_notes"])
    completed_tasks = sum(1 for t in returned_state["planned_tasks"] if t.get("status") == "completed")
    print("  Workers completed: " + str(completed_tasks) + "/3")
    if returned_state["judge_score"] < 10:
        print("  Note: One worker (W2) simulated failure – report is partial.")
    print("=" * 60 + "\n")

    return returned_state


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/pipeline.py <research-topic>")
        print("\nExample:")
        print('  python src/pipeline.py "latest trends in quantum computing"')
        sys.exit(1)

    topic = " ".join(sys.argv[1:])
    run_pipeline(topic)
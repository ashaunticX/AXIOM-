"""Tests for the multi-agent research pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
from pipeline import (
    PipelineStage,
    WorkerId,
    Task,
    PipelineState,
    planner_node,
    _worker_node_factory,
    judge_node,
    run_pipeline,
    _simulate_worker,
)


class TestPlannerNode:
    def test_planner_creates_three_tasks(self):
        state: PipelineState = {
            "topic": "test topic",
            "stage": PipelineStage.PLANNING,
            "planned_tasks": [],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = planner_node(state)

        assert result["stage"] == PipelineStage.WORKERS
        assert len(result["planned_tasks"]) == 3
        assert result["planned_tasks"][0]["id"] == "T1"
        assert result["planned_tasks"][1]["id"] == "T2"
        assert result["planned_tasks"][2]["id"] == "T3"

    def test_planner_task_structure(self):
        state: PipelineState = {
            "topic": "quantum computing",
            "stage": PipelineStage.PLANNING,
            "planned_tasks": [],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = planner_node(state)

        task = result["planned_tasks"][0]
        assert task["id"] == "T1"
        assert "quantum computing" in task["description"]
        assert task["assignee"] == WorkerId.W1
        assert task["status"] == "pending"
        assert task["retry_count"] == 0
        assert task["max_retries"] == 2


class TestWorkerNode:
    def test_worker_1_succeeds(self):
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Test task",
                    "assignee": WorkerId.W1,
                    "status": "pending",
                    "result": None,
                    "retry_count": 0,
                    "max_retries": 2,
                }
            ],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        worker_fn = _worker_node_factory(WorkerId.W1)
        result = worker_fn(state)

        assert WorkerId.W1 in result["worker_results"]
        assert result["worker_results"][WorkerId.W1] is not None
        assert "Research on" in result["worker_results"][WorkerId.W1]

    def test_worker_2_fails_on_first_attempt(self):
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T2",
                    "description": "Test task",
                    "assignee": WorkerId.W2,
                    "status": "pending",
                    "result": None,
                    "retry_count": 0,
                    "max_retries": 2,
                }
            ],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        worker_fn = _worker_node_factory(WorkerId.W2)
        result = worker_fn(state)

        assert WorkerId.W2 in result["worker_results"]
        assert result["worker_results"][WorkerId.W2] is None

    def test_worker_retry_logic(self):
        """Test that worker increments retry_count on failure."""
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T2",
                    "description": "Test task",
                    "assignee": WorkerId.W2,
                    "status": "pending",
                    "result": None,
                    "retry_count": 0,
                    "max_retries": 2,
                }
            ],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }

        # First attempt - should fail and increment retry_count
        worker_fn = _worker_node_factory(WorkerId.W2)
        worker_fn(state)
        task = state["planned_tasks"][0]
        assert task["retry_count"] == 1
        assert task["status"] == "failed"

    def test_worker_permanent_failure_after_max_retries(self):
        """Test that worker marks permanent failure after exceeding max_retries."""
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T2",
                    "description": "Test task",
                    "assignee": WorkerId.W2,
                    "status": "failed",
                    "result": None,
                    "retry_count": 3,  # Exceeds max_retries=2
                    "max_retries": 2,
                }
            ],
            "worker_results": {},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        worker_fn = _worker_node_factory(WorkerId.W2)
        result = worker_fn(state)

        assert result["worker_results"][WorkerId.W2] is None


class TestJudgeNode:
    def test_judge_all_succeeded(self):
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Task 1",
                    "assignee": WorkerId.W1,
                    "status": "completed",
                    "result": "Result 1",
                    "retry_count": 0,
                    "max_retries": 1,
                },
                {
                    "id": "T2",
                    "description": "Task 2",
                    "assignee": WorkerId.W2,
                    "status": "completed",
                    "result": "Result 2",
                    "retry_count": 0,
                    "max_retries": 1,
                },
                {
                    "id": "T3",
                    "description": "Task 3",
                    "assignee": WorkerId.W3,
                    "status": "completed",
                    "result": "Result 3",
                    "retry_count": 0,
                    "max_retries": 1,
                },
            ],
            "worker_results": {
                WorkerId.W1: "Result 1",
                WorkerId.W2: "Result 2",
                WorkerId.W3: "Result 3",
            },
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = judge_node(state)

        assert result["judge_score"] == 10
        assert "All workers succeeded" in result["judge_notes"]
        assert len(result["recommendations"]) == 0

    def test_judge_one_failed(self):
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Task 1",
                    "assignee": WorkerId.W1,
                    "status": "completed",
                    "result": "Result 1",
                    "retry_count": 0,
                    "max_retries": 1,
                },
                {
                    "id": "T2",
                    "description": "Task 2",
                    "assignee": WorkerId.W2,
                    "status": "failed",
                    "result": None,
                    "retry_count": 2,
                    "max_retries": 1,
                },
                {
                    "id": "T3",
                    "description": "Task 3",
                    "assignee": WorkerId.W3,
                    "status": "completed",
                    "result": "Result 3",
                    "retry_count": 0,
                    "max_retries": 1,
                },
            ],
            "worker_results": {
                WorkerId.W1: "Result 1",
                WorkerId.W2: None,
                WorkerId.W3: "Result 3",
            },
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = judge_node(state)

        assert result["judge_score"] == 6
        assert "One worker failed" in result["judge_notes"]
        assert len(result["recommendations"]) == 2

    def test_judge_multiple_failed(self):
        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Task 1",
                    "assignee": WorkerId.W1,
                    "status": "failed",
                    "result": None,
                    "retry_count": 2,
                    "max_retries": 1,
                },
                {
                    "id": "T2",
                    "description": "Task 2",
                    "assignee": WorkerId.W2,
                    "status": "failed",
                    "result": None,
                    "retry_count": 2,
                    "max_retries": 1,
                },
                {
                    "id": "T3",
                    "description": "Task 3",
                    "assignee": WorkerId.W3,
                    "status": "completed",
                    "result": "Result 3",
                    "retry_count": 0,
                    "max_retries": 1,
                },
            ],
            "worker_results": {
                WorkerId.W1: None,
                WorkerId.W2: None,
                WorkerId.W3: "Result 3",
            },
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = judge_node(state)

        assert result["judge_score"] == 2
        assert "Multiple workers failed" in result["judge_notes"]


class TestSimulateWorker:
    def test_worker_1_returns_research_text(self):
        result = _simulate_worker(WorkerId.W1, "test topic")
        assert "Research on 'test topic'" in result
        assert "Key insight 1" in result

    def test_worker_3_returns_research_text(self):
        result = _simulate_worker(WorkerId.W3, "test topic")
        assert "Research on 'test topic'" in result

    def test_worker_2_raises_error(self):
        with pytest.raises(ValueError, match="simulated API error"):
            _simulate_worker(WorkerId.W2, "test topic")


class TestRunPipeline:
    def test_full_pipeline_execution(self):
        state = run_pipeline("test topic")

        assert state["topic"] == "test topic"
        assert state["stage"] == PipelineStage.COMPLETE
        assert state["judge_score"] is not None
        assert 1 <= state["judge_score"] <= 10
        assert len(state["planned_tasks"]) == 3
        assert "final_report" in state
        assert state["completed"] is False  # Not set to True in current implementation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
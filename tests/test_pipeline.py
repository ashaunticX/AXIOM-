"""Tests for the multi-agent research pipeline with REAL LLM calls (mocked)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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
    JudgeResult,
)


# ---------------------------------------------------------------------------
# Mock Anthropic client fixture
# ---------------------------------------------------------------------------


class SmartMockClient:
    """Mock client that responds based on prompt content keywords.

    Supports two modes:
    1. responses_by_prompt: dict with keys "planner", "worker_w1", "worker_w2", "worker_w3", "judge", "worker_generic"
    2. default_responses: list used as fallback by call order

    Also respects explicit return_value set on messages.create for simple tests.
    """
    def __init__(self, responses_by_prompt: Dict[str, Any] = None, default_responses: List[Any] = None):
        if responses_by_prompt is None:
            responses_by_prompt = {}
        if default_responses is None:
            default_responses = []

        self.responses_by_prompt = responses_by_prompt
        self.default_responses = default_responses
        self.call_count = 0
        self._explicit_return_set = False
        self._return_value = None

        # Create the mock structure
        self.messages = MagicMock()
        self.messages.create = MagicMock()
        self.messages.create.side_effect = self._side_effect

    def _side_effect(self, *args, **kwargs):
        # If test explicitly set return_value, use it
        if self._explicit_return_set:
            return self._return_value

        self.call_count += 1
        messages = kwargs.get("messages", [])
        if not messages:
            messages = args[0] if args else []

        prompt_text = ""
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                prompt_text = msg.get("content", "")
                break

        # Match based on prompt content
        if "research planner" in prompt_text.lower() or "break down" in prompt_text.lower():
            return self.responses_by_prompt.get("planner", self.default_responses[0] if len(self.default_responses) > 0 else MagicMock())
        elif "specialized research agent" in prompt_text.lower() or "worker" in prompt_text.lower():
            if "foundations" in prompt_text.lower() or "core" in prompt_text.lower() or "analyze" in prompt_text.lower():
                return self.responses_by_prompt.get("worker_w1", self.default_responses[1] if len(self.default_responses) > 1 else MagicMock())
            elif "trends" in prompt_text.lower() or "survey" in prompt_text.lower() or "breakthroughs" in prompt_text.lower():
                return self.responses_by_prompt.get("worker_w2", self.default_responses[2] if len(self.default_responses) > 2 else MagicMock())
            elif "applications" in prompt_text.lower() or "case studies" in prompt_text.lower() or "real-world" in prompt_text.lower():
                return self.responses_by_prompt.get("worker_w3", self.default_responses[3] if len(self.default_responses) > 3 else MagicMock())
            return self.responses_by_prompt.get("worker_generic", self.default_responses[1] if len(self.default_responses) > 1 else MagicMock())
        elif "expert research evaluator" in prompt_text.lower() or "assess the quality" in prompt_text.lower() or "evaluate" in prompt_text.lower():
            return self.responses_by_prompt.get("judge", self.default_responses[-1] if self.default_responses else MagicMock())

        # Fallback to default_responses by call order
        idx = min(self.call_count - 1, len(self.default_responses) - 1) if self.default_responses else 0
        return self.default_responses[idx] if self.default_responses else MagicMock()

    # Allow tests to explicitly set return_value
    @property
    def return_value(self):
        return self._return_value

    @return_value.setter
    def return_value(self, val):
        self._return_value = val
        self._explicit_return_set = True


def create_smart_mock_client(responses_by_prompt: Dict[str, Any] = None, default_responses: List[Any] = None):
    """Create a smart mock client instance."""
    return SmartMockClient(responses_by_prompt, default_responses)


@pytest.fixture
def mock_anthropic_client():
    """Create a mock Anthropic client with smart prompt-based responses."""
    with patch("pipeline.get_anthropic_client") as mock_get:
        # Default responses for basic tests
        default_planner = MagicMock()
        default_planner.content = [MagicMock(text='''[
            {"id": "T1", "description": "Analyze core foundations"},
            {"id": "T2", "description": "Survey recent breakthroughs"},
            {"id": "T3", "description": "Identify applications"}
        ]''')]

        default_worker = MagicMock()
        default_worker.content = [MagicMock(text="Research result: Key findings...")]

        default_judge = MagicMock()
        default_judge.content = [MagicMock(text='{"confidence_score": 8, "notes": "Good quality", "recommendations": ["Improve depth"]}')]

        mock_client = create_smart_mock_client({}, [default_planner, default_worker, default_worker, default_worker, default_judge])
        mock_get.return_value = mock_client

        # Also make the messages.create return_value work
        mock_client.messages.create.return_value = default_planner
        yield mock_client


@pytest.fixture
def mock_anthropic_response():
    """Create a mock response object for Anthropic API."""
    mock_resp = MagicMock()
    mock_resp.content = [MagicMock(text='{"confidence_score": 8, "notes": "Good quality", "recommendations": ["Improve depth"]}')]
    return mock_resp


# ---------------------------------------------------------------------------
# Test Planner Node (with mocked LLM)
# ---------------------------------------------------------------------------


class TestPlannerNode:
    @pytest.mark.asyncio
    async def test_planner_creates_three_tasks(self, mock_anthropic_client):
        """Test planner creates exactly 3 tasks with proper structure."""
        # Mock LLM response for planner
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='''[
            {"id": "T1", "description": "Analyze core foundations"},
            {"id": "T2", "description": "Survey recent breakthroughs"},
            {"id": "T3", "description": "Identify applications"}
        ]''')]
        mock_anthropic_client.messages.create.return_value = mock_response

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
        result = await planner_node(state)

        assert result["stage"] == PipelineStage.WORKERS
        assert len(result["planned_tasks"]) == 3
        assert result["planned_tasks"][0]["id"] == "T1"
        assert result["planned_tasks"][1]["id"] == "T2"
        assert result["planned_tasks"][2]["id"] == "T3"

    @pytest.mark.asyncio
    async def test_planner_task_structure(self, mock_anthropic_client):
        """Test planner task structure includes all required fields."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='''[
            {"id": "T1", "description": "Analyze quantum computing foundations"},
            {"id": "T2", "description": "Survey quantum computing breakthroughs"},
            {"id": "T3", "description": "Identify quantum computing applications"}
        ]''')]
        mock_anthropic_client.return_value = mock_response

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
        result = await planner_node(state)

        task = result["planned_tasks"][0]
        assert task["id"] == "T1"
        assert "quantum computing" in task["description"]
        assert task["assignee"] == WorkerId.W1
        assert task["status"] == "pending"
        assert task["retry_count"] == 0
        assert task["max_retries"] == 2  # From config.yaml default

    @pytest.mark.asyncio
    async def test_planner_fallback_on_llm_failure(self, mock_anthropic_client):
        """Test planner falls back gracefully when LLM call fails."""
        mock_anthropic_client.messages.create.side_effect = Exception("API Error")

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
        result = await planner_node(state)

        assert result["stage"] == PipelineStage.WORKERS
        assert len(result["planned_tasks"]) == 3
        assert "test topic" in result["planned_tasks"][0]["description"]


# ---------------------------------------------------------------------------
# Test Worker Node Factory (with mocked LLM + retry logic)
# ---------------------------------------------------------------------------


class TestWorkerNode:
    @pytest.mark.asyncio
    async def test_worker_succeeds_on_first_attempt(self, mock_anthropic_client):
        """Test worker succeeds and returns result on first attempt."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Research result: Key findings about the topic...")]
        mock_anthropic_client.messages.create.return_value = mock_response

        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Test task description",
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
        result = await worker_fn(state)

        assert WorkerId.W1 in result["worker_results"]
        assert result["worker_results"][WorkerId.W1] is not None
        assert "Research result" in result["worker_results"][WorkerId.W1]

    @pytest.mark.asyncio
    async def test_worker_retries_on_failure(self, mock_anthropic_client):
        """Test worker retries with exponential backoff on transient failures."""
        # First call fails, second succeeds
        mock_response_success = MagicMock()
        mock_response_success.content = [MagicMock(text="Success after retry")]

        mock_anthropic_client.messages.create.side_effect = [
            Exception("Transient network error"),
            mock_response_success,
        ]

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
        result = await worker_fn(state)

        # Should succeed on retry
        assert result["worker_results"][WorkerId.W1] == "Success after retry"
        assert mock_anthropic_client.messages.create.call_count == 2

    @pytest.mark.asyncio
    async def test_worker_permanent_failure_after_max_retries(self, mock_anthropic_client):
        """Test worker fails permanently after exhausting max retries."""
        mock_anthropic_client.messages.create.side_effect = Exception("Persistent error")

        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {
                    "id": "T1",
                    "description": "Test task",
                    "assignee": WorkerId.W1,
                    "status": "failed",
                    "result": None,
                    "retry_count": 3,  # Already exhausted retries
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
        result = await worker_fn(state)

        assert result["worker_results"][WorkerId.W1] is None


# ---------------------------------------------------------------------------
# Test Judge Node (with mocked LLM structured output)
# ---------------------------------------------------------------------------


class TestJudgeNode:
    @pytest.mark.asyncio
    async def test_judge_all_succeeded_with_llm(self, mock_anthropic_client):
        """Test judge evaluates all successful workers via LLM."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"confidence_score": 9, "notes": "Excellent coverage", "recommendations": []}')]
        mock_anthropic_client.return_value = mock_response

        state: PipelineState = {
            "topic": "test topic",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {"id": "T1", "description": "Task 1", "assignee": WorkerId.W1, "status": "completed", "result": "Result 1", "retry_count": 0, "max_retries": 1},
                {"id": "T2", "description": "Task 2", "assignee": WorkerId.W2, "status": "completed", "result": "Result 2", "retry_count": 0, "max_retries": 1},
                {"id": "T3", "description": "Task 3", "assignee": WorkerId.W3, "status": "completed", "result": "Result 3", "retry_count": 0, "max_retries": 1},
            ],
            "worker_results": {WorkerId.W1: "Result 1", WorkerId.W2: "Result 2", WorkerId.W3: "Result 3"},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = await judge_node(state)

        assert result["judge_score"] == 9
        assert "Excellent coverage" in result["judge_notes"]
        assert len(result["recommendations"]) == 0
        assert "final_report" in result

    @pytest.mark.asyncio
    async def test_judge_one_failed_with_llm(self, mock_anthropic_client):
        """Test judge evaluates partial success via LLM."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"confidence_score": 6, "notes": "Partial data", "recommendations": ["Retry W2"]}')]
        mock_anthropic_client.return_value = mock_response

        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {"id": "T1", "description": "Task 1", "assignee": WorkerId.W1, "status": "completed", "result": "Result 1", "retry_count": 0, "max_retries": 1},
                {"id": "T2", "description": "Task 2", "assignee": WorkerId.W2, "status": "failed", "result": None, "retry_count": 2, "max_retries": 1},
                {"id": "T3", "description": "Task 3", "assignee": WorkerId.W3, "status": "completed", "result": "Result 3", "retry_count": 0, "max_retries": 1},
            ],
            "worker_results": {WorkerId.W1: "Result 1", WorkerId.W2: None, WorkerId.W3: "Result 3"},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = await judge_node(state)

        assert result["judge_score"] == 6
        assert "Partial data" in result["judge_notes"]
        assert len(result["recommendations"]) == 1

    @pytest.mark.asyncio
    async def test_judge_fallback_on_llm_failure(self, mock_anthropic_client):
        """Test judge falls back to heuristic scoring when LLM fails."""
        mock_anthropic_client.messages.create.side_effect = Exception("LLM Error")

        state: PipelineState = {
            "topic": "test",
            "stage": PipelineStage.WORKERS,
            "planned_tasks": [
                {"id": "T1", "description": "Task 1", "assignee": WorkerId.W1, "status": "completed", "result": "Result 1", "retry_count": 0, "max_retries": 1},
                {"id": "T2", "description": "Task 2", "assignee": WorkerId.W2, "status": "failed", "result": None, "retry_count": 2, "max_retries": 1},
                {"id": "T3", "description": "Task 3", "assignee": WorkerId.W3, "status": "completed", "result": "Result 3", "retry_count": 0, "max_retries": 1},
            ],
            "worker_results": {WorkerId.W1: "Result 1", WorkerId.W2: None, WorkerId.W3: "Result 3"},
            "judge_score": None,
            "judge_notes": "",
            "final_report": "",
            "error": None,
            "completed": False,
        }
        result = await judge_node(state)

        # Fallback scoring: 1 failed = score 6
        assert result["judge_score"] == 6
        assert "One worker failed" in result["judge_notes"]


# ---------------------------------------------------------------------------
# Test JudgeResult Pydantic Model
# ---------------------------------------------------------------------------


class TestJudgeResult:
    def test_valid_judge_result(self):
        """Test JudgeResult accepts valid data."""
        result = JudgeResult(
            confidence_score=8,
            notes="Good quality",
            recommendations=["Improve X", "Add Y"],
        )
        assert result.confidence_score == 8
        assert len(result.recommendations) == 2

    def test_judge_result_score_bounds(self):
        """Test JudgeResult enforces score bounds 1-10."""
        with pytest.raises(ValueError):
            JudgeResult(confidence_score=0, notes="Test", recommendations=[])
        with pytest.raises(ValueError):
            JudgeResult(confidence_score=11, notes="Test", recommendations=[])

    def test_judge_result_defaults(self):
        """Test JudgeResult default values."""
        result = JudgeResult(confidence_score=5, notes="Test")
        assert result.recommendations == []


# ---------------------------------------------------------------------------
# Integration Test: Full Pipeline (mocked end-to-end)
# ---------------------------------------------------------------------------


class TestFullPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_mocked(self):
        """Test full pipeline execution with all LLM calls mocked."""
        planner_resp = MagicMock()
        planner_resp.content = [MagicMock(text='''[
            {"id": "T1", "description": "Analyze foundations"},
            {"id": "T2", "description": "Survey trends"},
            {"id": "T3", "description": "Find applications"}
        ]''')]

        worker_resp1 = MagicMock()
        worker_resp1.content = [MagicMock(text="W1: Detailed research on foundations...")]

        worker_resp2 = MagicMock()
        worker_resp2.content = [MagicMock(text="W2: Survey of recent trends...")]

        worker_resp3 = MagicMock()
        worker_resp3.content = [MagicMock(text="W3: Real-world applications...")]

        judge_resp = MagicMock()
        judge_resp.content = [MagicMock(text='{"confidence_score": 10, "notes": "All succeeded", "recommendations": []}')]

        with patch("pipeline.get_anthropic_client") as mock_get:
            mock_client = create_smart_mock_client({
                "planner": planner_resp,
                "worker_w1": worker_resp1,
                "worker_w2": worker_resp2,
                "worker_w3": worker_resp3,
                "judge": judge_resp,
            })
            mock_get.return_value = mock_client

            from pipeline import run_pipeline_async
            result = await run_pipeline_async("quantum computing")

        assert result["topic"] == "quantum computing"
        assert result["stage"] == PipelineStage.COMPLETE
        assert result["judge_score"] == 10
        assert result["completed"] is True
        assert len(result["planned_tasks"]) == 3
        assert "W1:" in result["final_report"]
        assert "W2:" in result["final_report"]
        assert "W3:" in result["final_report"]

    @pytest.mark.asyncio
    async def test_pipeline_with_one_worker_failure(self):
        """Test pipeline handles one worker failure gracefully."""
        # Override the fixture with custom responses
        planner_resp = MagicMock()
        planner_resp.content = [MagicMock(text='''[
            {"id": "T1", "description": "Analyze foundations"},
            {"id": "T2", "description": "Survey trends"},
            {"id": "T3", "description": "Find applications"}
        ]''')]

        worker_resp1 = MagicMock()
        worker_resp1.content = [MagicMock(text="W1: Detailed research...")]

        # W2 fails permanently - need 3 failures (initial + 2 retries = max_retries+1)
        worker_resp2_fail = Exception("API timeout")

        worker_resp3 = MagicMock()
        worker_resp3.content = [MagicMock(text="W3: Applications...")]

        judge_resp = MagicMock()
        judge_resp.content = [MagicMock(text='{"confidence_score": 6, "notes": "One failed", "recommendations": ["Retry W2"]}')]

        with patch("pipeline.get_anthropic_client") as mock_get:
            # Create a custom mock that tracks calls per worker for retries
            call_counts = {"worker_w2": 0}

            def side_effect(*args, **kwargs):
                messages = kwargs.get("messages", [])
                if not messages:
                    messages = args[0] if args else []

                prompt_text = ""
                for msg in messages:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        prompt_text = msg.get("content", "")
                        break

                if "research planner" in prompt_text.lower() or "break down" in prompt_text.lower():
                    return planner_resp
                elif "specialized research agent" in prompt_text.lower() or "worker" in prompt_text.lower():
                    if "foundations" in prompt_text.lower() or "core" in prompt_text.lower() or "analyze" in prompt_text.lower():
                        return worker_resp1
                    elif "trends" in prompt_text.lower() or "survey" in prompt_text.lower() or "breakthroughs" in prompt_text.lower():
                        call_counts["worker_w2"] += 1
                        # Return exception for all retry attempts (max_retries+1 = 3 times)
                        if call_counts["worker_w2"] <= 3:
                            raise worker_resp2_fail
                        raise worker_resp2_fail  # After retries exhausted
                    elif "applications" in prompt_text.lower() or "case studies" in prompt_text.lower() or "real-world" in prompt_text.lower():
                        return worker_resp3
                elif "expert research evaluator" in prompt_text.lower() or "assess the quality" in prompt_text.lower():
                    return judge_resp

                return MagicMock()

            mock_client = MagicMock()
            mock_client.messages.create.side_effect = side_effect
            mock_get.return_value = mock_client

            from pipeline import run_pipeline_async
            result = await run_pipeline_async("test topic")

        assert result["judge_score"] == 6
        assert result["stage"] == PipelineStage.COMPLETE
        # W2 should be None/failed
        assert result["worker_results"].get(WorkerId.W2) is None


# ---------------------------------------------------------------------------
# Configuration Tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_config_loads_worker_settings(self):
        """Test config loads max_retries for each worker."""
        from config import get_config
        config = get_config()

        assert config.max_retries >= 1
        assert len(config.workers) == 3
        for w in config.workers:
            assert w.max_retries >= 1
            assert w.id in ["W1", "W2", "W3"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
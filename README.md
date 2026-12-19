# Multi-Agent LangGraph Research Pipeline

A demonstration of LangGraph multi-agent orchestration for building a research report pipeline with planner, parallel workers, judge evaluation, and automatic retry logic.

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   PLANNER   │────▶│  WORKERS    │────▶│    JUDGE    │────▶│   OUTPUT    │
│             │     │  (parallel) │     │             │     │             │
│ Decomposes  │     │ W1: Success │     │ Evaluates   │     │ Synthesized │
│ topic into  │     │ W2: FAIL    │     │ Scores 1-10 │     │ Report      │
│ 3 sub-tasks │     │ W3: Success │     │ Recommends  │     │ + Dashboard │
└─────────────┘     └──────┬──────┘     └─────────────┘     └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   RETRY     │
                    │  (W2 gets   │
                    │  1 retry)   │
                    └─────────────┘
```

## Features

- **Planner Agent**: Decomposes any research topic into 3 structured sub-tasks
- **Parallel Workers**: 3 worker agents execute sub-tasks concurrently (simulated)
- **Simulated Failure**: Worker 2 intentionally fails to demonstrate error handling
- **Retry Logic**: Failed workers automatically retry up to configurable `max_retries`
- **Judge Agent**: Evaluates all outputs, assigns confidence score (1-10), provides recommendations
- **Terminal Dashboard**: Clean ASCII output showing full pipeline lifecycle
- **State Persistence**: Task state (retry count, status, results) flows through the pipeline

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline with any research topic
python src/pipeline.py "latest trends in quantum computing"
python src/pipeline.py "future of renewable energy storage"
python src/pipeline.py "AI agent architectures"
```

## Example Output

```
[PLANNER] Analyzing topic: latest trends in quantum computing
[PLANNER] Decomposed into 3 tasks:
  T1 (1): Analyze the core technical foundations of latest trends in quantum computing
  T2 (2): Survey recent breakthroughs and trends in latest trends in quantum computing
  T3 (3): Identify real-world applications and case studies of latest trends in quantum computing

============================================================
  STEP 2: PARALLEL WORKERS
============================================================

--- Running worker 1 (attempt 1) ---
[WORKER 1] Starting: Analyze the core technical foundations...
[WORKER 1] OK Completed

--- Running worker 2 (attempt 1) ---
[WORKER 2] Starting: Survey recent breakthroughs and trends...
[WORKER 2] FAIL (attempt 1): Worker 2 encountered a simulated API error / timeout

--- Running worker 3 (attempt 1) ---
[WORKER 3] Starting: Identify real-world applications...
[WORKER 3] OK Completed

--- Retrying worker 2 (attempt 2) ---
[WORKER 2] Starting: Survey recent breakthroughs and trends...
[WORKER 2] FAIL (attempt 2): Worker 2 encountered a simulated API error / timeout

[JUDGE] Evaluating all worker outputs...
[JUDGE] Score: 6/10
[JUDGE] Notes: One worker failed (WorkerId.W2), but two successful outputs were available...
[JUDGE] Recommendations: Re-run the failed worker's sub-task, Accept the partial report with a disclaimer

============================================================
  FINAL OUTPUT / SYNTHESIZED REPORT
============================================================
=== 1 ===
[1] Research on 'Analyze the core technical foundations...':
- Key insight 1: Mock breakthrough in architecture
- Key insight 2: Scaling improvements observed
- Key insight 3: Promising early adopters identified


=== 2 ===
[FAILED / MISSING]

=== 3 ===
[3] Research on 'Identify real-world applications...':
- Key insight 1: Mock breakthrough in architecture
- Key insight 2: Scaling improvements observed
- Key insight 3: Promising early adopters identified

============================================================
  PIPELINE SUMMARY
============================================================
  Topic: latest trends in quantum computing
  Judge Score: 6/10
  Judge Notes: One worker failed (WorkerId.W2), but two successful outputs were available...
  Workers completed: 2/3
  Note: One worker (W2) simulated failure – report is partial.
============================================================
```

## Configuration

Edit `config.yaml` to customize:

```yaml
pipeline:
  max_retries: 1          # Retry attempts per worker
  worker_timeout: 30      # Seconds before worker times out
  judge_threshold: 7      # Minimum score for "passing" report

workers:
  - id: "W1"
    name: "Foundations Analyst"
    retry_policy: "standard"
  - id: "W2"
    name: "Trends Surveyor"
    retry_policy: "aggressive"  # More retries for this role
  - id: "W3"
    name: "Applications Researcher"
    retry_policy: "standard"
```

## Project Structure

```
├── config.yaml          # Pipeline configuration
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── src/
│   ├── __init__.py
│   ├── pipeline.py     # Main pipeline implementation
│   ├── config.py       # Configuration loader
│   └── models.py       # Pydantic models for type safety
└── tests/
    └── test_pipeline.py
```

## Key Technical Concepts Demonstrated

1. **LangGraph StateGraph**: Multi-node workflow with shared state
2. **Typed State Management**: TypedDict for compile-time safety
3. **Error Handling**: Graceful degradation with partial results
4. **Retry Patterns**: Exponential backoff, max retries, state persistence
5. **Agent Orchestration**: Planner → Workers → Judge pattern
6. **Terminal UX**: Clean ASCII dashboard for CLI tools

## Extending the Pipeline

### Add a New Worker

```python
# In planner_node, add a 4th task
{
    "id": "T4",
    "description": "Analyze regulatory landscape of " + topic,
    "assignee": WorkerId.W4,  # Add to WorkerId enum
    "status": "pending",
    "result": None,
    "retry_count": 0,
    "max_retries": 1,
}
```

### Custom Failure Simulation

```python
def _simulate_worker(worker_id: WorkerId, task_description: str) -> str:
    if worker_id == WorkerId.W2:
        # Simulate intermittent failure (succeeds on retry)
        if random.random() < 0.7:  # 70% failure rate
            raise ValueError("Intermittent API error")
    return f"[{worker_id}] Research on '{task_description}': ..."
```

### Real LLM Integration

Replace `_simulate_worker` with actual LLM calls:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

def _simulate_worker(worker_id: WorkerId, task_description: str) -> str:
    prompt = f"Research and summarize: {task_description}"
    response = llm.invoke(prompt)
    return f"[{worker_id}] {response.content}"
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## License

MIT - Feel free to use as a template for your own multi-agent projects.
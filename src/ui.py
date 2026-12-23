"""FastAPI web UI for AXIOM Multi-Agent Research Pipeline.

Provides:
- Interactive topic input form
- Real-time pipeline execution with WebSocket updates
- Quality dashboard showing judge score, completion status, worker outputs
- Final report display with recommendations
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import (
    PipelineStage,
    WorkerId,
    run_pipeline_async,
)

app = FastAPI(title="AXIOM Multi-Agent Research Pipeline")

# Templates
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

# In-memory job store
jobs: Dict[str, Dict] = {}


class PipelineRequest(BaseModel):
    topic: str


class QualityMetrics(BaseModel):
    """Quality output measures for the generated report"""
    judge_score: Optional[int] = None
    workers_completed: int = 0
    workers_failed: List[str] = []
    total_workers: int = 3
    execution_time_seconds: float = 0.0
    word_count: int = 0
    judge_recommendations: List[str] = []


def calculate_quality_metrics(state: Dict, exec_time: float) -> QualityMetrics:
    """Calculate quality output measures from pipeline state."""
    planned_tasks = state.get("planned_tasks", [])
    worker_results = state.get("worker_results", {})
    judge_result = state.get("judge_result", {})

    completed = sum(1 for t in planned_tasks if t.get("status") == "completed")
    failed = [str(t["assignee"]) for t in planned_tasks if t.get("status") == "failed"]

    word_count = 0
    if judge_result and judge_result.get("final_report"):
        word_count = len(judge_result["final_report"].split())

    return QualityMetrics(
        judge_score=state.get("judge_score"),
        workers_completed=completed,
        workers_failed=failed,
        total_workers=3,
        execution_time_seconds=round(exec_time, 2),
        word_count=word_count,
        judge_recommendations=judge_result.get("recommendations", []),
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main UI page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/pipeline/run", response_class=HTMLResponse)
async def run_pipeline_endpoint(request: Request, topic: str = Form(...)):
    """Start pipeline execution and return job card for HTMX polling."""
    job_id = f"job_{int(time.time() * 1000)}"
    jobs[job_id] = {
        "job_id": job_id,
        "topic": topic,
        "status": "running",
        "created_at": time.time(),
        "state": None,
        "quality": None,
        "error": None,
    }

    # Run pipeline in background
    asyncio.create_task(run_pipeline_background(job_id, topic))

    return templates.TemplateResponse("partials/job_card.html", {"request": request, "job": jobs[job_id]})


async def run_pipeline_background(job_id: str, topic: str):
    """Run pipeline in background and update job store."""
    start_time = time.time()
    try:
        result = await run_pipeline_async(topic)
        exec_time = time.time() - start_time

        jobs[job_id]["status"] = "completed"
        jobs[job_id]["completed_at"] = time.time()
        jobs[job_id]["state"] = result
        jobs[job_id]["quality"] = calculate_quality_metrics(result, exec_time)
    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["completed_at"] = time.time()


@app.get("/api/job/{job_id}", response_class=HTMLResponse)
async def get_job(request: Request, job_id: str):
    """Get job status for HTMX polling."""
    job = jobs.get(job_id)
    if not job:
        return HTMLResponse("Job not found", status_code=404)
    return templates.TemplateResponse("partials/job_card.html", {"request": request, "job": job})


@app.get("/api/job/{job_id}/report", response_class=HTMLResponse)
async def get_report(request: Request, job_id: str):
    """Get final report."""
    job = jobs.get(job_id)
    if not job or not job.get("state"):
        return HTMLResponse("Report not ready", status_code=404)

    judge_result = job["state"].get("judge_result", {})
    report = judge_result.get("final_report", "No report generated")

    return templates.TemplateResponse("partials/report.html", {
        "request": request,
        "job": job,
        "report": report
    })


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    api_key_set = "ANTHROPIC_API_KEY" in os.environ
    return {
        "status": "healthy" if api_key_set else "degraded",
        "anthropic_api_key": "configured" if api_key_set else "missing"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
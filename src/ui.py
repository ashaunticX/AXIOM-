#!/usr/bin/env python3
"""
Web UI for Axiom - Multi-Agent Research Pipeline
FastAPI + HTMX for clean, recruiter-friendly demo
"""

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import asyncio
import time
from datetime import datetime

from src.pipeline import run_pipeline
from src.models import PipelineState, Task, JudgeResult
from src.config import load_config

app = FastAPI(title="Axiom - Multi-Agent Research Pipeline")
templates = Jinja2Templates(directory="templates")

# In-memory job store (for demo)
jobs = {}

class QualityMetrics(BaseModel):
    """Quality output measures for the generated report"""
    confidence_score: int  # 1-10 from Judge
    sections_completed: int
    sections_failed: int
    total_retries: int
    execution_time_seconds: float
    word_count: int
    sources_cited: int
    judge_recommendations: list[str]

class JobStatus(BaseModel):
    job_id: str
    topic: str
    status: str  # pending, running, completed, failed
    created_at: str
    completed_at: Optional[str] = None
    state: Optional[PipelineState] = None
    quality: Optional[QualityMetrics] = None
    error: Optional[str] = None

def calculate_quality_metrics(state: PipelineState, exec_time: float) -> QualityMetrics:
    """Calculate quality output measures from pipeline state"""
    tasks = state.get("planned_tasks", [])
    worker_results = state.get("worker_results", {})
    judge_result = state.get("judge_result")

    completed = sum(1 for t in tasks if worker_results.get(t["id"], {}).get("status") == "completed")
    failed = sum(1 for t in tasks if worker_results.get(t["id"], {}).get("status") == "failed")
    total_retries = sum(t.get("retry_count", 0) for t in tasks)

    word_count = 0
    sources_cited = 0
    if judge_result and judge_result.get("final_report"):
        word_count = len(judge_result["final_report"].split())
        # Count citations like [1], [2], etc.
        import re
        sources_cited = len(re.findall(r'\[\d+\]', judge_result["final_report"]))

    return QualityMetrics(
        confidence_score=judge_result.get("confidence_score", 0) if judge_result else 0,
        sections_completed=completed,
        sections_failed=failed,
        total_retries=total_retries,
        execution_time_seconds=round(exec_time, 2),
        word_count=word_count,
        sources_cited=sources_cited,
        judge_recommendations=judge_result.get("recommendations", []) if judge_result else []
    )

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/research", response_class=HTMLResponse)
async def start_research(request: Request, topic: str = Form(...)):
    job_id = f"job_{int(time.time() * 1000)}"
    jobs[job_id] = JobStatus(
        job_id=job_id,
        topic=topic,
        status="running",
        created_at=datetime.now().isoformat()
    )

    # Run pipeline in background
    asyncio.create_task(run_pipeline_async(job_id, topic))

    return templates.TemplateResponse("partials/job_card.html", {"request": request, "job": jobs[job_id]})

async def run_pipeline_async(job_id: str, topic: str):
    start_time = time.time()
    try:
        state = run_pipeline(topic)
        exec_time = time.time() - start_time

        jobs[job_id].status = "completed"
        jobs[job_id].completed_at = datetime.now().isoformat()
        jobs[job_id].state = state
        jobs[job_id].quality = calculate_quality_metrics(state, exec_time)
    except Exception as e:
        jobs[job_id].status = "failed"
        jobs[job_id].error = str(e)
        jobs[job_id].completed_at = datetime.now().isoformat()

@app.get("/api/job/{job_id}", response_class=HTMLResponse)
async def get_job(request: Request, job_id: str):
    job = jobs.get(job_id)
    if not job:
        return HTMLResponse("Job not found", status_code=404)
    return templates.TemplateResponse("partials/job_card.html", {"request": request, "job": job})

@app.get("/api/job/{job_id}/report", response_class=HTMLResponse)
async def get_report(request: Request, job_id: str):
    job = jobs.get(job_id)
    if not job or not job.state:
        return HTMLResponse("Report not ready", status_code=404)

    judge_result = job.state.get("judge_result", {})
    report = judge_result.get("final_report", "No report generated")

    return templates.TemplateResponse("partials/report.html", {
        "request": request,
        "job": job,
        "report": report
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
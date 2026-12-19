"""Configuration loader for the pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class WorkerConfig:
    """Configuration for a single worker."""
    def __init__(
        self,
        id: str,
        name: str,
        description: str,
        retry_policy: str = "standard",
        max_retries: int = 1,
    ):
        self.id = id
        self.name = name
        self.description = description
        self.retry_policy = retry_policy
        self.max_retries = max_retries


class PipelineConfig:
    """Main pipeline configuration."""
    def __init__(
        self,
        max_retries: int = 1,
        worker_timeout: int = 30,
        judge_threshold: int = 7,
        workers: Optional[List[WorkerConfig]] = None,
    ):
        self.max_retries = max_retries
        self.worker_timeout = worker_timeout
        self.judge_threshold = judge_threshold
        self.workers = workers or []


def load_config(config_path: Optional[str] = None) -> PipelineConfig:
    """Load configuration from YAML file."""
    if config_path is None:
        # Default to config.yaml in project root
        project_root = Path(__file__).parent.parent
        config_path = str(project_root / "config.yaml")

    path = Path(config_path)
    if not path.exists():
        # Return default config if file doesn't exist
        return PipelineConfig()

    with open(path, "r") as f:
        data: Dict[str, Any] = yaml.safe_load(f) or {}

    pipeline_data = data.get("pipeline", {})
    workers_data = data.get("workers", [])

    workers = [
        WorkerConfig(
            id=w.get("id", f"W{i+1}"),
            name=w.get("name", f"Worker {i+1}"),
            description=w.get("description", ""),
            retry_policy=w.get("retry_policy", "standard"),
            max_retries=w.get("max_retries", pipeline_data.get("max_retries", 1)),
        )
        for i, w in enumerate(workers_data)
    ]

    return PipelineConfig(
        max_retries=pipeline_data.get("max_retries", 1),
        worker_timeout=pipeline_data.get("worker_timeout", 30),
        judge_threshold=pipeline_data.get("judge_threshold", 7),
        workers=workers,
    )


# Global config instance
_config: Optional[PipelineConfig] = None


def get_config() -> PipelineConfig:
    """Get the global config instance (lazy loaded)."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
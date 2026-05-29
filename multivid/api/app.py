"""
MultiVID FastAPI application.

Provides:
  - POST  /api/v1/analyze          — submit video for analysis
  - GET   /api/v1/jobs/{job_id}    — poll job status
  - WS    /ws/stream/{session_id}  — real-time result stream
  - GET   /api/v1/health           — health/readiness probe
  - GET   /metrics                 — Prometheus metrics
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from typing import AsyncGenerator, Optional

import torch
from fastapi import (BackgroundTasks, Depends, FastAPI, HTTPException,
                     WebSocket, WebSocketDisconnect, status)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, validator
from starlette.responses import Response

from multivid.config import load_config
from multivid.inference.engine import VideoIntelligenceEngine
from multivid.inference.streamer import StreamProcessor
from multivid.streaming.redis_publisher import RedisPublisher

logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

REQUEST_COUNT   = Counter("multivid_requests_total", "Total API requests", ["endpoint", "status"])
LATENCY_HIST    = Histogram("multivid_inference_latency_seconds", "Inference latency",
                            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0])
ACTIVE_STREAMS  = Gauge("multivid_active_streams", "Active WebSocket streams")
QUEUE_DEPTH     = Gauge("multivid_job_queue_depth", "Number of queued jobs")

# ── Application state ─────────────────────────────────────────────────────────

class AppState:
    engine: Optional[VideoIntelligenceEngine] = None
    redis: Optional[RedisPublisher] = None
    jobs: dict[str, dict] = {}


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config("configs/default.yaml")
    logger.info("Loading MultiVID engine...")
    app_state.engine = VideoIntelligenceEngine(cfg)
    app_state.redis  = RedisPublisher(cfg["redis"])
    logger.info("Engine ready. Device: %s", app_state.engine.device)
    yield
    # Shutdown
    if app_state.engine:
        app_state.engine.shutdown()
    logger.info("Engine shutdown complete.")


app = FastAPI(
    title="MultiVID API",
    description="Real-time multimodal video intelligence service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────────────────────────────

class TaskType(str, Enum):
    detection         = "detection"
    action_recognition = "action_recognition"
    audio_analysis    = "audio_analysis"
    summarize         = "summarize"


class AnalyzeConfig(BaseModel):
    detection_threshold: float = Field(0.45, ge=0.0, le=1.0)
    action_window_seconds: float = Field(3.0, ge=0.5, le=30.0)
    max_objects: int = Field(50, ge=1, le=200)
    output_stride: int = Field(4, ge=1, le=32)
    include_embeddings: bool = False


class AnalyzeRequest(BaseModel):
    source: str = Field(..., description="Video URL, RTSP stream, or base64 file")
    tasks: list[TaskType] = Field(default_factory=lambda: [TaskType.detection, TaskType.action_recognition])
    config: AnalyzeConfig = Field(default_factory=AnalyzeConfig)
    callback_url: Optional[str] = None

    @validator("tasks")
    def tasks_nonempty(cls, v):
        if not v:
            raise ValueError("At least one task required")
        return list(set(v))


class JobStatus(str, Enum):
    queued     = "queued"
    processing = "processing"
    done       = "done"
    failed     = "failed"


class AnalyzeResponse(BaseModel):
    job_id: str
    status: JobStatus
    stream_url: str
    estimated_latency_ms: int


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: float
    result_url: Optional[str] = None
    error: Optional[str] = None
    created_at: float
    updated_at: float


# ── Dependency: engine must be loaded ────────────────────────────────────────

def get_engine() -> VideoIntelligenceEngine:
    if app_state.engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return app_state.engine


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post(
    "/api/v1/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analysis"],
)
async def analyze(
    req: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    engine: VideoIntelligenceEngine = Depends(get_engine),
):
    """
    Submit a video source for asynchronous analysis.
    Results are streamed via WebSocket as they become available.
    """
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    now = time.time()

    app_state.jobs[job_id] = {
        "status":     JobStatus.queued,
        "progress":   0.0,
        "created_at": now,
        "updated_at": now,
        "request":    req.dict(),
        "results":    [],
    }
    QUEUE_DEPTH.inc()

    background_tasks.add_task(_run_analysis, job_id, req, engine)
    REQUEST_COUNT.labels(endpoint="/analyze", status="202").inc()

    host = "localhost:8000"  # resolved from request in production
    return AnalyzeResponse(
        job_id=job_id,
        status=JobStatus.queued,
        stream_url=f"ws://{host}/ws/stream/{job_id}",
        estimated_latency_ms=_estimate_latency(req),
    )


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse, tags=["Analysis"])
async def get_job(job_id: str):
    if job_id not in app_state.jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = app_state.jobs[job_id]
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        created_at=job["created_at"],
        updated_at=job["updated_at"],
        error=job.get("error"),
    )


@app.websocket("/ws/stream/{job_id}")
async def stream_results(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint that pushes frame-level results in real-time.
    Client receives JSON messages as analysis progresses.
    """
    await websocket.accept()
    ACTIVE_STREAMS.inc()

    try:
        if job_id not in app_state.jobs:
            await websocket.send_json({"error": "job_not_found"})
            return

        # Stream results from Redis as they arrive
        async for result in app_state.redis.subscribe(job_id):
            await websocket.send_text(json.dumps(result))
            if result.get("status") in ("done", "failed"):
                break

        await websocket.close()

    except WebSocketDisconnect:
        logger.debug("WebSocket disconnected for job %s", job_id)
    finally:
        ACTIVE_STREAMS.dec()


@app.get("/api/v1/health", tags=["System"])
async def health():
    """Kubernetes readiness + liveness probe."""
    gpu_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    engine_ok = app_state.engine is not None
    return {
        "status":    "healthy" if (engine_ok) else "degraded",
        "engine":    engine_ok,
        "gpu":       gpu_ok,
        "gpu_count": torch.cuda.device_count(),
        "gpu_mem_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if gpu_ok else 0,
        "active_streams": int(ACTIVE_STREAMS._value.get()),
        "queued_jobs":    int(QUEUE_DEPTH._value.get()),
    }


@app.get("/metrics", tags=["System"], include_in_schema=False)
async def prometheus_metrics():
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type="text/plain")


# ── Background task ───────────────────────────────────────────────────────────

async def _run_analysis(
    job_id: str,
    req: AnalyzeRequest,
    engine: VideoIntelligenceEngine,
):
    """Run analysis in background and publish results to Redis."""
    job = app_state.jobs[job_id]
    job["status"] = JobStatus.processing
    job["updated_at"] = time.time()
    QUEUE_DEPTH.dec()

    try:
        with LATENCY_HIST.time():
            async for frame_result in engine.process_stream_async(
                source=req.source,
                tasks=[t.value for t in req.tasks],
                config=req.config.dict(),
            ):
                job["results"].append(frame_result)
                job["progress"] = frame_result.get("progress", 0.0)
                job["updated_at"] = time.time()
                await app_state.redis.publish(job_id, frame_result)

        job["status"] = JobStatus.done
        job["progress"] = 1.0
        await app_state.redis.publish(job_id, {"status": "done", "job_id": job_id})
        REQUEST_COUNT.labels(endpoint="analysis", status="200").inc()

    except Exception as exc:
        logger.exception("Analysis failed for job %s", job_id)
        job["status"] = JobStatus.failed
        job["error"]  = str(exc)
        await app_state.redis.publish(job_id, {"status": "failed", "error": str(exc)})
        REQUEST_COUNT.labels(endpoint="analysis", status="500").inc()


def _estimate_latency(req: AnalyzeRequest) -> int:
    base = 45  # ms per frame
    task_overhead = {
        "detection": 10,
        "action_recognition": 20,
        "audio_analysis": 15,
        "summarize": 30,
    }
    overhead = sum(task_overhead.get(t, 0) for t in req.tasks)
    return base + overhead

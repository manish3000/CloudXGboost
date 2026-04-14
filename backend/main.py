"""
main.py — FastAPI application entry point.
Provides REST endpoints and WebSocket for the Cloud Autoscaling Dashboard.
"""

import asyncio
import json
import os
from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.simulation import CloudSimulation, SimConfig, MetricSnapshot

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(title="Cloud Autoscaling Simulation API")

# Serve frontend static files
app.mount("/dashboard", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


@app.get("/")
async def root():
    return RedirectResponse(url="/dashboard/")

# CORS for frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global simulation state
_sim: Optional[CloudSimulation] = None
_sim_task: Optional[asyncio.Task] = None
_ws_clients: list[WebSocket] = []
_current_config = SimConfig()


# ---------- Pydantic models for requests ----------

class ConfigUpdate(BaseModel):
    speed_multiplier: Optional[float] = None
    initial_instances: Optional[int] = None
    min_instances: Optional[int] = None
    max_instances: Optional[int] = None
    spike_percentile: Optional[float] = None
    # Rule updates
    rule_name: Optional[str] = None
    rule_threshold: Optional[float] = None
    rule_scale_amount: Optional[int] = None


# ---------- Helpers ----------

async def _broadcast(snapshot: MetricSnapshot):
    """Send a metric snapshot to all connected WebSocket clients."""
    data = {
        "sim_hour": snapshot.sim_hour,
        "timestamp": snapshot.timestamp,
        "avg_cpu": snapshot.avg_cpu,
        "actual_failure_rate": snapshot.actual_failure_rate,
        "predicted_failure_rate": snapshot.predicted_failure_rate,
        "instance_count": snapshot.instance_count,
        "model_suggested": snapshot.model_suggested_instances,
        "rule_suggested": snapshot.rule_suggested_instances,
        "scaling_event": snapshot.scaling_event,
    }
    msg = json.dumps(data)
    dead = []
    for ws in _ws_clients:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.remove(ws)


# ---------- REST Endpoints ----------

@app.get("/api/config")
async def get_config():
    global _sim, _current_config
    rules = _sim.rule_engine.get_rules_config() if _sim else []
    return {
        "speed_multiplier": _current_config.speed_multiplier,
        "initial_instances": _current_config.initial_instances,
        "min_instances": _current_config.min_instances,
        "max_instances": _current_config.max_instances,
        "spike_percentile": _current_config.spike_percentile,
        "rules": rules,
    }


@app.post("/api/config")
async def update_config(cfg: ConfigUpdate):
    global _current_config, _sim
    if cfg.speed_multiplier is not None:
        _current_config.speed_multiplier = cfg.speed_multiplier
        if _sim:
            _sim.config.speed_multiplier = cfg.speed_multiplier
    if cfg.initial_instances is not None:
        _current_config.initial_instances = cfg.initial_instances
    if cfg.min_instances is not None:
        _current_config.min_instances = cfg.min_instances
        if _sim:
            _sim.config.min_instances = cfg.min_instances
    if cfg.max_instances is not None:
        _current_config.max_instances = cfg.max_instances
        if _sim:
            _sim.config.max_instances = cfg.max_instances
    if cfg.spike_percentile is not None:
        _current_config.spike_percentile = cfg.spike_percentile
    # Update a rule
    if cfg.rule_name and _sim:
        _sim.rule_engine.update_rule(cfg.rule_name, cfg.rule_threshold, cfg.rule_scale_amount)

    return {"status": "ok"}


@app.post("/api/simulation/start")
async def start_simulation():
    global _sim, _sim_task
    # Stop existing
    if _sim and _sim.running:
        _sim.stop()
        if _sim_task:
            _sim_task.cancel()
            try:
                await _sim_task
            except (asyncio.CancelledError, Exception):
                pass

    _sim = CloudSimulation(config=SimConfig(
        initial_instances=_current_config.initial_instances,
        min_instances=_current_config.min_instances,
        max_instances=_current_config.max_instances,
        speed_multiplier=_current_config.speed_multiplier,
        spike_percentile=_current_config.spike_percentile,
    ), on_tick=_broadcast)

    _sim_task = asyncio.create_task(_sim.run())
    return {"status": "started"}


@app.post("/api/simulation/stop")
async def stop_simulation():
    global _sim, _sim_task
    if _sim:
        _sim.stop()
    return {"status": "stopped"}


@app.get("/api/simulation/status")
async def simulation_status():
    global _sim
    if _sim:
        return _sim.get_status()
    return {"running": False, "total_hours": 0, "completed_hours": 0}


@app.get("/api/simulation/history")
async def simulation_history():
    global _sim
    if _sim:
        return _sim.get_history()
    return []


# ---------- WebSocket ----------

@app.websocket("/ws/simulation")
async def websocket_simulation(ws: WebSocket):
    await ws.accept()
    _ws_clients.append(ws)
    try:
        while True:
            # Keep connection alive; client can also send commands
            data = await ws.receive_text()
            # Could handle client messages here (e.g. speed changes)
    except WebSocketDisconnect:
        pass
    finally:
        if ws in _ws_clients:
            _ws_clients.remove(ws)

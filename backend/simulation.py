"""
simulation.py — simPy discrete-event simulation engine.
Replays hourly workload data, runs XGBoost predictions and rule evaluations,
and makes autoscaling decisions at each time step.
"""

import simpy
import time
import asyncio
from typing import Callable, Optional
from dataclasses import dataclass, field

from backend.data_loader import get_workload_timeseries, FEATURE_COLS, TARGET_COL
from backend.model import XGBoostPredictor
from backend.rules import RuleEngine


@dataclass
class SimConfig:
    initial_instances: int = 5
    min_instances: int = 1
    max_instances: int = 20
    speed_multiplier: float = 10.0  # simulation speed (ticks per second)
    spike_percentile: float = 90.0


@dataclass
class MetricSnapshot:
    sim_hour: int = 0
    timestamp: str = ""
    avg_cpu: float = 0.0
    actual_failure_rate: float = 0.0
    predicted_failure_rate: float = 0.0
    instance_count: int = 0
    model_suggested_instances: int = 0
    rule_suggested_instances: int = 0
    scaling_event: Optional[dict] = None


class CloudSimulation:
    """
    Discrete-event simulation of a cloud autoscaling system.
    Each step = 1 simulated hour of workload.
    """

    def __init__(self, config: SimConfig = None, on_tick: Callable = None):
        self.config = config or SimConfig()
        self.on_tick = on_tick  # async callback(MetricSnapshot) called each sim-hour

        # Load workload data
        self.workload = get_workload_timeseries()
        self.total_hours = len(self.workload)

        # Load model
        self.predictor = XGBoostPredictor(spike_percentile=self.config.spike_percentile)
        if TARGET_COL in self.workload.columns:
            self.predictor.calibrate(self.workload[TARGET_COL].values)

        # Rule engine
        self.rule_engine = RuleEngine()

        # State
        self.current_instances = self.config.initial_instances
        self.history: list[MetricSnapshot] = []
        self.running = False
        self._stop_requested = False

    async def run(self):
        """Run the simulation asynchronously, emitting ticks."""
        self.running = True
        self._stop_requested = False
        self.history.clear()
        self.current_instances = self.config.initial_instances

        for hour in range(self.total_hours):
            if self._stop_requested:
                break

            snapshot = self._simulate_hour(hour)
            self.history.append(snapshot)

            if self.on_tick:
                await self.on_tick(snapshot)

            # Pace the simulation
            delay = 1.0 / max(self.config.speed_multiplier, 0.1)
            await asyncio.sleep(delay)

        self.running = False

    def stop(self):
        self._stop_requested = True

    def _simulate_hour(self, hour: int) -> MetricSnapshot:
        row = self.workload.iloc[hour % self.total_hours]

        # Build feature vector for model
        features = {fc: float(row.get(fc, 0.0)) for fc in FEATURE_COLS}
        actual_fr = float(row.get(TARGET_COL, 0.0))
        avg_cpu = float(row.get("avg_cpu_mean", 0.0))

        # Model prediction
        predicted_fr = self.predictor.predict(features)
        model_suggest = self.predictor.suggest_instances(
            self.current_instances, predicted_fr,
            self.config.min_instances, self.config.max_instances,
        )

        # Rule evaluation
        metrics_for_rules = {
            "avg_cpu_mean": avg_cpu,
            "failure_rate": actual_fr,
            "predicted_failure_rate": predicted_fr,
        }
        rule_result = self.rule_engine.evaluate(
            metrics_for_rules, self.current_instances,
            self.config.min_instances, self.config.max_instances,
        )

        # Decision: rule engine overrides model if an emergency rule triggers
        scaling_event = None
        new_instances = self.current_instances

        if rule_result.action == "emergency_scale_up":
            new_instances = min(self.current_instances + rule_result.scale_amount, self.config.max_instances)
            scaling_event = {
                "hour": hour,
                "source": "rule_engine",
                "action": rule_result.action,
                "rule_name": rule_result.triggered_rule,
                "details": rule_result.details,
                "from_instances": self.current_instances,
                "to_instances": new_instances,
            }
        elif model_suggest != self.current_instances:
            new_instances = model_suggest
            action_type = "scale_up" if model_suggest > self.current_instances else "scale_down"
            scaling_event = {
                "hour": hour,
                "source": "model",
                "action": action_type,
                "details": f"Model predicted FR={predicted_fr:.4f} (threshold={self.predictor.spike_threshold:.4f})",
                "from_instances": self.current_instances,
                "to_instances": new_instances,
            }
        elif rule_result.action in ("scale_up", "scale_down"):
            new_instances = self.current_instances + rule_result.scale_amount
            new_instances = max(self.config.min_instances, min(new_instances, self.config.max_instances))
            scaling_event = {
                "hour": hour,
                "source": "rule_engine",
                "action": rule_result.action,
                "rule_name": rule_result.triggered_rule,
                "details": rule_result.details,
                "from_instances": self.current_instances,
                "to_instances": new_instances,
            }

        rule_suggest = self.current_instances + rule_result.scale_amount if rule_result.action else self.current_instances

        self.current_instances = new_instances

        timestamp = ""
        if "datetime" in row.index:
            timestamp = str(row["datetime"])
        else:
            timestamp = f"Hour {hour}"

        return MetricSnapshot(
            sim_hour=hour,
            timestamp=timestamp,
            avg_cpu=round(avg_cpu, 4),
            actual_failure_rate=round(actual_fr, 4),
            predicted_failure_rate=round(predicted_fr, 4),
            instance_count=new_instances,
            model_suggested_instances=model_suggest,
            rule_suggested_instances=max(self.config.min_instances, min(rule_suggest, self.config.max_instances)),
            scaling_event=scaling_event,
        )

    def get_status(self) -> dict:
        last = self.history[-1] if self.history else None
        return {
            "running": self.running,
            "total_hours": self.total_hours,
            "completed_hours": len(self.history),
            "current_instances": self.current_instances,
            "current_cpu": last.avg_cpu if last else 0.0,
            "current_failure_rate": last.actual_failure_rate if last else 0.0,
            "total_scaling_events": sum(1 for s in self.history if s.scaling_event),
        }

    def get_history(self) -> list[dict]:
        results = []
        for s in self.history:
            results.append({
                "sim_hour": s.sim_hour,
                "timestamp": s.timestamp,
                "avg_cpu": s.avg_cpu,
                "actual_failure_rate": s.actual_failure_rate,
                "predicted_failure_rate": s.predicted_failure_rate,
                "instance_count": s.instance_count,
                "model_suggested": s.model_suggested_instances,
                "rule_suggested": s.rule_suggested_instances,
                "scaling_event": s.scaling_event,
            })
        return results

"""
rules.py — Condition-based rule engine for autoscaling decisions.
Complements (and can override) the ML model.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ScalingRule:
    """A single scaling rule."""
    name: str
    metric: str          # key in the metrics dict (e.g. "avg_cpu_mean")
    operator: str        # "gt" | "lt" | "gte" | "lte"
    threshold: float
    action: str          # "scale_up" | "scale_down" | "emergency_scale_up"
    priority: int = 0    # higher = evaluated first
    scale_amount: int = 1

    def evaluate(self, metrics: dict) -> bool:
        value = metrics.get(self.metric)
        if value is None:
            return False
        if self.operator == "gt":
            return value > self.threshold
        elif self.operator == "lt":
            return value < self.threshold
        elif self.operator == "gte":
            return value >= self.threshold
        elif self.operator == "lte":
            return value <= self.threshold
        return False


@dataclass
class RuleEngineResult:
    triggered_rule: Optional[str] = None
    action: Optional[str] = None
    scale_amount: int = 0
    details: str = ""


class RuleEngine:
    """Evaluates a set of rules in priority order."""

    def __init__(self):
        self.rules: list[ScalingRule] = []
        self._init_default_rules()

    def _init_default_rules(self):
        """Load sensible default rules."""
        self.rules = [
            # Emergency: failure rate very high → force scale up by 2
            ScalingRule(
                name="emergency_failure_rate",
                metric="failure_rate",
                operator="gt",
                threshold=0.25,
                action="emergency_scale_up",
                priority=100,
                scale_amount=2,
            ),
            # High CPU → scale up
            ScalingRule(
                name="high_cpu",
                metric="avg_cpu_mean",
                operator="gt",
                threshold=0.75,
                action="scale_up",
                priority=50,
                scale_amount=1,
            ),
            # Low CPU → scale down
            ScalingRule(
                name="low_cpu",
                metric="avg_cpu_mean",
                operator="lt",
                threshold=0.25,
                action="scale_down",
                priority=10,
                scale_amount=1,
            ),
        ]

    def evaluate(
        self, metrics: dict, current_instances: int, min_instances: int = 1, max_instances: int = 20
    ) -> RuleEngineResult:
        """
        Evaluate all rules (sorted by priority desc).
        Returns the first matching rule's result.
        """
        sorted_rules = sorted(self.rules, key=lambda r: r.priority, reverse=True)
        for rule in sorted_rules:
            if rule.evaluate(metrics):
                new_count = current_instances
                if rule.action in ("scale_up", "emergency_scale_up"):
                    new_count = min(current_instances + rule.scale_amount, max_instances)
                elif rule.action == "scale_down":
                    new_count = max(current_instances - rule.scale_amount, min_instances)

                return RuleEngineResult(
                    triggered_rule=rule.name,
                    action=rule.action,
                    scale_amount=new_count - current_instances,
                    details=f"Rule '{rule.name}': {rule.metric} {rule.operator} {rule.threshold} → {rule.action} (Δ{new_count - current_instances})",
                )

        return RuleEngineResult(details="No rules triggered")

    def get_rules_config(self) -> list[dict]:
        return [
            {
                "name": r.name,
                "metric": r.metric,
                "operator": r.operator,
                "threshold": r.threshold,
                "action": r.action,
                "priority": r.priority,
                "scale_amount": r.scale_amount,
            }
            for r in self.rules
        ]

    def update_rule(self, name: str, threshold: float = None, scale_amount: int = None):
        for r in self.rules:
            if r.name == name:
                if threshold is not None:
                    r.threshold = threshold
                if scale_amount is not None:
                    r.scale_amount = scale_amount
                return True
        return False

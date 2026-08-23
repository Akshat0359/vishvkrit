from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    id: str
    passed: bool
    message: str
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "passed": self.passed,
            "message": self.message,
            "description": self.description,
            "evidence": self.evidence,
        }


@dataclass
class Report:
    task_dir: Path
    task_id: str
    detected_type: str
    policy: str
    checks: list[CheckResult] = field(default_factory=list)

    def add(
        self,
        check_id: str,
        passed: bool,
        message: str,
        description: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        self.checks.append(
            CheckResult(
                id=check_id,
                passed=passed,
                message=message,
                description=description or message,
                evidence=evidence or {},
            )
        )

    @property
    def has_failures(self) -> bool:
        return any(not c.passed for c in self.checks)

    def summary(self) -> dict[str, int]:
        passed = sum(1 for c in self.checks if c.passed)
        failed = len(self.checks) - passed
        return {"passed": passed, "failed": failed, "total": len(self.checks)}

    def to_json(self) -> dict[str, Any]:
        return {
            "task_dir": str(self.task_dir),
            "task_id": self.task_id,
            "detected_type": self.detected_type,
            "policy": self.policy,
            "summary": self.summary(),
            "checks": [c.to_json() for c in self.checks],
        }

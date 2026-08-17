"""Deterministic optimizer-step scheduling for optional training auxiliaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping


AUXILIARY_SCHEDULE_SCHEMA_VERSION = 1
SAPIENS2_IDENTITY_INTERVAL = 10
SAPIENS2_IDENTITY_PRIORITY = 10
SAPIENS2_DENSE_PRIORITY = 20


@dataclass(frozen=True, slots=True)
class PeriodicAuxiliary:
    """Immutable cadence and ordering metadata for an auxiliary loss."""

    name: str
    every_n_steps: int
    priority: int
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if isinstance(self.every_n_steps, bool) or not isinstance(self.every_n_steps, int) or self.every_n_steps <= 0:
            raise ValueError("every_n_steps must be a positive integer")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")

    def is_due(self, global_step: int) -> bool:
        return self.enabled and global_step > 0 and global_step % self.every_n_steps == 0


class AuxiliarySchedule:
    """Dispatch periodic auxiliaries once per completed optimizer step."""

    def __init__(self, tasks: Iterable[PeriodicAuxiliary]) -> None:
        self._tasks = tuple(tasks)
        names = [task.name for task in self._tasks]
        if len(names) != len(set(names)):
            raise ValueError("auxiliary task names must be unique")
        self._last_optimizer_step = -1

    @property
    def last_optimizer_step(self) -> int:
        return self._last_optimizer_step

    def due(
        self,
        global_step: int,
        *,
        optimizer_step_completed: bool,
    ) -> tuple[PeriodicAuxiliary, ...]:
        if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
            raise ValueError("global_step must be a non-negative integer")
        if not optimizer_step_completed or global_step <= self._last_optimizer_step:
            return ()

        self._last_optimizer_step = global_step
        indexed_tasks = enumerate(self._tasks)
        ordered = sorted(indexed_tasks, key=lambda item: (item[1].priority, item[0]))
        return tuple(task for _, task in ordered if task.is_due(global_step))

    def state_dict(self) -> dict:
        return {
            "schema_version": AUXILIARY_SCHEDULE_SCHEMA_VERSION,
            "last_optimizer_step": self._last_optimizer_step,
            "tasks": [asdict(task) for task in self._tasks],
        }

    def load_state_dict(self, state: Mapping) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("auxiliary schedule state must be a mapping")
        if state.get("schema_version") != AUXILIARY_SCHEDULE_SCHEMA_VERSION:
            raise ValueError("unsupported auxiliary schedule schema version")

        expected_tasks = [asdict(task) for task in self._tasks]
        if state.get("tasks") != expected_tasks:
            raise ValueError("auxiliary task configuration differs from checkpoint state")

        last_optimizer_step = state.get("last_optimizer_step")
        if (
            isinstance(last_optimizer_step, bool)
            or not isinstance(last_optimizer_step, int)
            or last_optimizer_step < -1
        ):
            raise ValueError("last_optimizer_step must be an integer greater than or equal to -1")
        self._last_optimizer_step = last_optimizer_step

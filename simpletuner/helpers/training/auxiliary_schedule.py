"""Deterministic optimizer-step scheduling for optional training auxiliaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping


AUXILIARY_SCHEDULE_SCHEMA_VERSION = 2
SAPIENS2_IDENTITY_INTERVAL = 10
SAPIENS2_DENSE_INTERVAL = 8
SAPIENS2_IDENTITY_PRIORITY = 10
SAPIENS2_DENSE_PRIORITY = 20


@dataclass(frozen=True, slots=True)
class PeriodicAuxiliary:
    """Immutable cadence and ordering metadata for an auxiliary loss."""

    name: str
    every_n_steps: int
    priority: int
    enabled: bool = True
    variants: tuple[str, ...] = ()
    start_step: int = 0
    end_step: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if isinstance(self.every_n_steps, bool) or not isinstance(self.every_n_steps, int) or self.every_n_steps <= 0:
            raise ValueError("every_n_steps must be a positive integer")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("priority must be an integer")
        variants = tuple(self.variants)
        if any(not isinstance(variant, str) or not variant.strip() for variant in variants):
            raise ValueError("variants must contain only non-empty strings")
        if len(variants) != len(set(variants)):
            raise ValueError("variants must be unique")
        object.__setattr__(self, "variants", variants)
        if (
            isinstance(self.start_step, bool)
            or not isinstance(self.start_step, int)
            or self.start_step < 0
            or isinstance(self.end_step, bool)
            or not isinstance(self.end_step, int)
            or self.end_step < 0
            or (self.end_step and self.end_step < self.start_step)
        ):
            raise ValueError("start_step and end_step must define a valid non-negative window")

    def is_due(self, global_step: int) -> bool:
        within_window = global_step >= self.start_step and (self.end_step == 0 or global_step <= self.end_step)
        return self.enabled and within_window and global_step > 0 and global_step % self.every_n_steps == 0


@dataclass(frozen=True, slots=True)
class AuxiliaryEvent:
    """One queued periodic event, including its stable rotation selection."""

    name: str
    due_step: int
    priority: int
    sequence: int
    variant: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("auxiliary event name must be a non-empty string")
        if isinstance(self.due_step, bool) or not isinstance(self.due_step, int) or self.due_step < 1:
            raise ValueError("auxiliary event due_step must be a positive integer")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("auxiliary event priority must be an integer")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("auxiliary event sequence must be a non-negative integer")
        if self.variant is not None and (not isinstance(self.variant, str) or not self.variant.strip()):
            raise ValueError("auxiliary event variant must be a non-empty string or None")


class AuxiliarySchedule:
    """Dispatch periodic auxiliaries once per completed optimizer step."""

    def __init__(
        self,
        tasks: Iterable[PeriodicAuxiliary],
        *,
        max_events_per_step: int | None = None,
    ) -> None:
        self._tasks = tuple(tasks)
        names = [task.name for task in self._tasks]
        if len(names) != len(set(names)):
            raise ValueError("auxiliary task names must be unique")
        if max_events_per_step is not None and (
            isinstance(max_events_per_step, bool)
            or not isinstance(max_events_per_step, int)
            or max_events_per_step <= 0
        ):
            raise ValueError("max_events_per_step must be a positive integer or None")
        self.max_events_per_step = max_events_per_step
        self._tasks_by_name = {task.name: task for task in self._tasks}
        self._last_optimizer_step = -1
        self._pending: list[AuxiliaryEvent] = []
        self._next_sequence = 0
        self._rotation_indices = {task.name: 0 for task in self._tasks}

    @property
    def last_optimizer_step(self) -> int:
        return self._last_optimizer_step

    @property
    def pending_events(self) -> tuple[AuxiliaryEvent, ...]:
        return tuple(sorted(self._pending, key=self._event_sort_key))

    @staticmethod
    def _event_sort_key(event: AuxiliaryEvent) -> tuple[int, int, int]:
        return event.due_step, event.priority, event.sequence

    def _enqueue_due_events(self, first_step: int, last_step: int) -> None:
        indexed_tasks = tuple(enumerate(self._tasks))
        ordered = sorted(indexed_tasks, key=lambda item: (item[1].priority, item[0]))
        for due_step in range(max(1, first_step), last_step + 1):
            for _, task in ordered:
                if not task.is_due(due_step):
                    continue
                rotation_index = self._rotation_indices[task.name]
                variant = task.variants[rotation_index % len(task.variants)] if task.variants else None
                if task.variants:
                    self._rotation_indices[task.name] = rotation_index + 1
                self._pending.append(
                    AuxiliaryEvent(
                        name=task.name,
                        due_step=due_step,
                        priority=task.priority,
                        sequence=self._next_sequence,
                        variant=variant,
                    )
                )
                self._next_sequence += 1

    def due_events(
        self,
        global_step: int,
        *,
        optimizer_step_completed: bool,
    ) -> tuple[AuxiliaryEvent, ...]:
        if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
            raise ValueError("global_step must be a non-negative integer")
        if not optimizer_step_completed or global_step <= self._last_optimizer_step:
            return ()

        self._enqueue_due_events(global_step, global_step)
        self._last_optimizer_step = global_step
        self._pending.sort(key=self._event_sort_key)
        count = len(self._pending) if self.max_events_per_step is None else self.max_events_per_step
        emitted = tuple(self._pending[:count])
        del self._pending[:count]
        return emitted

    def due(
        self,
        global_step: int,
        *,
        optimizer_step_completed: bool,
    ) -> tuple[PeriodicAuxiliary, ...]:
        return tuple(
            self._tasks_by_name[event.name]
            for event in self.due_events(
                global_step,
                optimizer_step_completed=optimizer_step_completed,
            )
        )

    @staticmethod
    def _task_payload(task: PeriodicAuxiliary) -> dict:
        return {
            "name": task.name,
            "every_n_steps": task.every_n_steps,
            "priority": task.priority,
            "enabled": task.enabled,
            "variants": list(task.variants),
            "start_step": task.start_step,
            "end_step": task.end_step,
        }

    def state_dict(self) -> dict:
        return {
            "schema_version": AUXILIARY_SCHEDULE_SCHEMA_VERSION,
            "last_optimizer_step": self._last_optimizer_step,
            "tasks": [self._task_payload(task) for task in self._tasks],
            "max_events_per_step": self.max_events_per_step,
            "pending_events": [asdict(event) for event in self.pending_events],
            "next_sequence": self._next_sequence,
            "rotation_indices": dict(self._rotation_indices),
        }

    def load_state_dict(self, state: Mapping) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("auxiliary schedule state must be a mapping")
        schema_version = state.get("schema_version")
        if schema_version not in {1, AUXILIARY_SCHEDULE_SCHEMA_VERSION}:
            raise ValueError("unsupported auxiliary schedule schema version")

        expected_tasks = [self._task_payload(task) for task in self._tasks]
        stored_tasks = state.get("tasks")
        if schema_version == 1 and isinstance(stored_tasks, list):
            stored_tasks = [
                dict(
                    task,
                    variants=list(task.get("variants", ())),
                    start_step=task.get("start_step", 0),
                    end_step=task.get("end_step", 0),
                )
                for task in stored_tasks
            ]
        if stored_tasks != expected_tasks:
            raise ValueError("auxiliary task configuration differs from checkpoint state")

        last_optimizer_step = state.get("last_optimizer_step")
        if (
            isinstance(last_optimizer_step, bool)
            or not isinstance(last_optimizer_step, int)
            or last_optimizer_step < -1
        ):
            raise ValueError("last_optimizer_step must be an integer greater than or equal to -1")

        if schema_version == 1:
            if self.max_events_per_step is not None or any(task.variants for task in self._tasks):
                raise ValueError("legacy auxiliary schedule state is incompatible with a queued rotating schedule")
            self._last_optimizer_step = last_optimizer_step
            self._pending = []
            self._next_sequence = 0
            self._rotation_indices = {task.name: 0 for task in self._tasks}
            return

        if state.get("max_events_per_step") != self.max_events_per_step:
            raise ValueError("auxiliary event dispatch limit differs from checkpoint state")
        next_sequence = state.get("next_sequence")
        if isinstance(next_sequence, bool) or not isinstance(next_sequence, int) or next_sequence < 0:
            raise ValueError("next_sequence must be a non-negative integer")
        rotation_indices = state.get("rotation_indices")
        if not isinstance(rotation_indices, Mapping) or set(rotation_indices) != set(self._rotation_indices):
            raise ValueError("auxiliary rotation state does not match configured tasks")
        for name, index in rotation_indices.items():
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(f"rotation index for {name} must be a non-negative integer")

        pending_payloads = state.get("pending_events")
        if not isinstance(pending_payloads, list):
            raise ValueError("pending_events must be a list")
        pending = []
        for payload in pending_payloads:
            if not isinstance(payload, Mapping):
                raise ValueError("pending auxiliary events must be mappings")
            try:
                event = AuxiliaryEvent(**payload)
            except (TypeError, ValueError) as exc:
                raise ValueError("pending auxiliary event has invalid fields") from exc
            task = self._tasks_by_name.get(event.name)
            if task is None or event.priority != task.priority:
                raise ValueError("pending auxiliary event does not match configured tasks")
            if bool(task.variants) != (event.variant is not None) or (
                event.variant is not None and event.variant not in task.variants
            ):
                raise ValueError("pending auxiliary event has an unknown rotation variant")
            if event.due_step < 1 or event.due_step > last_optimizer_step:
                raise ValueError("pending auxiliary event has an invalid due step")
            if event.sequence < 0 or event.sequence >= next_sequence:
                raise ValueError("pending auxiliary event has an invalid sequence")
            pending.append(event)
        if len({event.sequence for event in pending}) != len(pending):
            raise ValueError("pending auxiliary event sequences must be unique")

        self._last_optimizer_step = last_optimizer_step
        self._pending = sorted(pending, key=self._event_sort_key)
        self._next_sequence = next_sequence
        self._rotation_indices = dict(rotation_indices)

import json
import unittest

from simpletuner.helpers.training.auxiliary_schedule import (
    SAPIENS2_DENSE_PRIORITY,
    SAPIENS2_DENSE_INTERVAL,
    SAPIENS2_IDENTITY_INTERVAL,
    SAPIENS2_IDENTITY_PRIORITY,
    AuxiliarySchedule,
    PeriodicAuxiliary,
)


class PeriodicAuxiliaryTests(unittest.TestCase):
    def test_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "name"):
            PeriodicAuxiliary(name="", every_n_steps=10, priority=0)
        with self.assertRaisesRegex(ValueError, "every_n_steps"):
            PeriodicAuxiliary(name="identity", every_n_steps=0, priority=0)

    def test_identity_defaults_to_ten_steps_and_precedes_dense(self):
        self.assertEqual(10, SAPIENS2_IDENTITY_INTERVAL)
        self.assertEqual(8, SAPIENS2_DENSE_INTERVAL)
        self.assertLess(SAPIENS2_IDENTITY_PRIORITY, SAPIENS2_DENSE_PRIORITY)

    def test_due_uses_optimizer_steps_not_microsteps(self):
        identity = PeriodicAuxiliary(name="identity", every_n_steps=10, priority=0)
        schedule = AuxiliarySchedule([identity])

        self.assertEqual((), schedule.due(global_step=10, optimizer_step_completed=False))
        self.assertEqual((identity,), schedule.due(global_step=10, optimizer_step_completed=True))
        self.assertEqual((), schedule.due(global_step=10, optimizer_step_completed=True))

    def test_disabled_tasks_are_never_due(self):
        disabled = PeriodicAuxiliary(name="identity", every_n_steps=10, priority=0, enabled=False)
        schedule = AuxiliarySchedule([disabled])

        self.assertEqual((), schedule.due(global_step=10, optimizer_step_completed=True))

    def test_due_tasks_use_stable_priority_order(self):
        dense = PeriodicAuxiliary(name="dense", every_n_steps=10, priority=20)
        identity = PeriodicAuxiliary(name="identity", every_n_steps=10, priority=10)
        same_priority_first = PeriodicAuxiliary(name="first", every_n_steps=10, priority=30)
        same_priority_second = PeriodicAuxiliary(name="second", every_n_steps=10, priority=30)
        schedule = AuxiliarySchedule([dense, same_priority_first, identity, same_priority_second])

        self.assertEqual(
            (identity, dense, same_priority_first, same_priority_second),
            schedule.due(global_step=10, optimizer_step_completed=True),
        )

    def test_state_round_trip_resumes_from_last_optimizer_step(self):
        identity = PeriodicAuxiliary(name="identity", every_n_steps=10, priority=10)
        original = AuxiliarySchedule([identity])
        self.assertEqual((identity,), original.due(global_step=20, optimizer_step_completed=True))

        resumed = AuxiliarySchedule([identity])
        resumed.load_state_dict(original.state_dict())

        self.assertEqual((), resumed.due(global_step=20, optimizer_step_completed=True))
        self.assertEqual((identity,), resumed.due(global_step=30, optimizer_step_completed=True))

    def test_loading_state_rejects_changed_task_contract(self):
        original = AuxiliarySchedule([PeriodicAuxiliary("identity", 10, 10)])
        state = original.state_dict()
        changed = AuxiliarySchedule([PeriodicAuxiliary("identity", 20, 10)])

        with self.assertRaisesRegex(ValueError, "task configuration"):
            changed.load_state_dict(state)

    def test_identity_only_schedule_loads_schema_one_checkpoint(self):
        identity = PeriodicAuxiliary("identity", 10, 10)
        schedule = AuxiliarySchedule([identity])
        schedule.load_state_dict(
            {
                "schema_version": 1,
                "last_optimizer_step": 10,
                "tasks": [
                    {
                        "name": "identity",
                        "every_n_steps": 10,
                        "priority": 10,
                        "enabled": True,
                    }
                ],
            }
        )

        self.assertEqual((identity,), schedule.due(20, optimizer_step_completed=True))


class CollisionSafeAuxiliaryScheduleTests(unittest.TestCase):
    dense_tasks = ("pose", "seg", "normal", "pointmap", "matting")

    def _schedule(self):
        return AuxiliarySchedule(
            [
                PeriodicAuxiliary(
                    "sapiens2_identity",
                    SAPIENS2_IDENTITY_INTERVAL,
                    SAPIENS2_IDENTITY_PRIORITY,
                ),
                PeriodicAuxiliary(
                    "sapiens2_dense",
                    SAPIENS2_DENSE_INTERVAL,
                    SAPIENS2_DENSE_PRIORITY,
                    variants=self.dense_tasks,
                ),
            ],
            max_events_per_step=1,
        )

    def test_dense_rotates_every_eight_steps_for_at_least_120_steps(self):
        schedule = self._schedule()
        dense_events = []
        for step in range(1, 122):
            for event in schedule.due_events(step, optimizer_step_completed=True):
                if event.name == "sapiens2_dense":
                    dense_events.append((step, event.due_step, event.variant))

        self.assertEqual(15, len(dense_events))
        self.assertEqual(self.dense_tasks * 3, tuple(event[2] for event in dense_events))
        for task in self.dense_tasks:
            due_steps = [event[1] for event in dense_events if event[2] == task]
            self.assertEqual([40, 40], [right - left for left, right in zip(due_steps, due_steps[1:])])

    def test_identity_collision_defers_dense_without_drop_or_duplicate(self):
        schedule = self._schedule()
        emitted = {}
        for step in range(1, 42):
            emitted[step] = schedule.due_events(step, optimizer_step_completed=True)

        self.assertEqual(("sapiens2_identity",), tuple(event.name for event in emitted[40]))
        self.assertEqual(40, emitted[40][0].due_step)
        self.assertEqual(("sapiens2_dense",), tuple(event.name for event in emitted[41]))
        self.assertEqual("matting", emitted[41][0].variant)
        self.assertEqual(40, emitted[41][0].due_step)
        self.assertEqual((), schedule.pending_events)

    def test_resume_immediately_before_and_after_collision_is_exact(self):
        before = self._schedule()
        for step in range(1, 40):
            before.due_events(step, optimizer_step_completed=True)
        resumed_before = self._schedule()
        resumed_before.load_state_dict(json.loads(json.dumps(before.state_dict())))

        event = resumed_before.due_events(40, optimizer_step_completed=True)
        self.assertEqual("sapiens2_identity", event[0].name)
        self.assertEqual("matting", resumed_before.pending_events[0].variant)

        resumed_after = self._schedule()
        resumed_after.load_state_dict(json.loads(json.dumps(resumed_before.state_dict())))
        event = resumed_after.due_events(41, optimizer_step_completed=True)
        self.assertEqual(("sapiens2_dense", "matting", 40), (event[0].name, event[0].variant, event[0].due_step))
        self.assertEqual((), resumed_after.due_events(41, optimizer_step_completed=True))

    def test_microsteps_and_skipped_optimizer_steps_do_not_advance_rotation(self):
        schedule = self._schedule()
        self.assertEqual((), schedule.due_events(8, optimizer_step_completed=False))
        first = schedule.due_events(8, optimizer_step_completed=True)
        self.assertEqual("pose", first[0].variant)
        self.assertEqual((), schedule.due_events(16, optimizer_step_completed=False))
        second = schedule.due_events(16, optimizer_step_completed=True)
        self.assertEqual("seg", second[0].variant)

    def test_identical_rank_inputs_produce_identical_events_and_state(self):
        rank_zero = self._schedule()
        rank_one = self._schedule()
        for step in range(1, 121):
            zero_events = rank_zero.due_events(step, optimizer_step_completed=True)
            one_events = rank_one.due_events(step, optimizer_step_completed=True)
            self.assertEqual(zero_events, one_events)
            self.assertEqual(rank_zero.state_dict(), rank_one.state_dict())


if __name__ == "__main__":
    unittest.main()

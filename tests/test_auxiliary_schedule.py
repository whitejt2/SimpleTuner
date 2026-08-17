import unittest

from simpletuner.helpers.training.auxiliary_schedule import (
    SAPIENS2_DENSE_PRIORITY,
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


if __name__ == "__main__":
    unittest.main()

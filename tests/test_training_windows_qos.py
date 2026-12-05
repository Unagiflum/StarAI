import unittest
from unittest import mock

from src.training import windows_qos


class WindowsTrainingQosTests(unittest.TestCase):
    def tearDown(self):
        windows_qos._process_qos_users = 0
        windows_qos._thread_qos_state.users = 0

    @mock.patch("src.training.windows_qos.ctypes.WinDLL", create=True)
    @mock.patch("src.training.windows_qos.sys.platform", "win32")
    def test_process_high_qos_disables_execution_speed_throttling(self, win_dll):
        kernel32 = win_dll.return_value
        kernel32.GetCurrentProcess.return_value = 123
        kernel32.SetProcessInformation.return_value = 1

        changed = windows_qos.request_current_process_high_qos()

        self.assertTrue(changed)
        args = kernel32.SetProcessInformation.call_args.args
        self.assertEqual(args[0], 123)
        self.assertEqual(args[1], windows_qos._PROCESS_POWER_THROTTLING)
        state = args[2]._obj
        self.assertEqual(state.Version, 1)
        self.assertEqual(
            state.ControlMask,
            windows_qos._POWER_THROTTLING_EXECUTION_SPEED,
        )
        self.assertEqual(state.StateMask, 0)
        self.assertEqual(args[3], 12)

    @mock.patch("src.training.windows_qos.ctypes.WinDLL", create=True)
    @mock.patch("src.training.windows_qos.sys.platform", "win32")
    def test_thread_high_qos_disables_execution_speed_throttling(self, win_dll):
        kernel32 = win_dll.return_value
        kernel32.GetCurrentThread.return_value = 456
        kernel32.SetThreadInformation.return_value = 1

        changed = windows_qos.request_current_thread_high_qos()

        self.assertTrue(changed)
        args = kernel32.SetThreadInformation.call_args.args
        self.assertEqual(args[0], 456)
        self.assertEqual(args[1], windows_qos._THREAD_POWER_THROTTLING)
        state = args[2]._obj
        self.assertEqual(state.Version, 1)
        self.assertEqual(
            state.ControlMask,
            windows_qos._POWER_THROTTLING_EXECUTION_SPEED,
        )
        self.assertEqual(state.StateMask, 0)
        self.assertEqual(args[3], 12)

    @mock.patch("src.training.windows_qos.ctypes.WinDLL", create=True)
    @mock.patch("src.training.windows_qos.sys.platform", "win32")
    def test_below_normal_priority_sets_the_process_priority_class(self, win_dll):
        kernel32 = win_dll.return_value
        kernel32.GetCurrentProcess.return_value = 123
        kernel32.SetPriorityClass.return_value = 1

        changed = windows_qos.request_current_process_below_normal_priority()

        self.assertTrue(changed)
        kernel32.SetPriorityClass.assert_called_once_with(123, 0x00004000)

    @mock.patch("src.training.windows_qos.sys.platform", "linux")
    def test_non_windows_requests_are_noops(self):
        self.assertFalse(windows_qos.request_current_process_high_qos())
        self.assertFalse(windows_qos.request_current_thread_high_qos())
        self.assertFalse(windows_qos.request_current_process_below_normal_priority())

    def test_arena_workers_run_below_normal_at_high_qos(self):
        from src.training.baseline import arena

        with (
            mock.patch.object(arena, "request_current_process_below_normal_priority") as lower,
            mock.patch.object(arena, "request_current_process_high_qos") as high_qos,
            mock.patch.object(arena, "apply_arena_settings") as settings,
        ):
            arena._worker_init(5)

        lower.assert_called_once_with()
        high_qos.assert_called_once_with()
        settings.assert_called_once_with(5)

    def test_nested_training_runs_share_and_restore_process_policy(self):
        with (
            mock.patch.object(
                windows_qos,
                "request_current_process_high_qos",
                return_value=True,
            ) as request_process,
            mock.patch.object(
                windows_qos,
                "request_current_thread_high_qos",
                return_value=True,
            ) as request_thread,
            mock.patch.object(
                windows_qos,
                "_restore_current_process_qos",
                return_value=True,
            ) as restore_process,
            mock.patch.object(
                windows_qos,
                "_restore_current_thread_qos",
                return_value=True,
            ) as restore_thread,
        ):
            with windows_qos.training_high_qos():
                with windows_qos.training_high_qos():
                    self.assertEqual(windows_qos._process_qos_users, 2)
                self.assertEqual(windows_qos._process_qos_users, 1)

        request_process.assert_called_once_with()
        request_thread.assert_called_once_with()
        restore_thread.assert_called_once_with()
        restore_process.assert_called_once_with()
        self.assertEqual(windows_qos._process_qos_users, 0)

    def test_failed_process_request_does_not_suppress_training_error(self):
        with (
            mock.patch.object(
                windows_qos,
                "request_current_process_high_qos",
                return_value=False,
            ),
            mock.patch.object(
                windows_qos,
                "request_current_thread_high_qos",
                return_value=False,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                with windows_qos.training_high_qos():
                    raise RuntimeError("training failed")


if __name__ == "__main__":
    unittest.main()

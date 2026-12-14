import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.tk_app import TkImageBrowser, VideoConcurrency, VideoExtractEngine, VideoExtractTask


class VideoTaskTests(unittest.TestCase):
    @patch("src.tk_app.DPI_SCALE", 1)
    def test_layout_reflows_and_closes_deleted_gap(self):
        app = TkImageBrowser.__new__(TkImageBrowser)
        app.video_tasks = [Mock(task_id=i) for i in range(6)]
        app.video_summary_var = Mock()
        app.video_tasks_inner = Mock()
        app.video_tasks_container = Mock()
        for width, columns in ((1360, 3), (1100, 2), (650, 1)):
            app.video_tasks_container.winfo_width.return_value = width
            app._check_layout_mode()
            for index, task in enumerate(app.video_tasks):
                task.frame.grid_configure.assert_called_with(row=index // columns, column=index % columns)
        app.video_tasks.pop(1)
        app._check_layout_mode()
        app.video_tasks[1].frame.grid_configure.assert_called_with(row=1, column=0)

    @patch("os.cpu_count", return_value=20)
    def test_adapt_to_pressure_and_recover(self, _cpu):
        budget = VideoConcurrency()
        for _ in range(12):
            budget.adjust(20, 8)
        self.assertEqual(budget.limit, 6)
        budget.fast = True
        for _ in range(12):
            budget.adjust(20, 8)
        self.assertEqual(budget.limit, 10)
        budget.adjust(98, 8)
        self.assertEqual(budget.limit, 5)
        budget.adjust(40, 0.5)
        self.assertEqual(budget.limit, 2)
        budget.adjust(20, 8)
        self.assertEqual(budget.limit, 3)

    def test_tasks_share_slots_and_can_cancel_while_waiting(self):
        budget = VideoConcurrency()
        budget.limit = 1
        budget.next_sample = float("inf")
        stop = threading.Event()
        first = VideoExtractEngine()
        second = VideoExtractEngine(is_stopped_func=stop.is_set)
        self.assertTrue(budget.acquire(first, 1))
        result = []
        waiting = threading.Event()
        second.is_paused_func = lambda: bool(waiting.set())
        thread = threading.Thread(target=lambda: result.append(budget.acquire(second, 2)), daemon=True)
        thread.start()
        self.assertTrue(waiting.wait(2))
        stop.set()
        thread.join(2)
        self.assertEqual(result, [False])
        budget.release(1)
        stop.clear()
        self.assertTrue(budget.acquire(second, 3))
        budget.release(3)
        self.assertFalse(budget.active or budget.waiting)

    def test_scan_nested_files_and_stop(self):
        task = VideoExtractTask.__new__(VideoExtractTask)
        task._stop_event = threading.Event()
        task._is_paused = False
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / "子目录"
            nested.mkdir()
            video = nested / "video.MP4"
            video.touch()
            (root / "frame.png").touch()
            found = []
            task._scan_videos(root, found, threading.Event())
            self.assertEqual(found, [video])
            task._stop_event.set()
            self.assertEqual(task._scan_videos(root, found, threading.Event()), 0)
            self.assertEqual(found, [video])

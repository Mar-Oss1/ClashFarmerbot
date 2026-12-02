"""
tests/test_auto_capture_villages.py
Pruebas unitarias ligeras para los ajustes de recolección rápida en tools/auto_capture_villages.py.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from tools.auto_capture_villages import AutoCaptureRunner


class TestAutoCaptureVillages(unittest.TestCase):
    def _build_runner(self, output_dir: str, skip_army_check: bool = False, skip_ocr: bool = False):
        with patch("tools.auto_capture_villages.Device") as mock_dev_cls, \
             patch("tools.auto_capture_villages.Vision") as mock_vis_cls, \
             patch("tools.auto_capture_villages.ProcessManager"), \
             patch("tools.auto_capture_villages.ArmyChecker"), \
             patch("tools.auto_capture_villages.ResourceReader"):
            mock_dev = mock_dev_cls.return_value
            mock_dev.width = 2400
            mock_dev.height = 1080
            mock_dev.screenshot.return_value = np.zeros((120, 200, 3), dtype=np.uint8)

            mock_vis = mock_vis_cls.return_value
            mock_vis.find_template.return_value = None
            mock_vis.find_any.return_value = None
            mock_vis.wait_for_template.return_value = None

            runner = AutoCaptureRunner(
                serial="dummy",
                output_dir=output_dir,
                skip_army_check=skip_army_check,
                skip_ocr=skip_ocr,
            )
            return runner

    def test_event_attack_button_supported_and_skip_army_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self._build_runner(tmpdir, skip_army_check=True)
            runner.proc_mgr.ensure_game_ready.return_value = True
            runner.verify_army_ready = MagicMock()
            runner.vision.find_any.side_effect = [
                None,  # confirm_attack_btn inicial
                ("assets/buttons/attack_btn_event.png", 195, 945),  # attack_btn_event
                ("assets/buttons/confirm_attack_btn.png", 1200, 778),  # confirm_attack_btn tras find_match
            ]
            runner.vision.wait_for_template.side_effect = [
                (1820, 780),  # find_match_btn
                (2051, 782),  # next_btn
            ]

            ok = runner.enter_matchmaking()
            self.assertTrue(ok)
            runner.verify_army_ready.assert_not_called()
            runner.device.tap.assert_any_call(195, 945)

    def test_skip_ocr_saves_minimal_metadata_without_calling_reader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self._build_runner(tmpdir, skip_ocr=True)
            ok = runner.capture_current_village(1, "20261130_164500")
            self.assertTrue(ok)
            runner.reader.read_enemy_loot.assert_not_called()

            meta_path = Path(tmpdir) / "auto_20261130_164500_0001.json"
            self.assertTrue(meta_path.is_file())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["loot"], {})
            self.assertEqual(meta["index"], 1)
            self.assertFalse(meta["troops_deployed"])


if __name__ == "__main__":
    unittest.main()

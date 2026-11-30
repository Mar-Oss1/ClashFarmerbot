"""
tests/test_dated_captures.py
Pruebas unitarias ligeras para verificar que las capturas de auditoría y diagnóstico
de ataque se organizan en subdirectorios por fecha YYYY-MM-DD sin dejar archivos sueltos.
"""
import datetime
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from attack.deployment_strategy import DeploymentStrategy
from core.vision import build_dated_capture_path, get_dated_capture_dir
from vision.wall_raycast import draw_wall_raycast_debug


class TestDatedCaptures(unittest.TestCase):
    def test_get_dated_capture_dir_and_path_create_yyyy_mm_dd_subdir(self):
        today = datetime.date.today().strftime("%Y-%m-%d")
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "logs" / "yolo"
            out_path = Path(build_dated_capture_path("quota_attack_debug.png", base_dir=base))

            self.assertEqual(out_path.parent, base / today)
            self.assertTrue(out_path.parent.is_dir())
            self.assertRegex(out_path.parent.name, r"^\d{4}-\d{2}-\d{2}$")
            # No debe haber archivos sueltos en el directorio base
            loose_files = [p for p in base.iterdir() if p.is_file()]
            self.assertEqual(loose_files, [])

            # Sesión opcional dentro de la carpeta de fecha
            session_dir = get_dated_capture_dir(base_dir=base, session_dir="atk_001")
            self.assertEqual(session_dir, base / today / "atk_001")
            self.assertTrue(session_dir.is_dir())

    def test_deployment_strategy_saves_captures_in_dated_subdir_without_loose_files(self):
        today = datetime.date.today().strftime("%Y-%m-%d")
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_dev = MagicMock()
            mock_dev.width = 2400
            mock_dev.height = 1080
            mock_dev.screenshot.return_value = np.zeros((120, 200, 3), dtype=np.uint8)
            strat = DeploymentStrategy(mock_dev, MagicMock(), MagicMock())

            with patch("core.vision.PROJECT_ROOT", tmpdir):
                yolo_path = strat._save_yolo_attack_debug(
                    np.zeros((120, 200, 3), dtype=np.uint8),
                    detections=[],
                    jump_targets=[],
                )
                quota_path = strat._save_quota_attack_debug_image(
                    [
                        {
                            "center": (100, 60),
                            "drop": (40, 60),
                            "building": "gold_storage",
                            "quota": 5,
                            "zone": "C",
                        }
                    ]
                )

            base_yolo = Path(tmpdir) / "logs" / "yolo"
            dated_dir = base_yolo / today

            self.assertEqual(yolo_path, strat.last_yolo_attack_debug_path)
            self.assertEqual(quota_path, strat.last_quota_attack_debug_path)
            self.assertTrue(Path(yolo_path).is_file())
            self.assertTrue(Path(quota_path).is_file())
            self.assertTrue(Path(strat.last_quota_attack_latest_path).is_file())
            self.assertEqual(Path(yolo_path).parent, dated_dir)
            self.assertEqual(Path(quota_path).parent, dated_dir)
            self.assertRegex(dated_dir.name, re.compile(r"^\d{4}-\d{2}-\d{2}$"))

            # Verificar que no quedaron archivos sueltos directamente bajo logs/yolo/
            loose_files = [p for p in base_yolo.iterdir() if p.is_file()]
            self.assertEqual(loose_files, [])

    def test_draw_wall_raycast_debug_defaults_to_dated_subdir(self):
        today = datetime.date.today().strftime("%Y-%m-%d")
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("core.vision.PROJECT_ROOT", tmpdir):
                out_path = draw_wall_raycast_debug(
                    np.zeros((120, 200, 3), dtype=np.uint8),
                    rays_data=[],
                    jump_targets=[(50, 50)],
                )

            base_yolo = Path(tmpdir) / "logs" / "yolo"
            self.assertIsNotNone(out_path)
            self.assertEqual(Path(out_path).parent, base_yolo / today)
            self.assertTrue(Path(out_path).is_file())
            self.assertEqual([p for p in base_yolo.iterdir() if p.is_file()], [])


if __name__ == "__main__":
    unittest.main()

"""
tests/test_device.py
Pruebas unitarias para la abstracción de Device y su espejo MockDevice.
Fase 4: Abstracción de Device, Paneo por Flancos y Toque Directo.
"""
from __future__ import annotations
import unittest
from unittest.mock import MagicMock, patch

from core.device import Device
from tests import MockDevice


class TestDeviceAbstraction(unittest.TestCase):
    """Verifica los métodos enriquecidos en core/device.py y tests/__init__.py."""

    def test_is_mock_flags(self):
        """Verifica que Device defina is_mock=False y MockDevice defina is_mock=True."""
        dev = Device()
        mock_dev = MockDevice()
        self.assertFalse(dev.is_mock)
        self.assertFalse(Device.is_mock)
        self.assertTrue(mock_dev.is_mock)
        self.assertTrue(MockDevice.is_mock)

    def test_raw_tap_disables_humanize(self):
        """Verifica que raw_tap invoque tap con humanize=False."""
        dev = Device()
        dev.tap = MagicMock()
        dev.raw_tap(120, 340)
        dev.tap.assert_called_once_with(120, 340, humanize=False)

    def test_press_back_delegates_to_u2_with_reconnect(self):
        """Verifica que press_back delegue a self.d.press('back')."""
        dev = Device()
        dev.d = MagicMock()
        dev.press_back()
        dev.d.press.assert_called_once_with("back")

    def test_pan_flank_coordinates_and_directions(self):
        """Verifica que pan_flank calcule coordenadas relativas calibradas en 2400x1080."""
        dev = Device()
        dev.width = 2400
        dev.height = 1080
        dev.swipe = MagicMock()

        # 1. Flanco Norte: (0.50, 0.222) -> (0.50, 0.759)
        dev.pan_flank("north", reverse=False, duration_ms=500)
        dev.swipe.assert_called_with(1200, 240, 1200, 820, duration=0.5)

        # 2. Flanco Norte con reverse=True: (0.50, 0.759) -> (0.50, 0.222)
        dev.pan_flank("north", reverse=True, duration_ms=400)
        dev.swipe.assert_called_with(1200, 820, 1200, 240, duration=0.4)

        # 3. Flanco Sur: (0.50, 0.722) -> (0.50, 0.222)
        dev.pan_flank("south", reverse=False, duration_ms=480)
        dev.swipe.assert_called_with(1200, 780, 1200, 240, duration=0.48)

        # 4. Flanco Este: (0.646, 0.50) -> (0.354, 0.50)
        dev.pan_flank("east", reverse=False, duration_ms=480)
        dev.swipe.assert_called_with(1550, 540, 850, 540, duration=0.48)

        # 5. Flanco Oeste: (0.354, 0.50) -> (0.646, 0.50)
        dev.pan_flank("west", reverse=False, duration_ms=480)
        dev.swipe.assert_called_with(850, 540, 1550, 540, duration=0.48)

        # 6. Flanco desconocido: no debe llamar swipe
        dev.swipe.reset_mock()
        dev.pan_flank("unknown_flank")
        dev.swipe.assert_not_called()

    def test_mock_device_all_enriched_methods(self):
        """Verifica que MockDevice registre limpiamente el historial de todas las acciones enriquecidas."""
        mock_dev = MockDevice(width=2400, height=1080)

        # raw_tap
        mock_dev.raw_tap(450, 600)
        self.assertEqual(mock_dev.tap_history, [(450, 600)])

        # press_back
        mock_dev.press_back()
        self.assertEqual(mock_dev.press_back_calls, 1)

        # zoom_half
        mock_dev.zoom_half()
        self.assertEqual(mock_dev.zoom_half_calls, 1)

        # hold_tap
        mock_dev.hold_tap(800, 900, duration=1.2)
        self.assertEqual(mock_dev.hold_tap_history, [(800, 900, 1.2)])
        self.assertEqual(mock_dev.tap_history[-1], (800, 900))

        # pan_flank
        mock_dev.pan_flank("north", reverse=False, duration_ms=450)
        self.assertEqual(mock_dev.pan_flank_history, [("north", False, 450)])
        self.assertEqual(mock_dev.swipe_history[-1], (1200, 240, 1200, 820, 0.45))

        # wait_camera_settled
        self.assertTrue(mock_dev.wait_camera_settled())

        # clear_history
        mock_dev.clear_history()
        self.assertEqual(mock_dev.tap_history, [])
        self.assertEqual(mock_dev.hold_tap_history, [])
        self.assertEqual(mock_dev.swipe_history, [])
        self.assertEqual(mock_dev.pan_flank_history, [])
        self.assertEqual(mock_dev.press_back_calls, 0)
        self.assertEqual(mock_dev.zoom_half_calls, 0)

    def test_zoom_out_uses_single_wide_pinch_when_frame_settle_disabled(self):
        """Con camera.use_frame_settle_check=false, zoom_out usa 1 pinch_in(90, 40) sin wait_camera_settled."""
        from unittest.mock import MagicMock, patch
        from core.device import Device

        dev = Device(serial="test")
        dev.d = MagicMock()
        dev.wait_camera_settled = MagicMock()

        with patch("core.device.SETTINGS", {"camera": {"use_frame_settle_check": False, "pan_settle_min_sec": 0.28, "pan_settle_max_sec": 0.42}}), \
             patch("core.device.HumanBehavior.sleep_range") as mock_sleep_range:
            dev.zoom_out()

        dev.d.pinch_in.assert_called_once_with(percent=90, steps=40)
        dev.wait_camera_settled.assert_not_called()
        mock_sleep_range.assert_called_once_with(0.28, 0.42)

    def test_fast_tap_and_hold_burst_use_touch_down_move_up_with_fallback(self):
        """fast_tap y hold_burst usan touch.down/move/up en dispositivo real y caen a tap en excepción/mock."""
        from unittest.mock import MagicMock, patch
        from core.device import Device

        dev = Device(serial="test")
        dev.d = MagicMock()

        with patch("core.device.time.sleep", return_value=None):
            dev.fast_tap(500, 400)
        dev.d.touch.down.assert_called_once_with(500, 400)
        dev.d.touch.up.assert_called_once_with(500, 400)
        dev.d.click.assert_not_called()

        dev.d.reset_mock()
        with patch("core.device.time.sleep", return_value=None):
            dev.hold_burst(600, 500, count=6)
        dev.d.touch.down.assert_called_once_with(600, 500)
        self.assertEqual(dev.d.touch.move.call_count, 2)
        dev.d.touch.up.assert_called_once()
        dev.d.click.assert_not_called()

        # Fallback a tap en excepción
        dev.d.reset_mock()
        dev.d.touch.down.side_effect = RuntimeError("touch err")
        dev.tap = MagicMock()
        dev.fast_tap(100, 200)
        dev.tap.assert_called_once_with(100, 200, humanize=False)

    def test_f3_select_slot_fast_and_fallback_and_swipe_abs_no_shell(self):
        """F3: select_slot usa touch.down/up con fast_select=True (+ fallback a tap) y swipe_abs no usa d.shell."""
        dev = Device(serial="test")
        dev.d = MagicMock()

        # fast_select=False -> usa tap (d.click)
        with patch("core.device.SETTINGS", {"perf": {"fast_select": False}}):
            dev.select_slot(450, 990)
        dev.d.click.assert_called_once_with(450, 990)
        dev.d.touch.down.assert_not_called()

        # fast_select=True -> usa touch.down/up sin d.click
        dev.d.reset_mock()
        with patch("core.device.SETTINGS", {"perf": {"fast_select": True}}), \
             patch("core.device.time.sleep", return_value=None):
            dev.select_slot(450, 990)
        dev.d.touch.down.assert_called_once_with(450, 990)
        dev.d.touch.up.assert_called_once_with(450, 990)
        dev.d.click.assert_not_called()

        # Fallback seguro a tap si touch.down falla
        dev.d.reset_mock()
        dev.d.touch.down.side_effect = RuntimeError("u2 touch err")
        dev.tap = MagicMock()
        with patch("core.device.SETTINGS", {"perf": {"fast_select": True}}):
            dev.select_slot(460, 995)
        dev.tap.assert_called_once_with(460, 995, humanize=False)

        # swipe_abs delega a d.swipe sin invocar d.shell
        dev.d.reset_mock()
        dev.swipe_abs(1200, 760, 1200, 260, duration_ms=450)
        dev.d.swipe.assert_called_once_with(1200, 760, 1200, 260, duration=0.45)
        dev.d.shell.assert_not_called()


if __name__ == "__main__":
    unittest.main()

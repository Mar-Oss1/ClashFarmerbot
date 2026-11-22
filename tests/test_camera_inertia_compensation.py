"""
tests/test_camera_inertia_compensation.py
Pruebas unitarias para la compensación de inercia ADB y la restricción estricta de eje vertical.
"""
import unittest
import numpy as np
import cv2

from tests import MockDevice
from core.camera_survey import CameraSurveyController
from vision.global_village_map import GlobalVillageMap


class TestCameraInertiaCompensation(unittest.TestCase):
    def setUp(self):
        self.device = MockDevice(2400, 1080)
        self.controller = CameraSurveyController(self.device)

        # Crear imágenes sintéticas de referencia para Vista A y Vista B
        self.img_a = np.zeros((1080, 2400, 3), dtype=np.uint8)
        cv2.circle(self.img_a, (1200, 540), 70, (200, 200, 200), -1)
        cv2.rectangle(self.img_a, (1000, 450), (1400, 600), (150, 150, 150), 3)

        # Vista B con desplazamiento vertical dy=250
        M = np.float32([[1, 0, 0], [0, 1, -250]])
        self.img_b = cv2.warpAffine(self.img_a, M, (2400, 1080))

        self.gmap = GlobalVillageMap(initial_screen_size=(2400, 1080))
        self.gmap.add_viewport("vista_a", (0, 0), self.img_a)
        self.gmap.add_viewport("vista_b", (0, 250), self.img_b)

        self.controller.last_img_a = self.img_a
        self.controller.last_img_b = self.img_b
        self.controller.current_flank = "sur"  # Termina en el sur tras el barrido

    def test_reposition_strictly_vertical_no_horizontal_swipes(self):
        """Restricción 1: Reposicionamiento solo en eje vertical; peticiones Este/Oeste no hacen swipes horizontales."""
        self.device.shell_history.clear()
        self.device.swipe_history.clear()

        # Solicitar reposicionamiento a "este"
        self.device.set_default_screenshot(self.img_b)
        off_este = self.controller.reposition_and_recalibrate("este", self.gmap)
        # No debe haber ningún comando de swipe a coordenadas laterales
        for cmd in self.device.shell_history:
            self.assertNotIn("1650 540 750 540", cmd)
            self.assertNotIn("750 540 1650 540", cmd)

        # Solicitar reposicionamiento a "norte" desde el sur
        self.device.shell_history.clear()
        self.device.set_default_screenshot(self.img_a)
        off_norte = self.controller.reposition_and_recalibrate("norte", self.gmap)
        self.assertEqual(len(self.device.shell_history), 1)
        self.assertIn("1200 300 1200 780", self.device.shell_history[0])

    def test_inertia_drift_compensation_accuracy(self):
        """Compensa derivas de inercia de ADB (+30 px) detectando el desfase exacto tras el swipe."""
        # Supongamos que la cámara se movió hacia el Norte, pero el juego se pasó +28 px vertical y +4 px horizontal
        drift_x = 4
        drift_y = 28
        M_drift = np.float32([[1, 0, -drift_x], [0, 1, -drift_y]])
        drifted_screen = cv2.warpAffine(self.img_a, M_drift, (2400, 1080))

        self.device.set_default_screenshot(drifted_screen)
        calibrated_offset = self.controller.reposition_and_recalibrate("norte", self.gmap)

        # El offset esperado para Norte es (0,0) + deriva (4, 28)
        self.assertAlmostEqual(calibrated_offset[0], drift_x, delta=1)
        self.assertAlmostEqual(calibrated_offset[1], drift_y, delta=1)

        # Verificar que la proyección a coordenadas de pantalla compense el desfase
        # Punto global (1200, 500)
        pt_screen = self.gmap.global_to_screen((1200, 500), offset=calibrated_offset)
        # sx = 1200 - 4 = 1196, sy = 500 - 28 = 472
        self.assertAlmostEqual(pt_screen[0], 1200 - drift_x, delta=1)
        self.assertAlmostEqual(pt_screen[1], 500 - drift_y, delta=1)

    def test_recalibration_safe_fallback_when_score_low(self):
        """Ajuste 2: Fallback seguro si la correlación post-swipe es < 0.65 (devuelve offset nominal)."""
        # Imagen con ruido que no correlaciona
        noisy_screen = np.full((1080, 2400, 3), 55, dtype=np.uint8)
        self.device.set_default_screenshot(noisy_screen)

        off = self.controller.reposition_and_recalibrate("norte", self.gmap, min_score=0.65)
        # Debe devolver el offset nominal seguro (0, 0) para Norte sin lanzar excepciones
        self.assertEqual(off, (0, 0))


if __name__ == "__main__":
    unittest.main()

"""
tests/test_gui_launcher.py
Pruebas unitarias para gui.py:
1. Sincronización exacta de settings.json (economy, loot_criteria, attack).
2. Controlador de subproceso (BotProcessController) con streaming de logs y detención segura.
3. Inicialización de la interfaz BotLauncherApp y lectura de valores desde UI.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from gui import (
    load_settings_dict,
    sync_settings,
    BotProcessController,
    BotLauncherApp,
    log_gui_fatal_error,
    GUI_ERROR_LOG_PATH,
    PROJECT_ROOT,
)


class TestGuiSettingsSync(unittest.TestCase):
    """Verifica que la función sync_settings actualice coherentemente todas las secciones."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "settings.json")
        initial_data = {
            "device": {"serial": ""},
            "economy": {"wall_upgrade_enabled": False},
            "loot_criteria": {
                "target_resource": "all",
                "min_gold": 800000,
                "min_elixir": 800000,
                "min_dark_elixir": 7000,
            },
            "attack": {
                "target_resource": "all",
                "attack_strategy": "sneaky_farming",
            },
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(initial_data, f, indent=2)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_sync_settings_gold_targeting(self):
        """Verifica la sincronización para recurso 'gold' con town hall excluido."""
        res = sync_settings(
            config_path=self.config_path,
            wall_upgrade_enabled=True,
            target_resource="gold",
            include_town_hall=False,
            min_gold=950000,
            min_elixir=600000,
            min_dark=8000,
            attack_strategy="sneaky_farming",
        )

        with open(self.config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        # 1. Economy
        self.assertTrue(saved["economy"]["wall_upgrade_enabled"])
        self.assertTrue(saved["economy"]["enable_wall_upgrade"])

        # 2. Loot Criteria
        self.assertEqual(saved["loot_criteria"]["target_resource"], "gold")
        self.assertFalse(saved["loot_criteria"]["include_town_hall"])
        self.assertEqual(saved["loot_criteria"]["min_gold"], 950000)
        self.assertEqual(saved["loot_criteria"]["min_elixir"], 600000)
        self.assertEqual(saved["loot_criteria"]["min_dark_elixir"], 8000)
        self.assertEqual(
            saved["loot_criteria"]["min_loot"],
            {"gold": 950000, "elixir": 600000, "dark": 8000}
        )

        # 3. Attack (sin desincronización)
        self.assertEqual(saved["attack"]["target_resource"], "gold")
        self.assertFalse(saved["attack"]["include_town_hall"])
        self.assertEqual(saved["attack"]["attack_strategy"], "sneaky_farming")

    def test_sync_settings_dark_and_edrag(self):
        """Verifica la sincronización para recurso 'dark' y estrategia 'edrag_rush'."""
        sync_settings(
            config_path=self.config_path,
            wall_upgrade_enabled=False,
            target_resource="dark",
            include_town_hall=True,
            min_gold=500000,
            min_elixir=500000,
            min_dark=9000,
            attack_strategy="edrag_rush",
        )

        with open(self.config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        self.assertFalse(saved["economy"]["wall_upgrade_enabled"])
        self.assertEqual(saved["loot_criteria"]["target_resource"], "dark")
        self.assertTrue(saved["loot_criteria"]["include_town_hall"])
        self.assertEqual(saved["loot_criteria"]["min_dark_elixir"], 9000)
        self.assertEqual(saved["attack"]["target_resource"], "dark")
        self.assertEqual(saved["attack"]["attack_strategy"], "edrag_rush")

    def test_sync_settings_merges_min_loot_preserving_subkeys(self):
        """sync_settings actualiza min_loot por clave sin perder sub-claves previas como dark_elixir."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["loot_criteria"]["min_loot"] = {
            "gold": 500000,
            "elixir": 500000,
            "dark": 4000,
            "dark_elixir": 4000,
            "custom_tag": "preserve_me",
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        sync_settings(
            config_path=self.config_path,
            wall_upgrade_enabled=True,
            target_resource="all",
            include_town_hall=True,
            min_gold=900000,
            min_elixir=850000,
            min_dark=8500,
            attack_strategy="sneaky_farming",
        )

        with open(self.config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        min_loot = saved["loot_criteria"]["min_loot"]
        self.assertEqual(min_loot["gold"], 900000)
        self.assertEqual(min_loot["elixir"], 850000)
        self.assertEqual(min_loot["dark"], 8500)
        self.assertEqual(min_loot["dark_elixir"], 8500)
        self.assertEqual(min_loot["custom_tag"], "preserve_me")

    def test_sync_settings_extended_controls_and_preserves_unrelated_keys(self):
        """Verifica persistencia segura de perf.*, session_limits, debug.search_only y preservación de llaves."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["custom_keep"] = {"nested": 42}
        data["perf"] = {
            "parallel_perception": False,
            "cache_cv_ops": True,
            "fast_select": True,
            "dz_reuse_mask": True,
            "shift_pyramid": True,
            "custom_perf_note": "keep_me",
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        sync_settings(
            config_path=self.config_path,
            wall_upgrade_enabled=True,
            target_resource="all",
            include_town_hall=True,
            min_gold=-100,
            min_elixir=700000,
            min_dark=7000,
            attack_strategy="sneaky_farming",
            conditions_required=9,
            search_only=True,
            max_attacks=15,
            max_duration_min=45,
            use_heroes=False,
            use_super_wall_breakers=True,
            use_spells=True,
            enable_camera_pan=False,
            perf_flags={
                "cache_cv_ops": True,
                "fast_select": False,
                "dz_reuse_mask": True,
                "shift_pyramid": False,
                "parallel_perception": False,
            },
        )

        with open(self.config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        self.assertEqual(saved["custom_keep"], {"nested": 42})
        self.assertEqual(saved["loot_criteria"]["min_gold"], 0)
        self.assertEqual(saved["loot_criteria"]["conditions_required"], 3)
        self.assertTrue(saved["debug"]["search_only"])
        self.assertEqual(saved["session_limits"]["max_attacks"], 15)
        self.assertEqual(saved["session_limits"]["max_duration_min"], 45)
        self.assertFalse(saved["attack"]["use_heroes"])
        self.assertFalse(saved["attack"]["enable_camera_pan"])
        self.assertFalse(saved["perf"]["fast_select"])
        self.assertFalse(saved["perf"]["shift_pyramid"])
        self.assertTrue(saved["perf"]["cache_cv_ops"])
        self.assertEqual(saved["perf"]["custom_perf_note"], "keep_me")


class TestBotProcessController(unittest.TestCase):
    """Verifica el control de subprocesos, streaming de logs y terminación."""

    def test_start_and_stream_output(self):
        """Verifica que el subproceso ejecute y emita líneas capturadas por el callback."""
        controller = BotProcessController(python_exe=sys.executable)
        received_lines = []
        exit_code_holder = []

        def on_log(line: str):
            received_lines.append(line.strip())

        def on_exit(code: int):
            exit_code_holder.append(code)

        # Ejecutar script temporal en línea
        code_cmd = "import sys; print('HELLO_LAUNCHER_1'); print('HELLO_LAUNCHER_2'); sys.exit(0)"
        success = controller.start(
            log_callback=on_log,
            exit_callback=on_exit,
            extra_args=["-c", code_cmd],
        )
        self.assertTrue(success)

        # Esperar a que termine la ejecución
        for _ in range(30):
            if not controller.is_running and exit_code_holder:
                break
            time.sleep(0.1)

        self.assertFalse(controller.is_running)
        self.assertIn("HELLO_LAUNCHER_1", received_lines)
        self.assertIn("HELLO_LAUNCHER_2", received_lines)
        self.assertEqual(exit_code_holder, [0])

    def test_stop_running_process(self):
        """Verifica que stop() termine un subproceso de larga duración."""
        controller = BotProcessController(python_exe=sys.executable)
        code_cmd = "import time; time.sleep(15)"

        success = controller.start(
            log_callback=lambda l: None,
            extra_args=["-c", code_cmd],
        )
        self.assertTrue(success)
        self.assertTrue(controller.is_running)

        # Detener el proceso
        stopped = controller.stop(timeout_sec=1.0)
        self.assertTrue(stopped)
        self.assertFalse(controller.is_running)

    @unittest.skipUnless(os.name == "nt", "Requiere plataforma Windows")
    def test_start_passes_create_no_window_flag_on_windows(self):
        """Verifica que en Windows se pase creationflags=subprocess.CREATE_NO_WINDOW a Popen."""
        import subprocess
        controller = BotProcessController(python_exe=sys.executable)

        with patch("gui.subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            controller.start(log_callback=lambda l: None)

            mock_popen.assert_called_once()
            _, kwargs = mock_popen.call_args
            self.assertIn("creationflags", kwargs, "creationflags debe estar presente en kwargs en Windows")
            self.assertEqual(kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)

    def test_start_catches_exception_and_logs_fatal(self):
        """Verifica que si Popen falla al arrancar, se capture la excepción y se registre en log."""
        controller = BotProcessController(python_exe=sys.executable)

        with patch("gui.subprocess.Popen", side_effect=OSError("Exec format error")), \
             patch("gui.log_gui_fatal_error") as mock_log_fatal:
            res = controller.start(log_callback=lambda l: None)
            self.assertFalse(res)
            mock_log_fatal.assert_called_once()
            args, _ = mock_log_fatal.call_args
            self.assertIn("Fallo al ejecutar subprocess.Popen", args[0])


class TestBotLauncherApp(unittest.TestCase):
    """Verifica la interfaz gráfica BotLauncherApp en CustomTkinter."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "settings.json")
        data = {
            "economy": {"wall_upgrade_enabled": True},
            "loot_criteria": {
                "target_resource": "dark",
                "include_town_hall": False,
                "min_gold": 750000,
                "min_elixir": 650000,
                "min_dark_elixir": 8500,
            },
            "attack": {
                "target_resource": "dark",
                "include_town_hall": False,
                "attack_strategy": "edrag_rush",
            },
        }
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_app_loads_values_and_reads_ui(self):
        """Verifica que los valores se carguen correctamente en los widgets y puedan leerse."""
        app = BotLauncherApp(config_path=self.config_path)
        app.withdraw()  # Ocultar ventana para pruebas unitarias sin popups

        try:
            ui_vals = app._get_current_ui_values()
            self.assertTrue(ui_vals["wall_upgrade_enabled"])
            self.assertEqual(ui_vals["target_resource"], "dark")
            self.assertFalse(ui_vals["include_town_hall"])
            self.assertEqual(ui_vals["min_gold"], 750000)
            self.assertEqual(ui_vals["min_elixir"], 650000)
            self.assertEqual(ui_vals["min_dark"], 8500)
            self.assertEqual(ui_vals["attack_strategy"], "edrag_rush")

            # Simular cambio en la UI
            app.wall_upgrade_switch.deselect()
            app.resource_menu.set("gold")
            app.th_switch.select()
            app.entry_gold.delete(0, "end")
            app.entry_gold.insert(0, "1200000")

            updated_vals = app._get_current_ui_values()
            self.assertFalse(updated_vals["wall_upgrade_enabled"])
            self.assertEqual(updated_vals["target_resource"], "gold")
            self.assertTrue(updated_vals["include_town_hall"])
            self.assertEqual(updated_vals["min_gold"], 1200000)

            # Probar inserción y limpieza de logs
            app._append_log("TEST LOG LINE\n")
            self.assertIn("TEST LOG LINE", app.log_textbox.get("1.0", "end"))
            app._clear_logs()
            self.assertNotIn("TEST LOG LINE", app.log_textbox.get("1.0", "end"))
        finally:
            try:
                app.update_idletasks()
            except Exception:
                pass
            app.destroy()

    @patch.object(BotProcessController, "start", return_value=True)
    def test_start_and_stop_button_handlers(self, mock_start):
        """Verifica el comportamiento de _on_start_clicked y _on_stop_clicked."""
        app = BotLauncherApp(config_path=self.config_path)
        app.withdraw()

        try:
            app._on_start_clicked()

            # Debe haber guardado los settings actualizados
            with open(self.config_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["loot_criteria"]["target_resource"], "dark")
            self.assertEqual(saved["attack"]["attack_strategy"], "edrag_rush")

            # Botones actualizados
            self.assertEqual(app.start_btn.cget("state"), "disabled")
            self.assertEqual(app.stop_btn.cget("state"), "normal")
            self.assertIn("EJECUTANDO", app.status_badge.cget("text"))

            # Simular terminación
            app._on_process_exited(exit_code=0)
            app.update()
            self.assertEqual(app.start_btn.cget("state"), "normal")
            self.assertEqual(app.stop_btn.cget("state"), "disabled")
            self.assertIn("DETENIDO", app.status_badge.cget("text"))
        finally:
            try:
                app.update_idletasks()
            except Exception:
                pass
            app.destroy()

    def test_perf_toggles_save_and_perf_log_updates_summary_strip(self):
        """Verifica toggles perf.* y actualización de resumen ⏱️ perf en vivo."""
        app = BotLauncherApp(config_path=self.config_path)
        app.withdraw()
        try:
            app.perf_switches["cache_cv_ops"].select()
            app.perf_switches["fast_select"].select()
            app.perf_switches["parallel_perception"].deselect()
            app.conditions_menu.set("3")
            app._on_save_clicked()

            with open(self.config_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertTrue(saved["perf"]["cache_cv_ops"])
            self.assertTrue(saved["perf"]["fast_select"])
            self.assertFalse(saved["perf"]["parallel_perception"])
            self.assertEqual(saved["loot_criteria"]["conditions_required"], 3)

            app._append_log("18:35:59 | INFO | clashbot.perf | ⏱️ perf | total=41.65s | detector.deploy_zone=2.88s(4)\n")
            app._append_log("18:37:12 | INFO | clashbot.perf | ⏱️ perf | total=43.65s | detector.deploy_zone=3.10s(4)\n")
            summary_txt = app.perf_summary_label.cget("text")
            self.assertIn("43.65s", summary_txt)
            self.assertIn("p50: 42.65s", summary_txt)
            self.assertIn("n=2", summary_txt)
        finally:
            try:
                app.update_idletasks()
            except Exception:
                pass
            app.destroy()


class TestGuiErrorLoggingAndLaunchers(unittest.TestCase):
    """Verifica el logging de excepciones fatales y los archivos lanzadores en raíz."""

    def test_log_gui_fatal_error_writes_to_file(self):
        """Verifica que log_gui_fatal_error escriba timestamp, mensaje y traceback al log."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_log = os.path.join(tmp_dir, "gui_error.log")
            with patch("gui.GUI_ERROR_LOG_PATH", temp_log):
                try:
                    raise ValueError("Error simulado de prueba")
                except ValueError as val_err:
                    log_gui_fatal_error("Fallo de prueba en arranque", val_err)

            self.assertTrue(os.path.exists(temp_log), "El archivo gui_error.log debe crearse")
            with open(temp_log, "r", encoding="utf-8") as f:
                content = f.read()

            self.assertIn("FATAL: Fallo de prueba en arranque", content)
            self.assertIn("ValueError: Error simulado de prueba", content)

    def test_iniciar_bot_vbs_script_integrity(self):
        """Verifica que Iniciar_Bot.vbs exista en la raíz y esté configurado para pythonw y ejecución windowless."""
        vbs_path = os.path.join(PROJECT_ROOT, "Iniciar_Bot.vbs")
        self.assertTrue(os.path.exists(vbs_path), "Iniciar_Bot.vbs debe existir en la raíz del proyecto")

        with open(vbs_path, "r", encoding="utf-8", errors="replace") as f:
            vbs_content = f.read()

        self.assertIn("WScript.Shell", vbs_content)
        self.assertIn("Scripting.FileSystemObject", vbs_content)
        self.assertIn("pythonw.exe", vbs_content)
        self.assertIn("gui.py", vbs_content)
        self.assertIn("Run strCommand, 0, False", vbs_content, "Debe ejecutar en modo oculto (0) y asíncrono (False)")

    def test_iniciar_bot_bat_script_integrity(self):
        """Verifica que Iniciar_Bot.bat exista en la raíz y use start con pythonw."""
        bat_path = os.path.join(PROJECT_ROOT, "Iniciar_Bot.bat")
        self.assertTrue(os.path.exists(bat_path), "Iniciar_Bot.bat debe existir en la raíz del proyecto")

        with open(bat_path, "r", encoding="utf-8", errors="replace") as f:
            bat_content = f.read()

        self.assertIn('start ""', bat_content)
        self.assertIn("pythonw.exe", bat_content)
        self.assertIn("gui.py", bat_content)


if __name__ == "__main__":
    unittest.main()

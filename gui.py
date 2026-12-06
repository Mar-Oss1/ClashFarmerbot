"""
gui.py
Lanzador independiente de ClashFarmerbot con CustomTkinter.
Permite configurar y sincronizar parámetros en config/settings.json,
iniciar/detener el bot en un subproceso independiente y visualizar
los logs de ejecución en tiempo real sin bloquear la interfaz.
"""
import json
import os
import sys
import subprocess
import threading
import queue
import time
import traceback
from pathlib import Path
from typing import Optional, Callable

import customtkinter as ctk

PROJECT_ROOT = str(Path(__file__).resolve().parent)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.json")
GUI_ERROR_LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "gui_error.log")


def log_gui_fatal_error(message: str, exc: Optional[BaseException] = None) -> None:
    """
    Registra una excepción fatal en logs/gui_error.log con timestamp y traceback completo.
    Garantiza que cualquier fallo silencioso al arrancar en pythonw.exe quede auditado.
    """
    try:
        os.makedirs(os.path.dirname(GUI_ERROR_LOG_PATH), exist_ok=True)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(GUI_ERROR_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] FATAL: {message}\n")
            if exc is not None:
                if isinstance(exc, BaseException):
                    traceback.print_exception(type(exc), exc, exc.__traceback__, file=f)
                else:
                    f.write(f"Detalle: {exc}\n")
            f.write("-" * 60 + "\n")
    except Exception:
        pass


def _handle_uncaught_exception(exc_type, exc_value, exc_traceback):
    """Captura cualquier excepción no manejada a nivel global y la registra en logs/gui_error.log."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    log_gui_fatal_error(f"Excepción no controlada ({exc_type.__name__})", exc_value)
    sys.__excepthook__(exc_type, exc_value, exc_traceback)


sys.excepthook = _handle_uncaught_exception


def load_settings_dict(config_path: str = CONFIG_PATH) -> dict:
    """Carga el archivo settings.json o devuelve estructura por defecto si no existe."""
    if not os.path.exists(config_path):
        return {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error cargando settings desde {config_path}: {e}", file=sys.stderr)
        return {}


def sync_settings(
    config_path: str,
    wall_upgrade_enabled: bool,
    target_resource: str,
    include_town_hall: bool,
    min_gold: int,
    min_elixir: int,
    min_dark: int,
    attack_strategy: str,
    event_spam_mode: bool | None = None,
) -> dict:
    """
    Sincroniza los valores ingresados en la GUI dentro de settings.json,
    actualizando tanto economy, loot_criteria y attack para evitar desincronización.
    """
    settings = load_settings_dict(config_path)

    # 1. Economy
    econ = settings.setdefault("economy", {})
    econ["wall_upgrade_enabled"] = bool(wall_upgrade_enabled)
    econ["enable_wall_upgrade"] = bool(wall_upgrade_enabled)

    # 2. Loot Criteria
    norm_res = target_resource.strip().lower() if target_resource else "all"
    loot = settings.setdefault("loot_criteria", {})
    loot["target_resource"] = norm_res
    loot["include_town_hall"] = bool(include_town_hall)
    loot["min_gold"] = int(min_gold)
    loot["min_elixir"] = int(min_elixir)
    loot["min_dark_elixir"] = int(min_dark)
    min_loot = loot.get("min_loot")
    if not isinstance(min_loot, dict):
        min_loot = {}
    min_loot["gold"] = int(min_gold)
    min_loot["elixir"] = int(min_elixir)
    min_loot["dark"] = int(min_dark)
    if "dark_elixir" in min_loot:
        min_loot["dark_elixir"] = int(min_dark)
    loot["min_loot"] = min_loot

    # 3. Attack
    atk = settings.setdefault("attack", {})
    atk["target_resource"] = norm_res
    atk["include_town_hall"] = bool(include_town_hall)
    atk["attack_strategy"] = attack_strategy
    if event_spam_mode is not None:
        atk["event_spam_mode"] = bool(event_spam_mode)

    # Guardar atómicamente o con indentación limpia
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)

    return settings


class BotProcessController:
    """Gestiona el ciclo de vida del subproceso main.py y la lectura asíncrona de sus logs."""

    def __init__(self, python_exe: Optional[str] = None, script_path: Optional[str] = None):
        if python_exe:
            self.python_exe = python_exe
        else:
            base_exe = sys.executable
            if base_exe.lower().endswith("pythonw.exe"):
                alt_exe = base_exe[:-5] + ".exe"
                self.python_exe = alt_exe if os.path.exists(alt_exe) else base_exe
            else:
                self.python_exe = base_exe
        self.script_path = script_path or os.path.join(PROJECT_ROOT, "main.py")
        self.process: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._log_callback: Optional[Callable[[str], None]] = None
        self._exit_callback: Optional[Callable[[int], None]] = None

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(
        self,
        log_callback: Callable[[str], None],
        exit_callback: Optional[Callable[[int], None]] = None,
        extra_args: Optional[list[str]] = None,
    ) -> bool:
        """Inicia main.py en un subproceso con stdout/stderr capturados en tiempo real."""
        if self.is_running:
            return False

        self._log_callback = log_callback
        self._exit_callback = exit_callback

        if extra_args and "-c" in extra_args:
            cmd = [self.python_exe] + extra_args
        else:
            cmd = [self.python_exe, "-u", self.script_path]
            if extra_args:
                cmd.extend(extra_args)

        popen_kwargs = {
            "cwd": PROJECT_ROOT,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self.process = subprocess.Popen(
                cmd,
                **popen_kwargs,
            )
        except Exception as e:
            log_gui_fatal_error(f"Fallo al ejecutar subprocess.Popen con comando: {cmd}", e)
            if self._log_callback:
                self._log_callback(f"[ERROR] No se pudo lanzar el subproceso: {e}\n")
            return False

        # Iniciar hilo de lectura de salida
        self._reader_thread = threading.Thread(target=self._stream_output, daemon=True)
        self._reader_thread.start()
        return True

    def _stream_output(self):
        """Lee línea a línea stdout/stderr del proceso y las envía al callback."""
        proc = self.process
        if proc and proc.stdout:
            try:
                for line in iter(proc.stdout.readline, ""):
                    if self._log_callback:
                        self._log_callback(line)
            except Exception:
                pass
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        exit_code = proc.wait() if proc else 0
        if self._exit_callback:
            self._exit_callback(exit_code)

    def stop(self, timeout_sec: float = 3.0) -> bool:
        """Detiene el subproceso de forma segura con terminate() y kill() como fallback."""
        if not self.is_running or self.process is None:
            return True

        proc = self.process
        try:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
            return True
        except Exception as e:
            if self._log_callback:
                self._log_callback(f"[ERROR] Error al detener el proceso: {e}\n")
            return False
        finally:
            self.process = None


class BotLauncherApp(ctk.CTk):
    """Interfaz gráfica principal del lanzador con CustomTkinter."""

    def __init__(self, config_path: str = CONFIG_PATH, telemetry_db_path: Optional[str] = None):
        super().__init__()
        self.config_path = config_path
        self.telemetry_db_path = telemetry_db_path
        self.controller = BotProcessController()
        self.log_queue: queue.Queue[str] = queue.Queue()
        self._is_active: bool = True
        self._poll_job: Optional[str] = None
        self._metrics_job: Optional[str] = None
        self._metrics_refreshing: bool = False
        self._latest_metrics: dict = {}

        # Configuración estética
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.title("ClashFarmerbot - Panel de Control & Lanzador")
        self.geometry("900x750")
        self.minsize(800, 650)

        # Cargar valores iniciales desde settings.json
        self.settings = load_settings_dict(self.config_path)

        self._create_widgets()
        self._load_values_into_ui()
        self._poll_log_queue()
        self._schedule_metrics_refresh(delay_ms=250)

        # Protocolo de cierre
        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _create_widgets(self):
        # Frame superior: Título y estado
        self.header_frame = ctk.CTkFrame(self, corner_radius=10)
        self.header_frame.pack(fill="x", padx=15, pady=(15, 10))

        self.title_label = ctk.CTkLabel(
            self.header_frame,
            text="⚡ CLASH FARMER BOT",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.title_label.pack(side="left", padx=15, pady=10)

        self.status_badge = ctk.CTkLabel(
            self.header_frame,
            text="● DETENIDO",
            text_color="#FF4C4C",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.status_badge.pack(side="right", padx=15, pady=10)

        # Frame de Controles (Grid de 2 columnas)
        self.controls_frame = ctk.CTkFrame(self, corner_radius=10)
        self.controls_frame.pack(fill="x", padx=15, pady=5)
        self.controls_frame.grid_columnconfigure((0, 1), weight=1)

        # --- Columna Izquierda: Botín y Recurso Objetivo ---
        self.col_left = ctk.CTkFrame(self.controls_frame, fg_color="transparent")
        self.col_left.grid(row=0, column=0, padx=15, pady=10, sticky="nsew")

        ctk.CTkLabel(
            self.col_left, text="🎯 Recurso Objetivo:", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", pady=(0, 2))

        self.resource_menu = ctk.CTkSegmentedButton(
            self.col_left,
            values=["all", "gold", "elixir", "dark"],
        )
        self.resource_menu.pack(fill="x", pady=(0, 10))

        # Checkbox incluir Town Hall
        self.th_switch = ctk.CTkCheckBox(
            self.col_left,
            text="Incluir Town Hall como objetivo de botín",
            font=ctk.CTkFont(size=12)
        )
        self.th_switch.pack(anchor="w", pady=(0, 12))

        # Mínimos individuales
        ctk.CTkLabel(
            self.col_left, text="💰 Mínimos de Botín para Atacar:", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", pady=(0, 4))

        min_grid = ctk.CTkFrame(self.col_left, fg_color="transparent")
        min_grid.pack(fill="x")
        min_grid.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(min_grid, text="Oro mín:").grid(row=0, column=0, sticky="w", pady=3)
        self.entry_gold = ctk.CTkEntry(min_grid, placeholder_text="800000")
        self.entry_gold.grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=3)

        ctk.CTkLabel(min_grid, text="Elixir mín:").grid(row=1, column=0, sticky="w", pady=3)
        self.entry_elixir = ctk.CTkEntry(min_grid, placeholder_text="800000")
        self.entry_elixir.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=3)

        ctk.CTkLabel(min_grid, text="Oscuro mín:").grid(row=2, column=0, sticky="w", pady=3)
        self.entry_dark = ctk.CTkEntry(min_grid, placeholder_text="7000")
        self.entry_dark.grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=3)

        # --- Columna Derecha: Economía y Estrategia ---
        self.col_right = ctk.CTkFrame(self.controls_frame, fg_color="transparent")
        self.col_right.grid(row=0, column=1, padx=15, pady=10, sticky="nsew")

        ctk.CTkLabel(
            self.col_right, text="⚔️ Estrategia de Ataque:", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", pady=(0, 2))

        self.strategy_menu = ctk.CTkOptionMenu(
            self.col_right,
            values=["sneaky_farming", "edrag_rush"]
        )
        self.strategy_menu.pack(fill="x", pady=(0, 15))

        ctk.CTkLabel(
            self.col_right, text="🧱 Economía & Muros:", font=ctk.CTkFont(size=13, weight="bold")
        ).pack(anchor="w", pady=(0, 2))

        self.wall_upgrade_switch = ctk.CTkSwitch(
            self.col_right,
            text="Mejora automática de muros (wall_upgrade_enabled)",
            font=ctk.CTkFont(size=12)
        )
        self.wall_upgrade_switch.pack(anchor="w", pady=(5, 8))

        self.event_spam_switch = ctk.CTkSwitch(
            self.col_right,
            text="Modo Evento Navideño (event_spam_mode)",
            font=ctk.CTkFont(size=12)
        )
        self.event_spam_switch.pack(anchor="w", pady=(0, 15))

        # Frame de Botones de Acción
        self.btn_frame = ctk.CTkFrame(self, corner_radius=10)
        self.btn_frame.pack(fill="x", padx=15, pady=5)
        self.btn_frame.grid_columnconfigure((0, 1, 2), weight=1)

        self.start_btn = ctk.CTkButton(
            self.btn_frame,
            text="▶ INICIAR BOT",
            fg_color="#28a745",
            hover_color="#218838",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._on_start_clicked
        )
        self.start_btn.grid(row=0, column=0, padx=10, pady=10, sticky="ew")

        self.stop_btn = ctk.CTkButton(
            self.btn_frame,
            text="⏹ DETENER BOT",
            fg_color="#dc3545",
            hover_color="#c82333",
            font=ctk.CTkFont(size=14, weight="bold"),
            state="disabled",
            command=self._on_stop_clicked
        )
        self.stop_btn.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

        self.clear_btn = ctk.CTkButton(
            self.btn_frame,
            text="🗑 Limpiar Consola",
            fg_color="#6c757d",
            hover_color="#5a6268",
            command=self._clear_logs
        )
        self.clear_btn.grid(row=0, column=2, padx=10, pady=10, sticky="ew")

        # Pestañas inferiores: Logs en Vivo y Estadísticas (Telemetría SQLite)
        self.main_tabview = ctk.CTkTabview(self, corner_radius=10)
        self.main_tabview.pack(fill="both", expand=True, padx=15, pady=(5, 15))

        self.tab_logs = self.main_tabview.add("📜 Logs en Vivo")
        self.tab_stats = self.main_tabview.add("📊 Estadísticas")

        # --- Tab 1: Logs en Vivo ---
        self.log_textbox = ctk.CTkTextbox(
            self.tab_logs,
            wrap="char",
            font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.log_textbox.pack(fill="both", expand=True, padx=6, pady=6)
        self.log_textbox.configure(state="disabled")

        # --- Tab 2: Estadísticas de Telemetría ---
        stats_toolbar = ctk.CTkFrame(self.tab_stats, fg_color="transparent")
        stats_toolbar.pack(fill="x", padx=8, pady=(6, 4))

        self.stats_scope_menu = ctk.CTkSegmentedButton(
            stats_toolbar,
            values=["Sesión Actual", "Histórico"],
            command=lambda _v: self._apply_metrics_to_ui(self._latest_metrics),
        )
        self.stats_scope_menu.set("Sesión Actual")
        self.stats_scope_menu.pack(side="left")

        self.refresh_stats_btn = ctk.CTkButton(
            stats_toolbar,
            text="🔄 Refrescar",
            width=120,
            command=self._refresh_metrics_async,
        )
        self.refresh_stats_btn.pack(side="right")

        kpi_grid = ctk.CTkFrame(self.tab_stats, corner_radius=8)
        kpi_grid.pack(fill="x", padx=8, pady=4)
        kpi_grid.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.stat_labels: dict[str, ctk.CTkLabel] = {}
        kpi_specs = [
            ("gold_per_hour", "Oro / h", 0, 0),
            ("elixir_per_hour", "Elixir / h", 0, 1),
            ("dark_per_hour", "Oscuro / h", 0, 2),
            ("total_attacks", "Ataques", 0, 3),
            ("avg_duration_s", "Duración prom.", 1, 0),
            ("avg_next_count", "Next prom.", 1, 1),
            ("total_loot", "Botín acumulado", 1, 2),
            ("stop_reason", "Último estado", 1, 3),
        ]
        for key, title, r, c in kpi_specs:
            cell = ctk.CTkFrame(kpi_grid, fg_color="transparent")
            cell.grid(row=r, column=c, padx=8, pady=6, sticky="ew")
            ctk.CTkLabel(cell, text=title, font=ctk.CTkFont(size=11), text_color="#A0A0A0").pack(anchor="w")
            val_lbl = ctk.CTkLabel(cell, text="0", font=ctk.CTkFont(size=14, weight="bold"))
            val_lbl.pack(anchor="w")
            self.stat_labels[key] = val_lbl

        ctk.CTkLabel(
            self.tab_stats,
            text="📋 Desglose por motivo de cierre (end_reason):",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(6, 2))

        self.end_reason_textbox = ctk.CTkTextbox(
            self.tab_stats,
            height=110,
            wrap="none",
            font=ctk.CTkFont(family="Consolas", size=12),
        )
        self.end_reason_textbox.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.end_reason_textbox.configure(state="disabled")

    def _load_values_into_ui(self):
        """Carga la configuración actual en los widgets de la GUI."""
        econ = self.settings.get("economy", {})
        wall_enabled = econ.get("wall_upgrade_enabled", econ.get("enable_wall_upgrade", False))
        if wall_enabled:
            self.wall_upgrade_switch.select()
        else:
            self.wall_upgrade_switch.deselect()

        loot = self.settings.get("loot_criteria", {})
        target_res = loot.get("target_resource", self.settings.get("attack", {}).get("target_resource", "all"))
        if target_res in ["all", "gold", "elixir", "dark"]:
            self.resource_menu.set(target_res)
        else:
            self.resource_menu.set("all")

        inc_th = loot.get("include_town_hall", self.settings.get("attack", {}).get("include_town_hall", True))
        if inc_th:
            self.th_switch.select()
        else:
            self.th_switch.deselect()

        self.entry_gold.insert(0, str(loot.get("min_gold", 800000)))
        self.entry_elixir.insert(0, str(loot.get("min_elixir", 800000)))
        self.entry_dark.insert(0, str(loot.get("min_dark_elixir", 7000)))

        atk_strat = self.settings.get("attack", {}).get("attack_strategy", "sneaky_farming")
        if atk_strat in ["sneaky_farming", "edrag_rush"]:
            self.strategy_menu.set(atk_strat)
        else:
            self.strategy_menu.set("sneaky_farming")

        if bool(self.settings.get("attack", {}).get("event_spam_mode", False)):
            self.event_spam_switch.select()
        else:
            self.event_spam_switch.deselect()

    def _get_current_ui_values(self) -> dict:
        """Obtiene y valida los valores actualmente ingresados en la interfaz."""
        def _parse_int(val_str: str, default: int) -> int:
            try:
                cleaned = "".join(ch for ch in val_str if ch.isdigit())
                return int(cleaned) if cleaned else default
            except Exception:
                return default

        return {
            "wall_upgrade_enabled": bool(self.wall_upgrade_switch.get()),
            "target_resource": self.resource_menu.get() or "all",
            "include_town_hall": bool(self.th_switch.get()),
            "min_gold": _parse_int(self.entry_gold.get(), 800000),
            "min_elixir": _parse_int(self.entry_elixir.get(), 800000),
            "min_dark": _parse_int(self.entry_dark.get(), 7000),
            "attack_strategy": self.strategy_menu.get() or "sneaky_farming",
            "event_spam_mode": bool(self.event_spam_switch.get()),
        }

    def _on_start_clicked(self):
        """Sincroniza configuración en settings.json y arranca el subproceso."""
        if self.controller.is_running:
            return

        ui_vals = self._get_current_ui_values()

        # 1. Guardar y sincronizar en config/settings.json
        try:
            sync_settings(
                config_path=self.config_path,
                wall_upgrade_enabled=ui_vals["wall_upgrade_enabled"],
                target_resource=ui_vals["target_resource"],
                include_town_hall=ui_vals["include_town_hall"],
                min_gold=ui_vals["min_gold"],
                min_elixir=ui_vals["min_elixir"],
                min_dark=ui_vals["min_dark"],
                attack_strategy=ui_vals["attack_strategy"],
                event_spam_mode=ui_vals["event_spam_mode"],
            )
            self._append_log("[GUI] ✅ Configuración sincronizada y guardada en settings.json\n")
            self._append_log(
                f"[GUI] ⚙️ Parámetros: resource={ui_vals['target_resource']} | "
                f"TH={ui_vals['include_town_hall']} | "
                f"Muros={ui_vals['wall_upgrade_enabled']} | "
                f"Estrategia={ui_vals['attack_strategy']} | "
                f"Evento={ui_vals['event_spam_mode']}\n"
            )
        except Exception as e:
            log_gui_fatal_error(f"Error sincronizando settings.json en _on_start_clicked: {e}", e)
            self._append_log(f"[GUI] ❌ Error sincronizando settings.json: {e}\n")
            return

        # 2. Iniciar subproceso
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_badge.configure(text="● EJECUTANDO", text_color="#28a745")

        try:
            success = self.controller.start(
                log_callback=self._queue_log,
                exit_callback=self._on_process_exited
            )
            if not success:
                self._append_log("[GUI] ❌ Error al iniciar main.py\n")
                self._set_stopped_ui_state()
        except Exception as e:
            log_gui_fatal_error(f"Excepción fatal al iniciar main.py en _on_start_clicked: {e}", e)
            self._append_log(f"[GUI] ❌ Error fatal de arranque: {e}\n")
            self._set_stopped_ui_state()

    def _on_stop_clicked(self):
        """Detiene el bot de forma segura."""
        if not self.controller.is_running:
            return

        self._append_log("[GUI] 🛑 Deteniendo bot...\n")
        self.stop_btn.configure(state="disabled")

        def _do_stop():
            self.controller.stop()

        threading.Thread(target=_do_stop, daemon=True).start()

    def _on_process_exited(self, exit_code: int):
        """Callback invocado cuando el subproceso termina."""
        msg = f"[GUI] ⏹ Proceso finalizado con código: {exit_code}\n"
        self._queue_log(msg)
        try:
            self.after(0, self._set_stopped_ui_state)
        except Exception:
            self._set_stopped_ui_state()

    def _set_stopped_ui_state(self):
        """Restaura los botones al estado detenido."""
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_badge.configure(text="● DETENIDO", text_color="#FF4C4C")

    def _queue_log(self, text: str):
        """Encola el log desde cualquier hilo."""
        self.log_queue.put(text)

    def _poll_log_queue(self):
        """Lee la cola de logs periódicamente en el hilo de la GUI sin congelar la ventana."""
        if not getattr(self, "_is_active", True):
            return
        drained = 0
        while not self.log_queue.empty() and drained < 100:
            try:
                line = self.log_queue.get_nowait()
                self._append_log(line)
                drained += 1
            except queue.Empty:
                break
        if getattr(self, "_is_active", True):
            self._poll_job = self.after(50, self._poll_log_queue)

    def _append_log(self, text: str):
        """Inserta texto en la caja de texto y hace scroll automático al final."""
        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", text)
        self.log_textbox.see("end")
        self.log_textbox.configure(state="disabled")

    def _clear_logs(self):
        """Limpia el contenido de la caja de logs."""
        self.log_textbox.configure(state="normal")
        self.log_textbox.delete("1.0", "end")
        self.log_textbox.configure(state="disabled")

    def _on_closing(self):
        """Maneja el evento de cerrar la ventana deteniendo el subproceso si sigue activo."""
        if self.controller.is_running:
            self.controller.stop()
        self.destroy()

    def _schedule_metrics_refresh(self, delay_ms: int = 15000):
        """Programa refresco periódico ligero de estadísticas sin bloquear la UI."""
        if not getattr(self, "_is_active", True):
            return
        self._metrics_job = self.after(delay_ms, self._on_metrics_timer)

    def _on_metrics_timer(self):
        if not getattr(self, "_is_active", True):
            return
        self._refresh_metrics_async()
        self._schedule_metrics_refresh(delay_ms=15000)

    def _refresh_metrics_async(self):
        """Consulta SQLite en hilo secundario en modo solo lectura y actualiza la GUI."""
        if not getattr(self, "_is_active", True) or self._metrics_refreshing:
            return
        self._metrics_refreshing = True

        def _worker():
            metrics = {}
            try:
                from core.telemetry import Telemetry
                tel = Telemetry(db_path=self.telemetry_db_path, read_only=True)
                metrics = tel.get_dashboard_metrics()
            except Exception:
                metrics = {}
            finally:
                self._metrics_refreshing = False
            if getattr(self, "_is_active", True):
                try:
                    self.after(0, lambda m=metrics: self._apply_metrics_to_ui(m))
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_metrics_to_ui(self, metrics: dict):
        """Renderiza el diccionario de métricas en la pestaña Estadísticas."""
        if not getattr(self, "_is_active", True) or not hasattr(self, "stat_labels"):
            return
        if metrics:
            self._latest_metrics = metrics
        scope = "historical" if self.stats_scope_menu.get() == "Histórico" else "session"
        data = (self._latest_metrics or {}).get(scope, {})

        self.stat_labels["gold_per_hour"].configure(text=f"{int(round(data.get('gold_per_hour', 0))):,}")
        self.stat_labels["elixir_per_hour"].configure(text=f"{int(round(data.get('elixir_per_hour', 0))):,}")
        self.stat_labels["dark_per_hour"].configure(text=f"{int(round(data.get('dark_per_hour', 0))):,}")
        self.stat_labels["total_attacks"].configure(text=str(data.get("total_attacks", 0)))
        self.stat_labels["avg_duration_s"].configure(text=f"{data.get('avg_duration_s', 0.0):.1f}s")
        self.stat_labels["avg_next_count"].configure(text=f"{data.get('avg_next_count', 0.0):.1f}")
        self.stat_labels["total_loot"].configure(
            text=f"O:{data.get('total_gold', 0):,} | E:{data.get('total_elixir', 0):,} | D:{data.get('total_dark', 0):,}"
        )
        self.stat_labels["stop_reason"].configure(text=str(data.get("stop_reason") or "—"))

        reasons = data.get("end_reasons", {})
        total_atk = max(1, int(data.get("total_attacks", 0)))
        lines = []
        if reasons:
            lines.append(f"{'end_reason':<28} {'ataques':>8} {'%':>7}")
            lines.append("-" * 46)
            for reason, cnt in reasons.items():
                pct = (cnt / total_atk) * 100.0
                lines.append(f"{reason:<28} {cnt:>8} {pct:>6.1f}%")
        else:
            lines.append("Sin ataques registrados aún.")

        self.end_reason_textbox.configure(state="normal")
        self.end_reason_textbox.delete("1.0", "end")
        self.end_reason_textbox.insert("1.0", "\n".join(lines))
        self.end_reason_textbox.configure(state="disabled")

    def destroy(self):
        self._is_active = False
        if getattr(self, "_poll_job", None) is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
        if getattr(self, "_metrics_job", None) is not None:
            try:
                self.after_cancel(self._metrics_job)
            except Exception:
                pass
        super().destroy()


def main():
    try:
        app = BotLauncherApp()
        app.mainloop()
    except Exception as e:
        log_gui_fatal_error(f"Excepción fatal en la aplicación GUI: {e}", e)
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(
                    0,
                    f"Error fatal iniciando ClashFarmerbot GUI:\n\n{e}\n\nRevisa logs/gui_error.log para más información.",
                    "ClashFarmerbot - Error de Arranque",
                    0x10,  # MB_ICONERROR
                )
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()

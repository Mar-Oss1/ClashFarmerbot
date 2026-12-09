"""
gui.py
Lanzador modular de ClashFarmerbot con CustomTkinter.
Conecta controles de sesión, filtros de búsqueda, estrategia, economía y flags
`perf.*` sobre config/settings.json sin editar JSON manualmente, y muestra
telemetría en vivo (ataques, botín acumulado, `⏱️ perf` y logs).
"""
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from typing import Callable, Optional

import customtkinter as ctk

from ui.components import (
    KpiCard,
    LabeledEntryRow,
    SectionCard,
    ToggleRow,
    format_perf_summary,
    parse_perf_line,
)
from ui.settings_store import (
    CONFIG_PATH,
    PERF_FLAG_KEYS,
    PROJECT_ROOT,
    load_settings_dict,
    parse_non_negative_int,
    sync_settings,
)
from ui.theme import (
    THEME,
    font_body,
    font_caption,
    font_mono,
    font_section,
    font_title,
)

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
            self.process = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as e:
            log_gui_fatal_error(f"Fallo al ejecutar subprocess.Popen con comando: {cmd}", e)
            if self._log_callback:
                self._log_callback(f"[ERROR] No se pudo lanzar el subproceso: {e}\n")
            return False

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
    """Interfaz gráfica modular de ClashFarmerbot con CustomTkinter."""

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
        self._perf_samples: list[dict] = []

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.title("ClashFarmerbot — Centro de Control")
        self.geometry("1040x820")
        self.minsize(880, 680)
        self.configure(fg_color=THEME.bg_canvas)

        self.settings = load_settings_dict(self.config_path)

        self._create_widgets()
        self._load_values_into_ui()
        self._poll_log_queue()
        self._schedule_metrics_refresh(delay_ms=250)

        self.protocol("WM_DELETE_WINDOW", self._on_closing)

    def _create_widgets(self):
        # 1. Header Global + Acciones de Sesión
        self.header_frame = ctk.CTkFrame(
            self,
            fg_color=THEME.bg_surface,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_md,
        )
        self.header_frame.pack(fill="x", padx=THEME.space_lg, pady=(THEME.space_md, THEME.space_sm))

        left_hdr = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        left_hdr.pack(side="left", padx=THEME.space_lg, pady=THEME.space_md)

        self.title_label = ctk.CTkLabel(
            left_hdr,
            text="⚡ CLASH FARMER BOT",
            font=font_title(),
            text_color=THEME.text_primary,
        )
        self.title_label.pack(anchor="w")
        ctk.CTkLabel(
            left_hdr,
            text="Panel de control, telemetría y tuning de rendimiento",
            font=font_caption(),
            text_color=THEME.text_muted,
        ).pack(anchor="w")

        right_hdr = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        right_hdr.pack(side="right", padx=THEME.space_lg, pady=THEME.space_md)

        self.status_badge = ctk.CTkLabel(
            right_hdr,
            text="● DETENIDO",
            text_color=THEME.error,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.status_badge.pack(side="left", padx=(0, THEME.space_md))

        self.save_btn = ctk.CTkButton(
            right_hdr,
            text="💾 Guardar Config",
            width=130,
            fg_color=THEME.accent_primary,
            hover_color=THEME.accent_hover,
            font=font_body(bold=True),
            command=self._on_save_clicked,
        )
        self.save_btn.pack(side="left", padx=(0, THEME.space_sm))

        self.start_btn = ctk.CTkButton(
            right_hdr,
            text="▶ INICIAR BOT",
            width=135,
            fg_color=THEME.success,
            hover_color=THEME.success_hover,
            font=font_body(bold=True),
            command=self._on_start_clicked,
        )
        self.start_btn.pack(side="left", padx=(0, THEME.space_sm))

        self.stop_btn = ctk.CTkButton(
            right_hdr,
            text="⏹ DETENER BOT",
            width=135,
            fg_color=THEME.error,
            hover_color=THEME.error_hover,
            font=font_body(bold=True),
            state="disabled",
            command=self._on_stop_clicked,
        )
        self.stop_btn.pack(side="left", padx=(0, THEME.space_sm))

        self.clear_btn = ctk.CTkButton(
            right_hdr,
            text="🗑 Limpiar",
            width=95,
            fg_color=THEME.neutral_btn,
            hover_color=THEME.neutral_btn_hover,
            font=font_body(),
            command=self._clear_logs,
        )
        self.clear_btn.pack(side="left")

        # 2. Franja de Telemetría Rápida y Resumen `⏱️ perf`
        self.telemetry_strip = ctk.CTkFrame(
            self,
            fg_color=THEME.bg_surface,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_md,
        )
        self.telemetry_strip.pack(fill="x", padx=THEME.space_lg, pady=(0, THEME.space_sm))
        self.telemetry_strip.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.session_kpi_attacks = KpiCard(self.telemetry_strip, "Ataques (sesión)", "0")
        self.session_kpi_attacks.grid(row=0, column=0, padx=(THEME.space_md, THEME.space_xs), pady=THEME.space_sm, sticky="ew")

        self.session_kpi_gold = KpiCard(self.telemetry_strip, "Oro acumulado", "0")
        self.session_kpi_gold.grid(row=0, column=1, padx=THEME.space_xs, pady=THEME.space_sm, sticky="ew")

        self.session_kpi_elixir = KpiCard(self.telemetry_strip, "Elixir acumulado", "0")
        self.session_kpi_elixir.grid(row=0, column=2, padx=THEME.space_xs, pady=THEME.space_sm, sticky="ew")

        self.session_kpi_dark = KpiCard(self.telemetry_strip, "Oscuro acumulado", "0")
        self.session_kpi_dark.grid(row=0, column=3, padx=(THEME.space_xs, THEME.space_md), pady=THEME.space_sm, sticky="ew")

        self.perf_summary_label = ctk.CTkLabel(
            self.telemetry_strip,
            text="⏱️ perf | Sin muestras en esta sesión aún",
            font=font_mono(11),
            text_color=THEME.text_secondary,
        )
        self.perf_summary_label.grid(
            row=1, column=0, columnspan=4, sticky="w", padx=THEME.space_md, pady=(0, THEME.space_sm)
        )

        # 3. Centro de Trabajo Modular (Configuración + Logs/Estadísticas)
        self.config_tabview = ctk.CTkTabview(
            self,
            fg_color=THEME.bg_surface,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_md,
            height=290,
        )
        self.config_tabview.pack(fill="x", padx=THEME.space_lg, pady=(0, THEME.space_sm))

        self.tab_search = self.config_tabview.add("🔍 Búsqueda y Objetivos")
        self.tab_strategy = self.config_tabview.add("⚔️ Estrategia y Despliegue")
        self.tab_perf = self.config_tabview.add("⚡ Rendimiento (perf.*)")

        self._build_search_tab(self.tab_search)
        self._build_strategy_tab(self.tab_strategy)
        self._build_perf_tab(self.tab_perf)

        # 4. Panel Inferior: Logs en Vivo y Estadísticas SQLite
        self.main_tabview = ctk.CTkTabview(
            self,
            fg_color=THEME.bg_surface,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_md,
        )
        self.main_tabview.pack(fill="both", expand=True, padx=THEME.space_lg, pady=(0, THEME.space_md))

        self.tab_logs = self.main_tabview.add("📜 Logs en Vivo")
        self.tab_stats = self.main_tabview.add("📊 Estadísticas")

        self._build_logs_tab(self.tab_logs)
        self._build_stats_tab(self.tab_stats)

    def _build_search_tab(self, parent):
        parent.grid_columnconfigure((0, 1), weight=1)

        card_targets = SectionCard(
            parent,
            "🎯 Recurso y Filtro de Aldeas",
            "Define qué botín priorizar y si se incluye el Town Hall.",
        )
        card_targets.grid(row=0, column=0, padx=(THEME.space_sm, THEME.space_xs), pady=THEME.space_sm, sticky="nsew")

        ctk.CTkLabel(card_targets.body, text="Recurso objetivo:", font=font_body(), text_color=THEME.text_secondary).pack(
            anchor="w", pady=(0, THEME.space_xs)
        )
        self.resource_menu = ctk.CTkSegmentedButton(card_targets.body, values=["all", "gold", "elixir", "dark"])
        self.resource_menu.pack(fill="x", pady=(0, THEME.space_md))

        self.th_switch = ctk.CTkCheckBox(
            card_targets.body,
            text="Incluir Town Hall como objetivo de botín",
            font=font_body(),
            text_color=THEME.text_primary,
        )
        self.th_switch.pack(anchor="w", pady=(0, THEME.space_sm))

        self.search_only_switch = ctk.CTkSwitch(
            card_targets.body,
            text="Modo Solo Búsqueda (debug.search_only)",
            font=font_body(),
            text_color=THEME.text_primary,
            progress_color=THEME.warning,
        )
        self.search_only_switch.pack(anchor="w", pady=(THEME.space_xs, 0))

        card_thresh = SectionCard(
            parent,
            "💰 Umbrales Mínimos de Botín",
            "Criterios mínimos y número de condiciones requeridas para atacar.",
        )
        card_thresh.grid(row=0, column=1, padx=(THEME.space_xs, THEME.space_sm), pady=THEME.space_sm, sticky="nsew")

        gold_row = LabeledEntryRow(card_thresh.body, "Oro mínimo:", placeholder="700000")
        gold_row.pack(fill="x", pady=THEME.space_xs)
        self.entry_gold = gold_row.entry

        elixir_row = LabeledEntryRow(card_thresh.body, "Elixir mínimo:", placeholder="700000")
        elixir_row.pack(fill="x", pady=THEME.space_xs)
        self.entry_elixir = elixir_row.entry

        dark_row = LabeledEntryRow(card_thresh.body, "Oscuro mínimo:", placeholder="7000")
        dark_row.pack(fill="x", pady=THEME.space_xs)
        self.entry_dark = dark_row.entry

        cond_row = ctk.CTkFrame(card_thresh.body, fg_color="transparent")
        cond_row.pack(fill="x", pady=(THEME.space_sm, 0))
        ctk.CTkLabel(
            cond_row, text="Condiciones mínimas (1-3):", font=font_body(), text_color=THEME.text_secondary
        ).pack(side="left", padx=(0, THEME.space_md))
        self.conditions_menu = ctk.CTkSegmentedButton(cond_row, values=["1", "2", "3"], width=150)
        self.conditions_menu.pack(side="right")

    def _build_strategy_tab(self, parent):
        parent.grid_columnconfigure((0, 1), weight=1)

        card_strat = SectionCard(
            parent,
            "⚔️ Estrategia, Economía y Sesión",
            "Selector de ejército y límites de ejecución.",
        )
        card_strat.grid(row=0, column=0, padx=(THEME.space_sm, THEME.space_xs), pady=THEME.space_sm, sticky="nsew")

        ctk.CTkLabel(card_strat.body, text="Ejército activo:", font=font_body(), text_color=THEME.text_secondary).pack(
            anchor="w", pady=(0, THEME.space_xs)
        )
        self.strategy_menu = ctk.CTkOptionMenu(card_strat.body, values=["sneaky_farming", "edrag_rush"])
        self.strategy_menu.pack(fill="x", pady=(0, THEME.space_md))

        self.wall_upgrade_switch = ctk.CTkSwitch(
            card_strat.body,
            text="Mejora automática de muros (wall_upgrade_enabled)",
            font=font_body(),
            text_color=THEME.text_primary,
        )
        self.wall_upgrade_switch.pack(anchor="w", pady=(0, THEME.space_sm))

        self.event_spam_switch = ctk.CTkSwitch(
            card_strat.body,
            text="Modo Evento (event_spam_mode)",
            font=font_body(),
            text_color=THEME.text_primary,
        )
        self.event_spam_switch.pack(anchor="w", pady=(0, THEME.space_md))

        max_atk_row = LabeledEntryRow(card_strat.body, "Máx ataques (0 = ∞):", placeholder="0", entry_width=90)
        max_atk_row.pack(fill="x", pady=THEME.space_xs)
        self.entry_max_attacks = max_atk_row.entry

        max_dur_row = LabeledEntryRow(card_strat.body, "Máx duración min (0 = ∞):", placeholder="0", entry_width=90)
        max_dur_row.pack(fill="x", pady=THEME.space_xs)
        self.entry_max_duration = max_dur_row.entry

        card_ops = SectionCard(
            parent,
            "🎛️ Ajustes Operativos de Despliegue",
            "Controla uso de héroes, rompemuros, hechizos y paneo panorámico.",
        )
        card_ops.grid(row=0, column=1, padx=(THEME.space_xs, THEME.space_sm), pady=THEME.space_sm, sticky="nsew")

        heroes_row = ToggleRow(card_ops.body, "Desplegar héroes de vanguardia (use_heroes)")
        heroes_row.pack(fill="x", pady=THEME.space_xs)
        self.use_heroes_switch = heroes_row.switch

        swb_row = ToggleRow(card_ops.body, "Usar Súper Rompemuros (use_super_wall_breakers)")
        swb_row.pack(fill="x", pady=THEME.space_xs)
        self.use_swb_switch = swb_row.switch

        spells_row = ToggleRow(card_ops.body, "Usar hechizos Jump / Haste / Rage (use_spells)")
        spells_row.pack(fill="x", pady=THEME.space_xs)
        self.use_spells_switch = spells_row.switch

        pan_row = ToggleRow(card_ops.body, "Activar paneo de flancos (enable_camera_pan)")
        pan_row.pack(fill="x", pady=THEME.space_xs)
        self.camera_pan_switch = pan_row.switch

    def _build_perf_tab(self, parent):
        parent.grid_columnconfigure((0, 1), weight=1)

        card_cv = SectionCard(
            parent,
            "⚡ Optimizaciones CV y Toques (F1–F3)",
            "Flags validados en vivo sin alterar reglas de negocio.",
        )
        card_cv.grid(row=0, column=0, padx=(THEME.space_sm, THEME.space_xs), pady=THEME.space_sm, sticky="nsew")

        card_ort = SectionCard(
            parent,
            "🧠 Inferencia y Concurrencia",
            "Control de caché de máscaras ONNX y paralelismo.",
        )
        card_ort.grid(row=0, column=1, padx=(THEME.space_xs, THEME.space_sm), pady=THEME.space_sm, sticky="nsew")

        self.perf_switches: dict[str, ctk.CTkSwitch] = {}
        perf_specs = [
            (
                card_cv.body,
                "cache_cv_ops",
                "Memoizar camera_shift y máscaras CV (cache_cv_ops)",
                "Caché LRU(8) por fingerprint y máscara binaria precomputada.",
            ),
            (
                card_cv.body,
                "fast_select",
                "Selección y paneos rápidos ADB (fast_select)",
                "Usa fast_tap y swipe_abs sin d.shell.",
            ),
            (
                card_cv.body,
                "shift_pyramid",
                "MatchTemplate piramidal 0.5x (shift_pyramid)",
                "Reduce el costo de cv.camera_shift con refinamiento ±2 px.",
            ),
            (
                card_ort.body,
                "dz_reuse_mask",
                "Reutilizar last_mask en DeployZone (dz_reuse_mask)",
                "Evita re-inferencia ONNX sobre el mismo frame en get_boundary_polygons.",
            ),
            (
                card_ort.body,
                "parallel_perception",
                "Percepción paralela (parallel_perception)",
                "Recomendado mantener en OFF en CPUs con pocos P-cores.",
            ),
        ]
        for container, key, label, desc in perf_specs:
            row = ToggleRow(container, label, desc)
            row.pack(fill="x", pady=THEME.space_xs)
            self.perf_switches[key] = row.switch

    def _build_logs_tab(self, parent):
        self.log_textbox = ctk.CTkTextbox(
            parent,
            wrap="char",
            font=font_mono(12),
            fg_color=THEME.bg_canvas,
            text_color=THEME.text_primary,
        )
        self.log_textbox.pack(fill="both", expand=True, padx=THEME.space_sm, pady=THEME.space_sm)
        self.log_textbox.configure(state="disabled")

    def _build_stats_tab(self, parent):
        stats_toolbar = ctk.CTkFrame(parent, fg_color="transparent")
        stats_toolbar.pack(fill="x", padx=THEME.space_sm, pady=(THEME.space_sm, THEME.space_xs))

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
            fg_color=THEME.neutral_btn,
            hover_color=THEME.neutral_btn_hover,
            command=self._refresh_metrics_async,
        )
        self.refresh_stats_btn.pack(side="right")

        kpi_grid = ctk.CTkFrame(parent, fg_color=THEME.bg_surface_alt, corner_radius=THEME.radius_sm)
        kpi_grid.pack(fill="x", padx=THEME.space_sm, pady=THEME.space_xs)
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
            cell.grid(row=r, column=c, padx=THEME.space_sm, pady=THEME.space_xs, sticky="ew")
            ctk.CTkLabel(cell, text=title, font=font_caption(), text_color=THEME.text_muted).pack(anchor="w")
            val_lbl = ctk.CTkLabel(cell, text="0", font=font_section(), text_color=THEME.text_primary)
            val_lbl.pack(anchor="w")
            self.stat_labels[key] = val_lbl

        ctk.CTkLabel(
            parent,
            text="📋 Desglose por motivo de cierre (end_reason):",
            font=font_body(bold=True),
            text_color=THEME.text_secondary,
        ).pack(anchor="w", padx=THEME.space_md, pady=(THEME.space_xs, 2))

        self.end_reason_textbox = ctk.CTkTextbox(
            parent,
            height=95,
            wrap="none",
            font=font_mono(12),
            fg_color=THEME.bg_canvas,
            text_color=THEME.text_primary,
        )
        self.end_reason_textbox.pack(fill="both", expand=True, padx=THEME.space_sm, pady=(0, THEME.space_sm))
        self.end_reason_textbox.configure(state="disabled")

    @staticmethod
    def _set_switch(widget, enabled: bool) -> None:
        if enabled:
            widget.select()
        else:
            widget.deselect()

    @staticmethod
    def _set_entry(entry: ctk.CTkEntry, value: str) -> None:
        entry.delete(0, "end")
        entry.insert(0, value)

    def _load_values_into_ui(self):
        """Carga la configuración actual en todos los widgets de la GUI."""
        econ = self.settings.get("economy", {})
        self._set_switch(
            self.wall_upgrade_switch,
            bool(econ.get("wall_upgrade_enabled", econ.get("enable_wall_upgrade", False))),
        )

        loot = self.settings.get("loot_criteria", {})
        atk = self.settings.get("attack", {})
        target_res = loot.get("target_resource", atk.get("target_resource", "all"))
        self.resource_menu.set(target_res if target_res in ["all", "gold", "elixir", "dark"] else "all")

        self._set_switch(self.th_switch, bool(loot.get("include_town_hall", atk.get("include_town_hall", True))))
        self._set_switch(self.search_only_switch, bool(self.settings.get("debug", {}).get("search_only", False)))

        self._set_entry(self.entry_gold, str(loot.get("min_gold", 700000)))
        self._set_entry(self.entry_elixir, str(loot.get("min_elixir", 700000)))
        self._set_entry(self.entry_dark, str(loot.get("min_dark_elixir", 7000)))
        cond_req = parse_non_negative_int(loot.get("conditions_required", 2), 2, minimum=1, maximum=3)
        self.conditions_menu.set(str(cond_req))

        atk_strat = atk.get("attack_strategy", "sneaky_farming")
        self.strategy_menu.set(atk_strat if atk_strat in ["sneaky_farming", "edrag_rush"] else "sneaky_farming")
        self._set_switch(self.event_spam_switch, bool(atk.get("event_spam_mode", False)))
        self._set_switch(self.use_heroes_switch, bool(atk.get("use_heroes", True)))
        self._set_switch(self.use_swb_switch, bool(atk.get("use_super_wall_breakers", True)))
        self._set_switch(self.use_spells_switch, bool(atk.get("use_spells", True)))
        self._set_switch(self.camera_pan_switch, bool(atk.get("enable_camera_pan", True)))

        limits = self.settings.get("session_limits", {})
        self._set_entry(self.entry_max_attacks, str(limits.get("max_attacks", 0)))
        self._set_entry(self.entry_max_duration, str(limits.get("max_duration_min", 0)))

        perf = self.settings.get("perf", {})
        for key, sw in self.perf_switches.items():
            self._set_switch(sw, bool(perf.get(key, False)))

    def _get_current_ui_values(self) -> dict:
        """Obtiene y valida los valores actualmente ingresados en la interfaz."""
        return {
            "wall_upgrade_enabled": bool(self.wall_upgrade_switch.get()),
            "target_resource": self.resource_menu.get() or "all",
            "include_town_hall": bool(self.th_switch.get()),
            "search_only": bool(self.search_only_switch.get()),
            "min_gold": parse_non_negative_int(self.entry_gold.get(), 700000, minimum=0),
            "min_elixir": parse_non_negative_int(self.entry_elixir.get(), 700000, minimum=0),
            "min_dark": parse_non_negative_int(self.entry_dark.get(), 7000, minimum=0),
            "conditions_required": parse_non_negative_int(self.conditions_menu.get(), 2, minimum=1, maximum=3),
            "attack_strategy": self.strategy_menu.get() or "sneaky_farming",
            "event_spam_mode": bool(self.event_spam_switch.get()),
            "max_attacks": parse_non_negative_int(self.entry_max_attacks.get(), 0, minimum=0),
            "max_duration_min": parse_non_negative_int(self.entry_max_duration.get(), 0, minimum=0),
            "use_heroes": bool(self.use_heroes_switch.get()),
            "use_super_wall_breakers": bool(self.use_swb_switch.get()),
            "use_spells": bool(self.use_spells_switch.get()),
            "enable_camera_pan": bool(self.camera_pan_switch.get()),
            "perf_flags": {k: bool(self.perf_switches[k].get()) for k in PERF_FLAG_KEYS},
        }

    def _save_ui_to_settings(self) -> dict:
        ui_vals = self._get_current_ui_values()
        self.settings = sync_settings(
            config_path=self.config_path,
            wall_upgrade_enabled=ui_vals["wall_upgrade_enabled"],
            target_resource=ui_vals["target_resource"],
            include_town_hall=ui_vals["include_town_hall"],
            min_gold=ui_vals["min_gold"],
            min_elixir=ui_vals["min_elixir"],
            min_dark=ui_vals["min_dark"],
            attack_strategy=ui_vals["attack_strategy"],
            event_spam_mode=ui_vals["event_spam_mode"],
            conditions_required=ui_vals["conditions_required"],
            search_only=ui_vals["search_only"],
            max_attacks=ui_vals["max_attacks"],
            max_duration_min=ui_vals["max_duration_min"],
            use_heroes=ui_vals["use_heroes"],
            use_super_wall_breakers=ui_vals["use_super_wall_breakers"],
            use_spells=ui_vals["use_spells"],
            enable_camera_pan=ui_vals["enable_camera_pan"],
            perf_flags=ui_vals["perf_flags"],
        )
        return ui_vals

    def _on_save_clicked(self):
        """Guarda manualmente la configuración actual sin arrancar el bot."""
        try:
            ui_vals = self._save_ui_to_settings()
            self._append_log(
                f"[GUI] 💾 Configuración guardada: resource={ui_vals['target_resource']} | "
                f"estrategia={ui_vals['attack_strategy']} | "
                f"perf={sum(1 for v in ui_vals['perf_flags'].values() if v)}/{len(PERF_FLAG_KEYS)} activos\n"
            )
        except Exception as e:
            log_gui_fatal_error(f"Error guardando settings.json en _on_save_clicked: {e}", e)
            self._append_log(f"[GUI] ❌ Error guardando settings.json: {e}\n")

    def _on_start_clicked(self):
        """Sincroniza configuración en settings.json y arranca el subproceso."""
        if self.controller.is_running:
            return

        try:
            ui_vals = self._save_ui_to_settings()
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

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_badge.configure(text="● EJECUTANDO", text_color=THEME.success)

        try:
            success = self.controller.start(
                log_callback=self._queue_log,
                exit_callback=self._on_process_exited,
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
        self.status_badge.configure(text="● DETENIDO", text_color=THEME.error)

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
        """Inserta texto en la caja de texto, actualiza resumen `⏱️ perf` y hace scroll al final."""
        parsed = parse_perf_line(text)
        if parsed is not None:
            self._perf_samples.append(parsed)
            if hasattr(self, "perf_summary_label"):
                self.perf_summary_label.configure(text=f"⏱️ perf | {format_perf_summary(self._perf_samples)}")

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
        """Renderiza el diccionario de métricas en la franja superior y en Estadísticas."""
        if not getattr(self, "_is_active", True) or not hasattr(self, "stat_labels"):
            return
        if metrics:
            self._latest_metrics = metrics

        session_data = (self._latest_metrics or {}).get("session", {})
        if hasattr(self, "session_kpi_attacks"):
            self.session_kpi_attacks.set_value(str(session_data.get("total_attacks", 0)))
            self.session_kpi_gold.set_value(f"{session_data.get('total_gold', 0):,}")
            self.session_kpi_elixir.set_value(f"{session_data.get('total_elixir', 0):,}")
            self.session_kpi_dark.set_value(f"{session_data.get('total_dark', 0):,}")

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
                    0x10,
                )
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()

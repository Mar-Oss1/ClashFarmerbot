"""
ui/components.py
Componentes reutilizables en CustomTkinter y utilidades de parseo para la UI.
"""
import re
import statistics
from typing import Optional

import customtkinter as ctk

from ui.theme import THEME, font_body, font_caption, font_kpi, font_section

_PERF_TOTAL_RE = re.compile(r"⏱️\s*perf\s*\|\s*total=([0-9]+(?:\.[0-9]+)?)s(?:\s*\|\s*(.*))?")


def parse_perf_line(line: str) -> Optional[dict]:
    """Extrae `total_sec` y tramos principales desde una línea `⏱️ perf | total=...`."""
    match = _PERF_TOTAL_RE.search(line or "")
    if not match:
        return None
    try:
        total_sec = float(match.group(1))
    except ValueError:
        return None
    tail = (match.group(2) or "").strip()
    top_spans = [seg.strip() for seg in tail.split("|") if seg.strip()][:4]
    return {
        "total_sec": total_sec,
        "summary": " | ".join(top_spans),
        "raw": line.strip(),
    }


def format_perf_summary(samples: list[dict]) -> str:
    """Genera resumen compacto con último `total` y mediana p50 de la sesión."""
    if not samples:
        return "Sin muestras ⏱️ perf aún"
    latest = samples[-1]
    totals = [s["total_sec"] for s in samples]
    p50 = statistics.median(totals)
    head = f"Último: {latest['total_sec']:.2f}s | p50: {p50:.2f}s (n={len(samples)})"
    if latest.get("summary"):
        return f"{head} — {latest['summary']}"
    return head


class SectionCard(ctk.CTkFrame):
    """Tarjeta contenedora con título, subtítulo opcional y espaciado consistente."""

    def __init__(self, master, title: str, subtitle: str = "", **kwargs):
        super().__init__(
            master,
            fg_color=THEME.bg_surface,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_md,
            **kwargs,
        )
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=THEME.space_lg, pady=(THEME.space_md, THEME.space_xs))

        ctk.CTkLabel(
            header,
            text=title,
            font=font_section(),
            text_color=THEME.text_primary,
        ).pack(anchor="w")

        if subtitle:
            ctk.CTkLabel(
                header,
                text=subtitle,
                font=font_caption(),
                text_color=THEME.text_muted,
            ).pack(anchor="w", pady=(2, 0))

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=THEME.space_lg, pady=(THEME.space_xs, THEME.space_md))


class KpiCard(ctk.CTkFrame):
    """Tarjeta compacta para métricas numéricas con tipografía tabular."""

    def __init__(self, master, label: str, initial: str = "0", **kwargs):
        super().__init__(
            master,
            fg_color=THEME.bg_surface_alt,
            border_color=THEME.border_subtle,
            border_width=1,
            corner_radius=THEME.radius_sm,
            **kwargs,
        )
        ctk.CTkLabel(
            self,
            text=label,
            font=font_caption(),
            text_color=THEME.text_muted,
        ).pack(anchor="w", padx=THEME.space_md, pady=(THEME.space_sm, 0))

        self.value_label = ctk.CTkLabel(
            self,
            text=initial,
            font=font_kpi(),
            text_color=THEME.text_primary,
        )
        self.value_label.pack(anchor="w", padx=THEME.space_md, pady=(2, THEME.space_sm))

    def set_value(self, text: str, color: Optional[str] = None) -> None:
        if color:
            self.value_label.configure(text=text, text_color=color)
        else:
            self.value_label.configure(text=text)


class LabeledEntryRow(ctk.CTkFrame):
    """Fila alineada con etiqueta, campo numérico y pista opcional."""

    def __init__(
        self,
        master,
        label: str,
        placeholder: str = "",
        hint: str = "",
        entry_width: int = 140,
        **kwargs,
    ):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            self,
            text=label,
            font=font_body(),
            text_color=THEME.text_secondary,
        ).grid(row=0, column=0, sticky="w", padx=(0, THEME.space_md))

        self.entry = ctk.CTkEntry(
            self,
            width=entry_width,
            placeholder_text=placeholder,
            fg_color=THEME.bg_canvas,
            border_color=THEME.border_strong,
            text_color=THEME.text_primary,
        )
        self.entry.grid(row=0, column=1, sticky="ew")

        if hint:
            ctk.CTkLabel(
                self,
                text=hint,
                font=font_caption(),
                text_color=THEME.text_muted,
            ).grid(row=0, column=2, sticky="e", padx=(THEME.space_sm, 0))


class ToggleRow(ctk.CTkFrame):
    """Fila con switch y descripción auxiliar opcional."""

    def __init__(self, master, label: str, description: str = "", **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.switch = ctk.CTkSwitch(
            self,
            text=label,
            font=font_body(bold=bool(description)),
            text_color=THEME.text_primary,
            progress_color=THEME.accent_primary,
        )
        self.switch.pack(anchor="w")
        if description:
            ctk.CTkLabel(
                self,
                text=description,
                font=font_caption(),
                text_color=THEME.text_muted,
            ).pack(anchor="w", padx=(44, 0), pady=(2, 0))

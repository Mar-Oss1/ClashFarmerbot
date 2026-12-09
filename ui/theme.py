"""
ui/theme.py
Tokens semánticos de diseño, paleta, espaciado y tipografía para ClashFarmerbot UI.
"""
from dataclasses import dataclass
import customtkinter as ctk


@dataclass(frozen=True)
class ThemeTokens:
    # Superficies
    bg_canvas: str = "#0F141B"
    bg_surface: str = "#161D27"
    bg_surface_alt: str = "#1C2532"
    bg_muted: str = "#222D3D"

    # Bordes
    border_subtle: str = "#2A3648"
    border_strong: str = "#3B4C66"

    # Texto
    text_primary: str = "#F1F5F9"
    text_secondary: str = "#B6C2D2"
    text_muted: str = "#7E8DA3"

    # Acentos y estados semánticos
    accent_primary: str = "#2563EB"
    accent_hover: str = "#1D4ED8"
    success: str = "#22C55E"
    success_hover: str = "#16A34A"
    warning: str = "#F59E0B"
    error: str = "#EF4444"
    error_hover: str = "#DC2626"
    neutral_btn: str = "#334155"
    neutral_btn_hover: str = "#475569"

    # Escala de espaciado (múltiplos de 4/8)
    space_xs: int = 4
    space_sm: int = 8
    space_md: int = 12
    space_lg: int = 16
    space_xl: int = 24
    radius_sm: int = 6
    radius_md: int = 10


THEME = ThemeTokens()


def font_title() -> ctk.CTkFont:
    return ctk.CTkFont(size=19, weight="bold")


def font_section() -> ctk.CTkFont:
    return ctk.CTkFont(size=13, weight="bold")


def font_body(bold: bool = False) -> ctk.CTkFont:
    return ctk.CTkFont(size=12, weight="bold" if bold else "normal")


def font_caption() -> ctk.CTkFont:
    return ctk.CTkFont(size=11)


def font_kpi() -> ctk.CTkFont:
    return ctk.CTkFont(family="Consolas", size=15, weight="bold")


def font_mono(size: int = 12) -> ctk.CTkFont:
    return ctk.CTkFont(family="Consolas", size=size)

"""Design tokens, QSS builder, and native window chrome for Manga Remake UI."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

from PyQt6.QtGui import QGuiApplication, QIcon

UI_FONT = "'Microsoft YaHei UI', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
MONO_FONT = "'Consolas', 'Menlo', 'DejaVu Sans Mono', monospace"


@dataclass(frozen=True)
class Palette:
    bg_chrome: str
    bg_app: str
    bg_panel: str
    bg_card: str
    bg_hover: str
    bg_input: str
    border: str
    border_row: str
    checkbox_bg: str
    checkbox_border: str
    checkbox_border_hover: str
    text_main: str
    text_muted: str
    text_subtle: str
    accent: str
    accent_hover: str
    accent_text: str
    accent_text_fg: str
    danger: str
    danger_hover: str
    danger_text: str
    heat_high_bg: str
    heat_high_text: str
    heat_mid_bg: str
    heat_mid_text: str
    heat_low_bg: str
    heat_low_text: str
    mask_overlay: str
    tooltip_bg: str
    tooltip_border: str
    tooltip_text: str

    @property
    def primary(self) -> str:
        """Darker fill for small white labels. Keep the original accent for indicators."""
        return {"#3b82f6": "#2563eb", "#8b5cf6": "#7c3aed", "#0284c7": "#0369a1", "#059669": "#047857"}.get(
            self.accent, self.accent
        )


DARK_PALETTE = Palette(
    bg_chrome="#0f0f10",
    bg_app="#0f0f10",
    bg_panel="#171719",
    bg_card="#171719",
    bg_hover="#222225",
    bg_input="#222225",
    border="#242428",
    border_row="#242428",
    checkbox_bg="#222228",
    checkbox_border="#71717a",
    checkbox_border_hover="#a1a1aa",
    text_main="#fafafa",
    text_muted="#a1a1aa",
    text_subtle="#71717a",
    accent="#3b82f6",
    accent_hover="#2563eb",
    accent_text="#ffffff",
    accent_text_fg="#60a5fa",
    danger="#dc2626",
    danger_hover="#b91c1c",
    danger_text="#ffffff",
    heat_high_bg="#162922",
    heat_high_text="#6ee7b7",
    heat_mid_bg="#2b2316",
    heat_mid_text="#fcd34d",
    heat_low_bg="#2c1a1d",
    heat_low_text="#fda4af",
    mask_overlay="rgba(239,68,68,115)",
    tooltip_bg="#18181b",
    tooltip_border="#3f3f46",
    tooltip_text="#f4f4f5",
)

LIGHT_PALETTE = Palette(
    bg_chrome="#f5f5f7",
    bg_app="#f5f5f7",
    bg_panel="#ffffff",
    bg_card="#ffffff",
    bg_hover="#efeff1",
    bg_input="#efeff1",
    border="#e5e7eb",
    border_row="#e5e7eb",
    checkbox_bg="#f4f4f6",
    checkbox_border="#6b7280",
    checkbox_border_hover="#374151",
    text_main="#111827",
    text_muted="#4b5563",
    text_subtle="#8e95a2",
    accent="#3b82f6",
    accent_hover="#2563eb",
    accent_text="#ffffff",
    accent_text_fg="#2563eb",
    danger="#dc2626",
    danger_hover="#b91c1c",
    danger_text="#ffffff",
    heat_high_bg="#dcfce7",
    heat_high_text="#146c36",
    heat_mid_bg="#fef3c7",
    heat_mid_text="#9a4508",
    heat_low_bg="#fee2e2",
    heat_low_text="#b91c1c",
    mask_overlay="rgba(239,68,68,115)",
    tooltip_bg="#18181b",
    tooltip_border="#3f3f46",
    tooltip_text="#f4f4f5",
)

ACCENT_PRESETS: dict[str, dict[str, tuple[str, str, str]]] = {
    "blue": {
        "dark": ("#3b82f6", "#2563eb", "#60a5fa"),
        "light": ("#3b82f6", "#2563eb", "#2563eb"),
    },
    "iris": {
        "dark": ("#8b5cf6", "#6d28d9", "#a78bfa"),
        "light": ("#7c3aed", "#6d28d9", "#6d28d9"),
    },
    "sky": {
        "dark": ("#0284c7", "#0369a1", "#38bdf8"),
        "light": ("#0284c7", "#0369a1", "#0369a1"),
    },
    "jade": {
        "dark": ("#059669", "#047857", "#34d399"),
        "light": ("#059669", "#047857", "#047857"),
    },
}


def get_palette(theme: str = "dark", accent: str = "blue") -> Palette:
    """Return a Palette for the given theme mode and accent preset."""
    mode = theme if theme in ("dark", "light") else "dark"
    base = DARK_PALETTE if mode == "dark" else LIGHT_PALETTE
    preset = ACCENT_PRESETS.get(accent, ACCENT_PRESETS["blue"])
    accent_hex, hover_hex, fg_hex = preset[mode]
    return replace(base, accent=accent_hex, accent_hover=hover_hex, accent_text_fg=fg_hex)


def _qss_base(p: Palette, f_xs: int, f_sm: int, f_xl: int) -> str:
    return f"""
    QMainWindow {{
        background-color: {p.bg_app};
        color: {p.text_main};
    }}
    QWidget {{
        color: {p.text_main};
        font-family: {UI_FONT};
        font-size: {f_xs}px;
    }}
    QFrame#chrome {{
        background-color: {p.bg_chrome};
    }}
    QFrame#panel {{
        background-color: {p.bg_panel};
        border: 1px solid {p.border};
        border-radius: 14px;
    }}
    QFrame#card {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 12px;
    }}
    QScrollArea, QScrollArea > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}
    QLabel {{
        background: transparent;
    }}
    QLabel#pageTitle {{
        font-size: {f_xl}px;
        font-weight: 700;
        color: {p.text_main};
    }}
    QLabel#sectionTitle {{
        font-size: {f_xs}px;
        font-weight: 600;
        color: {p.text_muted};
    }}
    QLabel#subTitle {{
        font-size: {f_sm}px;
        font-weight: 600;
        color: {p.text_main};
    }}
    QLabel#muted {{
        color: {p.text_muted};
    }}
    QLabel#subtle {{
        color: {p.text_subtle};
    }}
    QLabel#mono {{
        font-family: {MONO_FONT};
    }}
    """


def _qss_buttons(p: Palette, f_xs: int) -> str:
    hover_neutral = "#2c2c30" if p.bg_app == "#0f0f10" else "#e4e4e7"
    return f"""
    QPushButton {{
        background-color: {p.bg_hover};
        color: {p.text_main};
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: {f_xs}px;
    }}
    QPushButton:hover {{
        background-color: {hover_neutral};
    }}
    QPushButton:pressed {{
        background-color: {p.bg_panel};
        border-color: {p.border};
    }}
    QPushButton[variant="primary"], QPushButton[active="true"] {{
        background-color: {p.primary};
        color: {p.accent_text};
        border: 1px solid {p.accent};
        font-weight: 600;
    }}
    QPushButton[variant="primary"]:hover, QPushButton[active="true"]:hover {{
        background-color: {p.accent_hover};
        border-color: {p.accent_text_fg};
    }}
    QPushButton[variant="danger"] {{
        background-color: {p.danger};
        color: {p.danger_text};
        border: 1px solid {p.danger};
        font-weight: 600;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {p.danger_hover};
        border-color: {p.danger_hover};
    }}
    QPushButton[variant="ghost"] {{
        background-color: transparent;
        color: {p.text_muted};
        border: 1px solid transparent;
    }}
    QPushButton[variant="ghost"]:hover {{
        background-color: {p.bg_hover};
        color: {p.text_main};
    }}
    QPushButton[variant="compact"] {{
        background-color: {p.bg_panel};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 4px 8px;
    }}
    QPushButton[variant="compact"]:hover {{
        background-color: {p.bg_hover};
    }}
    QPushButton:disabled {{
        color: {p.text_subtle};
        background-color: {p.bg_panel};
        border-color: {p.border};
    }}
    """


def _qss_inputs(p: Palette) -> str:
    return f"""
    QLineEdit, QSpinBox, QDoubleSpinBox, QKeySequenceEdit {{
        background-color: {p.bg_input};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 5px 10px;
        selection-background-color: {p.primary};
        selection-color: {p.accent_text};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QKeySequenceEdit:focus {{
        border-color: {p.accent};
    }}
    QSpinBox[stepper="true"]::up-button,
    QSpinBox[stepper="true"]::down-button,
    QDoubleSpinBox[stepper="true"]::up-button,
    QDoubleSpinBox[stepper="true"]::down-button {{
        width: 0px;
        height: 0px;
        border: none;
    }}
    QComboBox {{
        background-color: {p.bg_panel};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 5px 24px 5px 10px;
    }}
    QComboBox:hover, QComboBox:on, QComboBox:focus {{
        border-color: {p.accent};
    }}
    QComboBox::drop-down {{
        border: none;
        background: transparent;
        width: 20px;
        subcontrol-origin: padding;
        subcontrol-position: center right;
    }}
    QComboBox::down-arrow {{
        image: none;
        border: none;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.bg_card};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 4px;
        outline: 0;
        selection-background-color: {p.bg_hover};
        selection-color: {p.accent_text_fg};
    }}
    QComboBox QAbstractItemView::item {{
        padding: 6px 10px;
        border-radius: 5px;
    }}
    QComboBox QAbstractItemView::item:hover {{
        background-color: {p.bg_hover};
    }}
    """


def _qss_views_and_bars(p: Palette, f_xs: int) -> str:
    handle_bg = "rgba(161, 161, 170, 96)" if p.bg_app == "#0f0f10" else "rgba(75, 85, 99, 96)"
    handle_hover = p.text_muted
    return f"""
    QTableView, QListView {{
        background-color: {p.bg_panel};
        alternate-background-color: {p.bg_panel};
        color: {p.text_main};
        border: none;
        outline: 0;
        selection-background-color: {p.bg_hover};
        selection-color: {p.text_main};
    }}
    QTableView::item, QListView::item {{
        border: none;
    }}
    QHeaderView::section {{
        background-color: {p.bg_panel};
        color: {p.text_muted};
        font-size: {f_xs}px;
        font-weight: 600;
        padding: 8px 12px;
        border: none;
        border-bottom: 1px solid {p.border};
    }}
    QScrollBar:vertical {{
        background-color: {p.bg_chrome};
        width: 14px;
        margin: 0px;
        border-left: 1px solid {p.border};
    }}
    QScrollBar::handle:vertical {{
        background-color: {handle_bg};
        min-height: 48px;
        border-radius: 4px;
        margin: 3px;
    }}
    QScrollBar::handle:vertical:hover {{
        background-color: {handle_hover};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        height: 0px;
        background: none;
        border: none;
    }}
    QScrollBar:horizontal {{
        background-color: {p.bg_chrome};
        height: 14px;
        margin: 0px;
        border-top: 1px solid {p.border};
    }}
    QScrollBar::handle:horizontal {{
        background-color: {handle_bg};
        min-width: 48px;
        border-radius: 4px;
        margin: 3px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background-color: {handle_hover};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        width: 0px;
        background: none;
        border: none;
    }}
    """


def _qss_overlays(p: Palette, f_xs: int) -> str:
    return f"""
    QMenu {{
        background-color: {p.bg_panel};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 12px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {p.bg_hover};
        color: {p.accent_text_fg};
    }}
    QToolTip {{
        background-color: {p.tooltip_bg};
        color: {p.tooltip_text};
        border: 1px solid {p.tooltip_border};
        border-radius: 6px;
        padding: 5px 9px;
        font-size: {f_xs}px;
    }}
    QMessageBox, QDialog {{
        background-color: {p.bg_panel};
        color: {p.text_main};
    }}
    QProgressBar {{
        background-color: {p.bg_panel};
        border: none;
        border-radius: 2px;
        min-height: 4px;
        max-height: 4px;
    }}
    QProgressBar::chunk {{
        background-color: {p.accent};
        border-radius: 2px;
    }}
    """


def build_stylesheet(palette: Palette, zoom: float = 1.0) -> str:
    """Build the complete application QSS stylesheet scaled by zoom."""
    scale = max(0.75, float(zoom))
    f_xs = max(11, round(12 * scale))
    f_sm = max(13, round(14 * scale))
    f_xl = max(18, round(20 * scale))
    return "\n".join((
        _qss_base(palette, f_xs, f_sm, f_xl),
        _qss_buttons(palette, f_xs),
        _qss_inputs(palette),
        _qss_views_and_bars(palette, f_xs),
        _qss_overlays(palette, f_xs),
        # High-density bars have fixed physical roles even at large text zoom.
        f"""
        QFrame#statusBar QWidget, QFrame#editorQueueHeader QWidget,
        QFrame#editorToolbar QWidget, QFrame#editorWell QLabel,
        QFrame#subToolbar QWidget, CandidateDrawer QPushButton {{
            font-size: {min(f_xs, 13)}px;
        }}
        QFrame#editorToolbar QLabel#subTitle {{ font-size: {min(f_sm, 16)}px; }}
        QFrame#statusBar QWidget {{ font-size: 12px; }}
        """,
    ))


def apply_native_titlebar(window, dark: bool) -> None:
    """Apply Windows DWM immersive dark mode attribute to a top-level window."""
    if sys.platform != "win32" or window is None or QGuiApplication.platformName() != "windows":
        return
    from ..storage.files import log
    try:
        import ctypes

        hwnd = int(window.winId())
        if not hwnd:
            return
        value = ctypes.c_int(1 if dark else 0)
        dwmapi = ctypes.windll.dwmapi
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
            if res == 0:
                break
        log("info" if res == 0 else "warning", "native_titlebar", dark=dark, result=res)
    except (OSError, AttributeError) as exc:
        log("warning", "native_titlebar_failed", reason=type(exc).__name__)


def app_icon() -> QIcon:
    """Load the bundled application icon with PNG fallback."""
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    for name in ("app-icon.ico", "app-icon.png"):
        path = assets_dir / name
        if path.is_file():
            return QIcon(str(path))
    return QIcon()

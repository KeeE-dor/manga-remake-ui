"""Design tokens, QSS builder, and native window chrome for Manga Remake UI."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication, QIcon

UI_FAMILIES = ("Inter", "Segoe UI", "Source Han Sans SC", "Noto Sans CJK SC",
               "Microsoft YaHei UI", "PingFang SC")
UI_FONT = ", ".join(f"'{family}'" for family in UI_FAMILIES) + ", sans-serif"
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
    def dark(self) -> bool:
        return self.bg_app == DARK_PALETTE.bg_app

    @property
    def selected_bg(self) -> str:
        return "#3b151e" if self.accent == CORAL else self.bg_hover

    @property
    def primary(self) -> str:
        """Button and badge fill paired with accent_text."""
        return {"#3b82f6": "#2563eb", "#8b5cf6": "#7c3aed", "#0284c7": "#0369a1", "#059669": "#047857"}.get(
            self.accent, self.accent
        )


CORAL = "#ef7b8a"

DARK_PALETTE = Palette(
    bg_chrome="#110d0e",
    bg_app="#000000",
    bg_panel="#0b0b0b",
    bg_card="#0e0d0d",
    bg_hover="#211e1f",
    bg_input="#242424",
    border="#292627",
    border_row="#242222",
    checkbox_bg="#161414",
    checkbox_border="#807b7c",
    checkbox_border_hover="#afa9aa",
    text_main="#f3f1f1",
    text_muted="#b0aaab",
    text_subtle="#938e8f",
    accent=CORAL,
    accent_hover="#ff929e",
    accent_text="#2c0b12",
    accent_text_fg="#ffc2cb",
    danger="#dc2626",
    danger_hover="#b91c1c",
    danger_text="#ffffff",
    heat_high_bg="#162922",
    heat_high_text="#53d6a0",
    heat_mid_bg="#2b2316",
    heat_mid_text="#e9b872",
    heat_low_bg="#2c1a1d",
    heat_low_text="#f07878",
    mask_overlay="rgba(239,68,68,115)",
    tooltip_bg="#1d191a",
    tooltip_border="#403839",
    tooltip_text="#f3f1f1",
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
    "coral": {
        "dark": (CORAL, DARK_PALETTE.accent_hover, DARK_PALETTE.accent_text_fg),
        "light": ("#b02f49", "#94263d", "#982b42"),
    },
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


def resolve_theme(theme: str = "dark") -> str:
    """Resolve 'dark', 'light', or 'system' to an effective palette mode."""
    if theme in ("dark", "light"):
        return theme
    if theme == "system":
        app = QGuiApplication.instance()
        if app is not None:
            try:
                if app.styleHints().colorScheme() == Qt.ColorScheme.Light:
                    return "light"
            except AttributeError:
                pass
        return "dark"
    return "dark"


def get_palette(theme: str = "dark", accent: str | None = None) -> Palette:
    """Return a Palette for the given theme mode and accent preset."""
    mode = resolve_theme(theme)
    base = DARK_PALETTE if mode == "dark" else LIGHT_PALETTE
    default = "coral" if mode == "dark" else "blue"
    preset = ACCENT_PRESETS.get(accent or default, ACCENT_PRESETS[default])
    accent_hex, hover_hex, fg_hex = preset[mode]
    return replace(base, accent=accent_hex, accent_hover=hover_hex, accent_text_fg=fg_hex,
                   accent_text=DARK_PALETTE.accent_text if accent_hex == CORAL else "#ffffff")


def _qss_base(p: Palette, f_xs: int, f_setting: int, f_xl: int) -> str:
    return f"""
    QMainWindow {{
        background-color: {p.bg_app};
        color: {p.text_main};
    }}
    QWidget {{
        color: {p.text_main};
        font-family: {UI_FONT};
        font-size: {f_xs}px;
        font-weight: 400;
    }}
    QFrame#chrome {{
        background-color: {p.bg_chrome};
    }}
    QFrame#panel {{
        background-color: {p.bg_panel};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}
    QFrame#card {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 8px;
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
        color: {p.text_main};
    }}
    QLabel#sectionTitle {{
        font-size: {f_xs}px;
        color: {p.text_muted};
    }}
    QLabel#settingLabel, QLabel#subTitle {{
        font-size: {f_setting}px;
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
    hover_neutral = "#322b2c" if p.dark else "#e4e4e7"
    return f"""
    QPushButton {{
        background-color: {p.bg_hover};
        color: {p.text_main};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 6px 12px;
        font-size: {f_xs}px;
        outline: none;
    }}
    QToolButton, QCheckBox, QRadioButton {{
        outline: none;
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
    }}
    QPushButton[variant="primary"]:hover, QPushButton[active="true"]:hover {{
        background-color: {p.accent_hover};
        border-color: {p.accent_text_fg};
    }}
    QPushButton[variant="danger"] {{
        background-color: {p.danger};
        color: {p.danger_text};
        border: 1px solid {p.danger};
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
        padding: 4px 8px;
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
        background-color: {p.bg_input if p.dark else p.bg_panel};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 4px 24px 4px 8px;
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
        selection-background-color: {p.selected_bg};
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
    handle_bg = "rgba(176, 170, 171, 96)" if p.dark else "rgba(75, 85, 99, 96)"
    handle_hover = p.text_muted
    return f"""
    QTableView, QListView {{
        background-color: {p.bg_panel};
        alternate-background-color: {p.bg_panel};
        color: {p.text_main};
        border: none;
        outline: 0;
        selection-background-color: {p.selected_bg};
        selection-color: {p.text_main};
    }}
    QTableView::item, QListView::item {{
        border: none;
    }}
    QHeaderView::section {{
        background-color: {p.bg_panel};
        color: {p.text_muted};
        font-size: {f_xs}px;
        font-weight: 400;
        padding: 8px 12px;
        border: none;
        border-bottom: 1px solid {p.border};
    }}
    QScrollBar:vertical {{
        background-color: {p.bg_chrome};
        width: 14px;
        margin: 0px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background-color: {handle_bg};
        min-height: 48px;
        border: none;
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
        border: none;
    }}
    QScrollBar::handle:horizontal {{
        background-color: {handle_bg};
        min-width: 48px;
        border: none;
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
        background-color: {p.selected_bg};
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


def _qss_settings(p: Palette, scale: float) -> str:
    f_hero = max(18, round(20 * scale))
    f_group = max(13, round(15 * scale))
    f_row = max(12, round(13 * scale))
    f_desc = max(12, round(12 * scale))
    f_ctl = max(12, round(13 * scale))
    field_bg = "#141315" if p.dark else "#ffffff"
    field_hover_border = "#3d393b" if p.dark else "#cbd5e1"
    btn_bg = "#171618" if p.dark else "#f8fafc"
    btn_hover = "#232124" if p.dark else "#eff1f5"
    return f"""
    QFrame#settingsHeader {{
        background-color: {p.bg_app};
        border: none;
        border-bottom: 1px solid {p.border};
    }}
    QLabel#settingsHeroTitle {{
        font-size: {f_hero}px;
        font-weight: 500;
        color: {p.text_main};
    }}
    QLabel#settingsHeroSub {{
        font-size: {f_ctl}px;
        color: {p.text_muted};
    }}
    QLabel#settingsGroupTitle {{
        font-size: {f_group}px;
        font-weight: 400;
        color: {p.text_main};
    }}
    QLabel#settingRowTitle {{
        font-size: {f_row}px;
        font-weight: 400;
        color: {p.text_main};
    }}
    QLabel#settingRowTitle:disabled {{
        color: {p.text_subtle};
    }}
    QLabel#settingRowDesc {{
        font-size: {f_desc}px;
        color: {"#b8b6bc" if p.dark else "#556070"};
    }}
    QLabel#settingRowDesc:disabled {{
        color: {p.text_subtle};
    }}
    QFrame#settingCard[spacious="true"] QComboBox {{
        background-color: {field_bg};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 8px 34px 8px 14px;
        min-height: 22px;
        font-size: {f_ctl}px;
    }}
    QFrame#settingCard[spacious="true"] QComboBox:disabled {{
        color: {p.text_subtle};
        background-color: {"#101012" if p.dark else "#f4f4f6"};
        border-color: {p.border_row};
    }}
    QFrame#settingCard[spacious="true"] QComboBox:hover {{
        border-color: {field_hover_border};
    }}
    QFrame#settingCard[spacious="true"] QComboBox:focus {{
        border-color: {p.border};
    }}
    QFrame#settingCard[spacious="true"] QComboBox:on {{
        border-color: {p.accent};
    }}
    QFrame#settingCard[spacious="true"] QKeySequenceEdit,
    QFrame#settingCard[spacious="true"] QLineEdit {{
        background-color: {field_bg};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 7px 12px;
        min-height: 22px;
        font-size: {f_ctl}px;
    }}
    QFrame#settingCard[spacious="true"] QKeySequenceEdit:hover,
    QFrame#settingCard[spacious="true"] QLineEdit:hover {{
        border-color: {field_hover_border};
    }}
    QFrame#settingCard[spacious="true"] QKeySequenceEdit:focus,
    QFrame#settingCard[spacious="true"] QLineEdit:focus {{
        border-color: {p.accent};
    }}
    QFrame#settingCard[spacious="true"] QPushButton {{
        background-color: {btn_bg};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 7px 16px;
        font-size: {f_ctl}px;
    }}
    QFrame#settingCard[spacious="true"] QPushButton:hover {{
        background-color: {btn_hover};
        border-color: {field_hover_border};
    }}
    QFrame#settingCard[spacious="true"] QPushButton[variant="compact"] {{
        padding: 7px 12px;
    }}
    """


def build_stylesheet(palette: Palette, zoom: float = 1.0) -> str:
    """Build the complete application QSS stylesheet scaled by zoom."""
    scale = max(0.75, float(zoom))
    f_xs = max(11, round(13 * scale))
    f_setting = max(12, round(13 * scale))
    f_xl = max(16, round(18 * scale))
    return "\n".join((
        _qss_base(palette, f_xs, f_setting, f_xl),
        _qss_buttons(palette, f_xs),
        _qss_inputs(palette),
        _qss_views_and_bars(palette, f_xs),
        f"QTableView QHeaderView::section {{ font-size: {f_setting}px; font-weight: 400; }}",
        _qss_overlays(palette, f_xs),
        _qss_settings(palette, scale),
        # High-density bars have fixed physical roles even at large text zoom.
        f"""
        QFrame#statusBar QWidget, QFrame#editorQueueHeader QWidget,
        QFrame#editorToolbar QWidget, QFrame#editorWell QLabel,
        QFrame#subToolbar QWidget, CandidateDrawer QPushButton {{
            font-size: {min(f_xs, 13)}px;
        }}
        QFrame#editorToolbar QLabel#subTitle {{ font-size: {min(f_setting, 16)}px; }}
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

"""Fixed 176px navigation sidebar with drag-and-drop folder cards."""
from __future__ import annotations

import math
from typing import Callable

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QFrame, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .anim import AnimationDriver
from .theme import DARK_PALETTE, Palette
from .widgets import FolderCard, NavButton

Translator = Callable[[str, str], str]

_NAV_ITEMS = (
    ("重嵌", "Remake"),
    ("编辑", "Editor"),
    ("设置", "Settings"),
    ("流水线", "Pipeline"),
)

_FOLDER_SPECS = (
    (("底图", "Base"), ("选底图", "Select Base")),
    (("汉化", "Trans"), ("选汉化", "Select Trans")),
    (("输出", "Output"), ("选输出", "Select Output")),
)


class Folder(QLineEdit):
    """Line edit accepting dropped directory paths."""

    folderDropped = pyqtSignal(str)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if not urls or not urls[0].isLocalFile():
            return
        self.folderDropped.emit(urls[0].toLocalFile())
        event.acceptProposedAction()


class SidebarWidget(QFrame):
    """176px fixed navigation rail with bottom MRP trigger and folder cards."""

    tabSelected = pyqtSignal(int)
    openMrpRequested = pyqtSignal()
    pickFolderRequested = pyqtSignal(int)

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self._current_tab = 0
        self._driver: AnimationDriver | None = None
        self._anim_pos = 0.0

        self.setObjectName("sidebar")
        self.setFixedWidth(176)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(8)

        self.nav_buttons: list[NavButton] = []
        for idx, (cn, en) in enumerate(_NAV_ITEMS):
            btn = NavButton(self._tr(cn, en), self._palette, self, managed_indicator=True)
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_nav_clicked(i))
            layout.addWidget(btn)
            self.nav_buttons.append(btn)

        layout.addStretch(1)

        self.open_mrp_btn = QPushButton(self._tr("打开 MRP", "Open MRP"), self)
        self.open_mrp_btn.setProperty("variant", "ghost")
        self.open_mrp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_mrp_btn.clicked.connect(self.openMrpRequested.emit)
        layout.addWidget(self.open_mrp_btn)

        self._divider = QFrame(self)
        self._divider.setFixedHeight(1)
        layout.addWidget(self._divider)

        self.paths: list[Folder] = []
        self.folder_cards: list[FolderCard] = []
        for idx in range(len(_FOLDER_SPECS)):
            edit = Folder(self)
            edit.hide()
            card = FolderCard(self._palette, self)
            card.clicked.connect(lambda i=idx: self.pickFolderRequested.emit(i))
            card.folderDropped.connect(edit.folderDropped)
            edit.textChanged.connect(lambda _text, i=idx: self._sync_card(i))
            layout.addWidget(card)
            self.paths.append(edit)
            self.folder_cards.append(card)
            self._sync_card(idx)

        self.set_current_tab(0)
        self.apply_palette(self._palette)

    def _on_nav_clicked(self, idx: int) -> None:
        self.set_current_tab(idx)
        self.tabSelected.emit(idx)

    def _sync_card(self, idx: int) -> None:
        (prefix_cn, prefix_en), (empty_cn, empty_en) = _FOLDER_SPECS[idx]
        card = self.folder_cards[idx]
        card.set_path(
            self._tr(prefix_cn, prefix_en),
            self.paths[idx].text(),
            self._tr(empty_cn, empty_en),
        )
        card.apply_palette(self._palette)

    def bind_driver(self, driver: AnimationDriver | None) -> None:
        if self._driver is driver:
            return
        if self._driver is not None:
            try:
                self._driver.frameAdvanced.disconnect(self._on_anim_frame)
            except TypeError:
                pass
        self._driver = driver
        if driver is not None:
            driver.anim.sidebar_tab.snap(float(self._current_tab))
            self._anim_pos = float(self._current_tab)
            driver.frameAdvanced.connect(self._on_anim_frame)
            self.update()

    def _on_anim_frame(self) -> None:
        if self._driver is None:
            return
        pos = self._driver.anim.sidebar_tab.pos
        if abs(pos - self._anim_pos) > 1e-4:
            self._anim_pos = pos
            self.update()

    def set_current_tab(self, idx: int) -> None:
        if not (0 <= idx < len(self.nav_buttons)):
            return
        changed = idx != self._current_tab
        self._current_tab = idx
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == idx)
        if self._driver is not None:
            self._driver.set_sidebar_target(idx)
            self._anim_pos = self._driver.anim.sidebar_tab.pos
        else:
            self._anim_pos = float(idx)
        if changed or self._driver is None:
            self.update()

    def _pill_rect(self) -> QRectF | None:
        if not self.nav_buttons:
            return None
        last = len(self.nav_buttons) - 1
        pos = self._anim_pos
        clamped = max(0.0, min(float(last), pos))
        lo = int(math.floor(clamped))
        hi = min(last, lo + 1)
        frac = clamped - lo
        g_lo = self.nav_buttons[lo].geometry()
        g_hi = self.nav_buttons[hi].geometry()
        stride = (
            float(self.nav_buttons[1].y() - self.nav_buttons[0].y())
            if len(self.nav_buttons) > 1
            else 44.0
        )
        if pos < 0.0:
            pill_y = g_lo.y() + pos * stride
        elif pos > last:
            pill_y = g_hi.y() + (pos - last) * stride
        else:
            pill_y = g_lo.y() + (g_hi.y() - g_lo.y()) * frac
        return QRectF(float(g_lo.x()), float(pill_y), float(g_lo.width()), float(g_lo.height()))

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        pill = self._pill_rect()
        if pill is None or pill.width() <= 0 or pill.height() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._palette.bg_hover))
        painter.drawRoundedRect(pill, 8.0, 8.0)
        bar_y = pill.y() + (pill.height() - 16.0) / 2.0
        painter.setBrush(QColor(self._palette.accent))
        painter.drawRoundedRect(QRectF(pill.x() + 8.0, bar_y, 3.0, 16.0), 2.0, 2.0)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#sidebar {{ background-color: {palette.bg_chrome}; "
            f"border-right: 1px solid {palette.border}; }}"
        )
        self._divider.setStyleSheet(
            f"background-color: {palette.border}; border: none;"
        )
        for btn in self.nav_buttons:
            btn.apply_palette(palette)
        for card in self.folder_cards:
            card.apply_palette(palette)

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        for btn, (cn, en) in zip(self.nav_buttons, _NAV_ITEMS):
            btn.setText(tr(cn, en))
        self.open_mrp_btn.setText(tr("打开 MRP", "Open MRP"))
        for idx in range(len(self.folder_cards)):
            self._sync_card(idx)

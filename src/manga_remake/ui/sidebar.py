"""Fixed 176px navigation sidebar with drag-and-drop folder cards."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QLineEdit, QPushButton, QVBoxLayout, QWidget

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

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if not urls or not urls[0].isLocalFile():
            return
        path = Path(urls[0].toLocalFile())
        if path.is_dir():
            self.setText(str(path))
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

        self.setObjectName("sidebar")
        self.setFixedWidth(176)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(8)

        self.nav_buttons: list[NavButton] = []
        for idx, (cn, en) in enumerate(_NAV_ITEMS):
            btn = NavButton(self._tr(cn, en), self._palette, self)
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
            card.folderDropped.connect(edit.setText)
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

    def set_current_tab(self, idx: int) -> None:
        self._current_tab = idx
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == idx)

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

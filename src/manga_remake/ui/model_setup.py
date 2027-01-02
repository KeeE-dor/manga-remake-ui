"""Portable first-run and settings model manager."""
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QLockFile, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QProgressBar, QPushButton, QVBoxLayout,
)

from ..inference.device import emit_inference_log
from ..inference.downloader import build_mirror_candidates
from ..inference.manifest import load_models_manifest
from ..inference.model_transfer import Cancelled, check_files, transfer
from ..inference.startup import probe_acceleration
from .theme import app_icon


class ModelJob(QThread):
    state = pyqtSignal(str, str)
    progress = pyqtSignal(str, int)
    note = pyqtSignal(str)

    def __init__(self, dialog, names, folder, mirrors, full):
        super().__init__(dialog)
        self.root, self.specs = dialog.root, dialog.specs
        self.startup = dialog.startup
        self.names, self.folder, self.mirrors = names, folder, mirrors
        self.full = full
        self.states = {}
        self.error = self.cpu_reason = ""
        self.ready = False

    def _one(self, name):
        spec = self.specs[name]
        if self.folder:
            src = self.folder / name
            if not src.exists():
                src = self.folder / "models" / name
            if not src.is_file():
                raise OSError("目录中未找到该文件")
            sources = [src]
        else:
            sources = build_mirror_candidates(name, mirror_bases=self.mirrors)
        started = last = monotonic()
        initial = None

        def update(done, total):
            nonlocal last, initial
            now = monotonic()
            if initial is None:
                initial = done
            if now - last < .12 and done < total:
                return
            last = now
            speed = max(0, done - initial) / max(now - started, .001)
            eta = f" · 约 {(total - done) / speed:.0f} 秒" if speed and done < total else ""
            self.progress.emit(f"{name} · {speed / 2**20:.1f} MiB/s{eta}", int(done * 100 / total))

        self.note.emit(f"正在获取 {name}")
        self.state.emit(name, "导入中" if self.folder else "下载中")
        transfer(self.root / name, spec, sources, progress=update, cancelled=self.isInterruptionRequested)
        self.state.emit(name, "已就绪")

    def run(self):
        lock = QLockFile(str(self.root / ".install.lock"))
        lock.setStaleLockTime(0)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not lock.tryLock(0):
                raise OSError("模型目录无法写入或其他窗口正在安装模型")
            errors = []
            for name in self.names:
                if self.isInterruptionRequested():
                    raise Cancelled()
                try:
                    self._one(name)
                except Cancelled:
                    raise
                except Exception as exc:
                    errors.append(f"{name} · {exc}")
                    self.state.emit(name, "未安装")
            self.note.emit("正在核对模型文件…")
            self.states = check_files(self.root, self.specs, full=self.full, report=self.state.emit,
                                      cancelled=self.isInterruptionRequested)
            self.error = "\n".join(errors)
            self.ready = all(v == "已就绪" for v in self.states.values())
            if self.ready and self.startup:
                self.note.emit("正在检查推理设备…")
                self.cpu_reason = probe_acceleration(self.root)
        except Cancelled:
            self.ready = False
            self.error = "已取消。再次下载时会尝试续传。"
        except Exception as exc:
            self.error = str(exc)
            emit_inference_log("error", "model_setup_failed", reason=type(exc).__name__)
        finally:
            if lock.isLocked():
                lock.unlock()


class ModelDialog(QDialog):
    def __init__(self, root, parent=None, *, startup=False):
        super().__init__(parent)
        self.root, self.startup = Path(root), startup
        self.specs = load_models_manifest()
        self.job = None
        self.cpu_reason = ""
        self.labels, self.buttons = {}, []
        self.states = {}
        self.setWindowTitle("Manga Remake · 模型管理")
        self.setWindowIcon(app_icon())
        self.setMinimumWidth(620)
        self.setStyleSheet("""
            QDialog { background:#20222b; color:#f6f6fa; }
            QLabel { color:#eeeff5; background:transparent; }
            QPushButton,QLineEdit { background:#333642; color:#fafafa; border:1px solid #434756;
                border-radius:6px; padding:7px 12px; }
            QPushButton:hover { border-color:#ff8292; }
            QPushButton#primary { background:#ff8695; color:#22191f; font-weight:600; }
            QPushButton:disabled { color:#898d99; background:#30313a; }
            QProgressBar { border:none; background:#373946; border-radius:3px; }
            QProgressBar::chunk { background:#ff8695; border-radius:3px; }
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 22, 24, 22)
        box.setSpacing(14)
        title = QLabel("准备模型" if startup else "模型管理")
        title.setStyleSheet("font-size:21px; font-weight:600")
        box.addWidget(title)
        hint = QLabel("点击「下载缺失模型」可直接自动下载全部 6 个必需模型（支持断点续传）；也可导入本地目录或填写自定义 HTTPS 镜像。\n"
                      "仅安装通过 SHA-256 校验的文件。")
        hint.setWordWrap(True)
        box.addWidget(hint)
        grid = QGridLayout()
        grid.setVerticalSpacing(6)
        for row, (name, spec) in enumerate(self.specs.items()):
            grid.addWidget(QLabel(name), row, 0)
            grid.addWidget(QLabel(f"{spec.size / 2**20:,.1f} MiB"), row, 1)
            label = QLabel("待检查")
            self.labels[name] = label
            grid.addWidget(label, row, 2)
            button = self._button("下载", lambda _, n=name: self.start([n]))
            grid.addWidget(button, row, 3)
        box.addLayout(grid)
        self.mirror = QLineEdit()
        self.mirror.setPlaceholderText("可选 · HTTPS 模型目录，多个地址用分号隔开")
        box.addWidget(self.mirror)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        box.addWidget(self.bar)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.note)
        row = QHBoxLayout()
        row.addWidget(self._button("重新校验", lambda: self.start([], full=True)))
        row.addWidget(self._button("导入文件夹", self._import))
        row.addStretch()
        self.cancel = QPushButton("取消")
        self.cancel.clicked.connect(self.reject)
        row.addWidget(self.cancel)
        primary = self._button("下载缺失模型", lambda: self.start(self._missing()))
        primary.setObjectName("primary")
        row.addWidget(primary)
        box.addLayout(row)
        self.start([], full=not startup)

    def _button(self, text, callback):
        btn = QPushButton(text)
        btn.setAutoDefault(False)
        btn.clicked.connect(callback)
        self.buttons.append(btn)
        return btn

    def _missing(self):
        return [n for n in self.specs if self.states.get(n) != "已就绪"]

    def _import(self):
        path = QFileDialog.getExistingDirectory(self, "选择包含模型文件的目录")
        if path:
            self.start(self._missing(), Path(path))

    def start(self, names, folder=None, full=False):
        if self.job:
            return
        for btn in self.buttons:
            btn.setEnabled(False)
        self.mirror.setEnabled(False)
        self.cancel.setText("取消")
        self.bar.setRange(0, 0)
        self.note.setText("正在准备…")
        mirrors = [v.strip() for v in self.mirror.text().split(";") if v.strip()]
        self.job = ModelJob(self, names, folder, mirrors, full)
        self.job.state.connect(self._state)
        self.job.progress.connect(self._progress)
        self.job.note.connect(self.note.setText)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _state(self, name, text):
        self.labels[name].setText(text)
        self.labels[name].setStyleSheet("color:#84dcae" if text == "已就绪" else "color:#ffc48a")

    def _progress(self, text, value):
        self.note.setText(text)
        self.bar.setRange(0, 100)
        self.bar.setValue(value)

    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.states = job.states
        self.cpu_reason = job.cpu_reason
        for name in self.specs:
            self._state(name, self.states.get(name, "待检查"))
        for btn in self.buttons:
            btn.setEnabled(True)
        self.mirror.setEnabled(True)
        self.cancel.setText("退出" if self.startup else "关闭")
        self.bar.setRange(0, 100)
        self.bar.setValue(int(100 * (1 - len(self._missing()) / len(self.specs))))
        self.note.setText(job.error or ("模型已就绪" if job.ready else f"还有 {len(self._missing())} 个模型需要安装"))
        if job.ready and self.startup and not job.isInterruptionRequested():
            self.accept()

    def reject(self):
        if self.job:
            self.job.requestInterruption()
            self.note.setText("正在取消，请等待当前操作结束…")
            return
        super().reject()

    def closeEvent(self, event):
        if self.job:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


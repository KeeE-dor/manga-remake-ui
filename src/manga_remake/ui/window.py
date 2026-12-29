"""Manga Remake · desktop workbench."""
from collections import Counter, deque
from pathlib import Path
import sys
from time import monotonic

from PyQt6.QtCore import Qt, QSortFilterProxyModel, QTimer, QSize
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLineEdit, QPushButton, QLabel, QTableView, QFileDialog, QHeaderView,
                             QAbstractItemView, QScrollArea, QStackedWidget, QMessageBox, QCheckBox,
                             QSplitter, QDockWidget, QListView)
from ..application.batch import preflight
from ..application.flow import Flow
from ..editor import Document
from ..domain.types import PageLayers
from .editor import Editor, read_document
from ..application.workflow import save_state, match_state
from ..domain.errors import EngineError
from ..storage.files import settings, log
from .model import Pairs, Tasks, Preferences
from .controls import Controls, combo, read
from .table import Candidates, Table, qimage


def button(label, action, primary=False):
    btn = QPushButton(label)
    btn.clicked.connect(lambda: action())
    if primary:
        btn.setObjectName("main")
    return btn


def row(layout, *widgets):
    bar = QHBoxLayout()
    layout.addLayout(bar)
    for widget in widgets:
        bar.addWidget(widget)


def scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


class Folder(QLineEdit):
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = Path(event.mimeData().urls()[0].toLocalFile())
        if path.is_dir():
            self.setText(str(path))
            event.acceptProposedAction()


class Window(Editor,QMainWindow):
    def __init__(self, path, models=None):
        super().__init__()
        self.prefs = Preferences(path)
        self.tasks = Tasks(models)
        self.queue = deque()
        self.retry_batch = None
        self.seq = 0
        self.flow = Flow()
        self.pairs = Pairs()
        self.last = self.frame = self.result = None
        self.task_errors = {}
        self.identity = self.preview_key = None
        self.inspecting = False
        self.setWindowTitle("Manga Remake   /   Studio")
        self.resize(1140,780)
        self.style_ui()
        self.stack = QStackedWidget()
        self.shell()
        self.home()
        self.editor()
        self.configure(self.prefs.cfg,self.prefs.ui)
        for key,func in (("preview",self.preview),("export",self.export),("match",self.match)):
            shortcut = QShortcut(QKeySequence(read(self.controls.desktop[key])),self)
            shortcut.activated.connect(lambda f=func: f() if self.stack.currentIndex()!=2 else None)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(40)
        self.say(self.trx("选择底图与顶图目录，或拖放至输入框","Choose or drop base and translation folders"))

    def trx(self, cn, en):
        return en if self.prefs.ui.get("language") == "en" else cn

    def style_ui(self):
        accent = {"jade":"#65d9b2","iris":"#b8abff","sky":"#83caff"}.get(self.prefs.ui.get("color"),"#65d9b2")
        self.zoom = self.prefs.ui.get("zoom",100)/100
        self.setStyleSheet("""
        QWidget {background:#14181f;color:#e2e8ef;font-family:'Microsoft YaHei UI';font-size:FONTpx}
        QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QKeySequenceEdit {background:#202631;border:1px solid #353c48;
            border-radius:5px;padding:5px;selection-background-color:#426b84}
        QTableView {background:#191e26;alternate-background-color:#1c222c;border:0;selection-background-color:#334859}
        QHeaderView::section {background:#252c37;color:#b1bfcd;padding:7px;border:0}
        QPushButton {background:#293340;padding:7px 10px;border-radius:6px}
        QPushButton:hover {background:#3a495c}
        QPushButton#main {background:ACCENT;color:#101921;font-weight:bold}
        QPushButton:disabled {color:#79828e;background:#222933}
        QLabel#brand {color:ACCENT;font-weight:bold}
        QScrollArea {border:0}
        QGroupBox {border:1px solid #343e4c;border-radius:8px;margin-top:16px;padding-top:12px}
        QGroupBox::title {color:ACCENT;subcontrol-origin:margin;left:10px}
        """.replace("FONT",str(round(13*self.zoom))).replace("ACCENT",accent))

    def shell(self):
        tr = self.trx
        wrap = QWidget()
        self.setCentralWidget(wrap)
        outer = QVBoxLayout(wrap)
        split = QSplitter()
        outer.addWidget(split,1)
        nav = QWidget()
        box = QVBoxLayout(nav)
        brand = QLabel("MANGA  /  02")
        brand.setObjectName("brand")
        box.addWidget(brand)
        for i,label in enumerate(tr(["重嵌","编辑 · 预览","设置"],["Match","Inspect","Settings"])):
            box.addWidget(button(label,lambda idx=i:self.stack.setCurrentIndex(idx)))
        box.addStretch()
        box.addWidget(button(tr("打开 MRP","Open MRP"),self.open_file))
        split.addWidget(scroll(nav))
        split.addWidget(self.stack)
        split.setSizes([145,990])
        split.setStretchFactor(1,1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setMaximumHeight(90)
        self.stop = button(tr("取消","Cancel"),self.tasks.cancel)
        self.stop.setEnabled(False)
        row(outer,self.info,button(tr("暂停 / 继续","Pause / Resume"),self.pause),button(tr("详情","Details"),self.details),self.stop)

    def home(self):
        tr = self.trx
        home = QWidget()
        box = QVBoxLayout(home)
        cfg, ui = self.prefs.cfg, self.prefs.ui
        self.paths = []
        for i, path in enumerate((cfg.matching.raw_dir,cfg.matching.candidate_dir,cfg.output.output_root)):
            field = Folder(path or "")
            self.paths.append(field)
            label = tr(("底图","顶图","输出"),("Base","Translation","Output"))[i]
            field.setPlaceholderText(label)
            row(box,field,button(label+" …",lambda f=field:self.pick(f)))
        self.strategy = combo(list(zip(tr(["按名称","按顺序","模型"],["Name","Order","Model"]),
                                       ["name","order","model"])), ui.get("strategy","name"))
        self.split = QCheckBox(tr("拆页","Split"))
        self.split.setChecked(ui.get("split",False))
        self.find = QLineEdit()
        self.find.setPlaceholderText(tr("筛选路径或状态","Filter path or state"))
        self.match_btn = button(tr("开始配对","Match"), self.match, True)
        row(box,self.strategy,self.split,self.match_btn,self.find)
        self.grid(box)
        self.recalc = combo([("重新对齐","align.geometry"),("重生成蒙版","mask.coverage"),
                             ("重新合成","blend.soft_alpha")],"mask.coverage")
        row(box,self.recalc,button(tr("重算","Recompute"),lambda:self.preview(read(self.recalc))),
            button(tr("重试失败页","Retry failed"),self.retry),
            button(tr("清缓存","Clear cache"),self.clear_cache))
        self.drawer()
        row(box,button(tr("候选与换配","Candidates"),self.show_choices),
            button(tr("锁定","Pin"),lambda:self.choose("lock")),
            button(tr("解锁","Unlock"),lambda:self.choose("unlock")),
            button(tr("排除","Exclude"),lambda:self.choose("exclude")))
        self.export_btn = button(tr("导出选中页","Export page"),self.export,True)
        row(box,button(tr("保存配对","Save plan"),self.save_plan),button(tr("预览","Preview"),self.preview),
            self.export_btn,button(tr("导出全部","Export all"),lambda:self.export(True)))
        self.stack.addWidget(scroll(home))
        for field in self.paths[:2]:
            field.textChanged.connect(self.invalidate)
        self.split.toggled.connect(self.invalidate)

    def grid(self, box):
        self.table = QTableView()
        self.table.setMinimumSize(390,215)
        self.model = Table(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterKeyColumn(-1)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.find.textChanged.connect(self.proxy.setFilterFixedString)
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(-1, Qt.SortOrder.AscendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setDefaultSectionSize(round(78*self.zoom))
        self.table.setIconSize(QSize(68,68))
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        head = self.table.horizontalHeader()
        head.setMinimumSectionSize(90)
        for i in (0,1):
            head.setSectionResizeMode(i,QHeaderView.ResizeMode.Stretch)
        for i in (2,3):
            head.resizeSection(i,round(130*self.zoom))
        self.table.doubleClicked.connect(lambda:self.preview())
        self.table.selectionModel().currentChanged.connect(self.selection_changed)
        box.addWidget(self.table,1)

    def selection_changed(self):
        self.populate()
        index = self.current()
        if self.identity and (index < 0 or self.pairs.rows[index].raw.page_id != self.identity):
            self.clear_preview()

    def configure(self, cfg, ui):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.controls = Controls(cfg,ui,self.trx)
        row(layout,button(self.trx("导入设置副本","Import copy"),self.import_file),
            button(self.trx("保存设置","Save settings"),self.save,True))
        layout.addWidget(scroll(self.controls))
        if self.stack.count() == 3:
            old = self.stack.widget(2)
            self.stack.removeWidget(old)
            old.deleteLater()
        self.stack.addWidget(scroll(panel))
        for (group, _), field in self.controls.fields.items():
            if group in ("align", "mask", "resource"):
                field_signal = next(getattr(field, attr) for attr in
                                    ("currentIndexChanged", "toggled", "valueChanged") if hasattr(field, attr))
                field_signal.connect(self.render_options_changed)

    def render_options_changed(self):
        if self.identity:
            self.clear_preview()

    def state_text(self, state):
        return self.trx(dict(excluded="已排除",confirmed="已配对",needs_review="需复核",unmatched="未匹配",
                             rejected="已拒绝",cancelled="已取消",failed="失败",completed="已完成",
                             reused="已复用",conflict="冲突",ready="待处理",resume="待恢复").get(state,state),state)

    def say(self, message):
        self.message = str(message)
        self.info.setText(self.message[:140])
        self.info.setToolTip(self.message)

    def details(self):
        dialog = QMessageBox(self)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(self.message)
        if self.result:
            dialog.setDetailedText("\n".join(str(r) for r in self.result["rows"]))
        dialog.exec()

    def pick(self, field):
        path = QFileDialog.getExistingDirectory(self)
        if path:
            field.setText(path)

    def pause(self):
        if self.tasks.current and self.tasks.current[0]=="export":
            self.flow.toggle()

    def clear_cache(self):
        def clear(w,*args):
            from ..pipeline.cache import BoundedMemoryCache
            w.close()
            w.runner.cache = BoundedMemoryCache()
            self.model.disk.clear()
        self.submit("clear",clear,lambda _:self.model.reset_pages())

    def clear_preview(self):
        self.seq += 1
        self.stash()
        self.frame = self.identity = self.preview_key = None
        self.canvas.attach(None)
        self.title.clear()
        self.inspecting = False

    @staticmethod
    def preview_signature(pair, cfg):
        return (pair.raw, pair.top, pair.decision.excluded, cfg.align, cfg.mask, cfg.resource)

    def invalidate(self):
        if self.tasks.current and self.tasks.current[0] in ("match","preview","preflight"):
            self.tasks.cancel()
        self.pairs = Pairs()
        self.model.reset_pages()
        self.choices.select_page(-1)
        self.candidate.hide()
        self.result = None
        self.clear_preview()

    def current(self):
        index = self.proxy.mapToSource(self.table.currentIndex())
        return index.row() if index.isValid() else -1

    def drawer(self):
        tr = self.trx
        self.candidate = QDockWidget(tr("候选顶图","Candidates"),self)
        self.candidate.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        self.candidate.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.listing = QListView()
        self.listing.setUniformItemSizes(True)
        self.listing.setIconSize(QSize(68,68))
        self.listing.setSpacing(5)
        self.choices = Candidates(self)
        self.listing.setModel(self.choices)
        self.listing.doubleClicked.connect(lambda:self.choose("replace"))
        layout.addWidget(self.listing)
        layout.addWidget(button(tr("换配并锁定","Replace and pin"),lambda:self.choose("replace"),True))
        self.candidate.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,self.candidate)
        self.candidate.hide()
        self.stack.currentChanged.connect(lambda i:self.candidate.hide() if i else None)

    def show_choices(self):
        if self.current()>=0:
            self.candidate.show()
            self.populate()

    def populate(self):
        i = self.current()
        if self.candidate.isHidden():
            return
        self.choices.select_page(i)
        if i>=0:
            target = self.pairs.rows[i].top
            row = next((k for k,(page,score) in enumerate(self.choices.items) if page==target),0)
            self.listing.setCurrentIndex(self.choices.index(row,0))

    def refresh(self, i=0):
        self.model.reset_pages()
        if self.pairs.rows:
            self.table.selectRow(self.proxy.mapFromSource(self.model.index(i,0)).row())
        self.populate()

    def choose(self, action):
        i = self.current()
        if i < 0 or self.tasks.current:
            return
        target = self.listing.currentIndex().data(Qt.ItemDataRole.UserRole) if action=="replace" else None
        try:
            self.pairs.choose(i,action,target)
        except ValueError as exc:
            if not target or QMessageBox.question(self,"Manga Remake",self.trx("该顶图已使用，允许复用？",
                    "Reuse occupied translation?")) != QMessageBox.StandardButton.Yes:
                return self.say(exc)
            self.pairs.choose(i,action,target,True)
        self.clear_preview()
        self.refresh(i)
        if action=="replace":
            self.candidate.hide()
        if action=="unlock" and self.pairs.rows[i].decision.locked:
            self.match()

    def values(self):
        paths = tuple(f.text().strip() for f in self.paths)
        cfg, ui = self.controls.values(paths)
        ui.update(split=self.split.isChecked(),strategy=read(self.strategy))
        return cfg, ui, paths

    def submit(self,name,job,done):
        try:
            cfg,ui,paths = self.values()
            def run(work,token,notify):
                return job(work,token,notify,ui,paths)
            if not self.tasks.submit(name,cfg,run,done):
                self.say(self.trx("请先完成或取消当前任务","Finish or cancel the current task"))
                return
            self.stop.setEnabled(True)
            self.last = None
        except Exception as exc:
            self.fail(exc)

    def fail(self,exc,task="ui"):
        log("error","desktop_error",task=task,reason=type(exc).__name__)
        self.task_errors[task] = exc
        self.last = exc
        self.say(f"{self.state_text('failed')} ({task}) · {exc}")

    def tick(self):
        self.saves.poll(self.say)
        for stale_name, stale_exc in self.tasks.drain_stale():
            self.task_errors[stale_name] = stale_exc
            log("warning","stale_task_failed",task=stale_name,reason=type(stale_exc).__name__)
        if not self.tasks.current:
            if self.queue:
                self.start_next()
            return
        name, future, token, done, start = self.tasks.current
        elapsed = monotonic()-start
        if not future.done():
            work = self.tasks.work
            device = work.options["requested_device"] if work else "auto"
            if work and work.layout:
                device = work.layout.actual_device or device
            state = self.state_text("cancelled") if token.is_cancelled() else self.tasks.progress
            details = self.flow.timing if name=="export" else ""
            if name=="export" and self.flow.paused.is_set():
                state = "暂停 / Paused"
            self.say(f"{state} · {device} · {elapsed:.1f} s · {details} · FIFO {len(self.queue)}")
            return
        self.tasks.current = None
        self.stop.setEnabled(False)
        try:
            if future.cancelled() or (token.is_cancelled() and name != "export"):
                self.say(self.state_text("cancelled"))
                return
            result = future.result()
            self.say(f"{name}  ·  {elapsed:.2f} s")
            done(result)
        except Exception as exc:
            self.fail(exc,task=name)

    def save(self):
        self.submit("save",lambda w,t,n,u,p:self.prefs.save(w.runner.config,u),
                    lambda _:self.say(self.trx("配置已保存","Settings saved")))

    def import_file(self):
        path = QFileDialog.getOpenFileName(self,"Settings","","JSON (*.json)")[0]
        if path:
            self.submit("import",lambda *args:settings(Path(path)),self.imported)

    def imported(self, items):
        cfg, original = items
        self.clear_preview()
        self.prefs.original = original
        desktop = original.get("desktop",{})
        self.split.setChecked(bool(desktop.get("split",False)))
        self.strategy.setCurrentIndex(max(0,self.strategy.findData(desktop.get("strategy","name"))))
        self.configure(cfg,original.get("desktop",{}))
        for field, value in zip(self.paths,(cfg.matching.raw_dir,cfg.matching.candidate_dir,cfg.output.output_root)):
            field.setText(value or "")
        self.stack.setCurrentIndex(2)
        self.say(self.trx("已导入副本，请核对并保存","Copy loaded · review and save"))

    def match(self):
        pins = self.pairs.pins
        def job(w,t,n,u,p):
            if not all(p[:2]):
                raise ValueError("请选择底图和顶图 / Choose both input folders")
            n("match")
            return w.match(*p[:2],u["strategy"],u["split"],pins,t)
        self.submit("match",job,self.matched)

    def matched(self, result):
        self.pairs.install(*result)
        self.clear_preview()
        self.refresh()
        self.say(self.counts("excluded" if p.decision.excluded else p.decision.status.value for p in self.pairs.rows))

    def save_plan(self):
        if not self.pairs.rows:
            return
        path = QFileDialog.getSaveFileName(self,"Match plan","match_state.json","JSON (*.json)")[0]
        if path:
            pairs = tuple(self.pairs.rows)
            self.submit("plan",lambda w,t,n,u,p:save_state(path,match_state(pairs,*p[:2])),
                        lambda _:self.say(Path(path).name))

    def step(self, delta):
        dest = self.table.currentIndex().row()+delta
        if 0 <= dest < self.proxy.rowCount():
            self.table.selectRow(dest)
            self.preview()

    def preview(self,stage=None):
        i = self.current()
        if i < 0:
            return self.say(self.trx("请先选择一页","Select a page"))
        pair = self.pairs.rows[i]
        if self.tasks.current and self.tasks.current[0] != "preview":
            return
        self.tasks.cancel()
        self.clear_preview()
        self.identity = pair.raw.page_id
        self.title.setText(pair.raw.relative_path)
        self.stack.setCurrentIndex(1)
        if not pair.top or pair.decision.excluded:
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        seq = self.seq
        def render(w,t,n,u,p):
            w.runner.recompute = stage
            try:
                out = w.render(pair,t)
            finally:
                w.runner.recompute = None
            image = qimage(out.layers.flattened),out.status.value,sorted({r.device for r in out.reports})
            return self.preview_signature(pair, w.runner.config), image, out.layers
        def show(result):
            key, image, layers = result
            if seq!=self.seq:
                return
            index = self.current()
            if self.identity != pair.raw.page_id or index < 0 or key != self.preview_signature(
                    self.pairs.rows[index], self.values()[0]):
                self.clear_preview()
                return self.say(self.trx("页面或设置已改变，请重新预览","Preview changed · refresh"))
            self.preview_key = key
            if isinstance(layers,PageLayers):
                self.canvas.attach(Document(layers,pair.raw,pair.top))
            self.display(image)
        self.submit("preview",render,show)

    def display(self,result):
        self.frame,state,devices = result
        self.draw()
        self.say(f"{self.message}  ·  {self.state_text(state)}  ·  {', '.join(devices)}")

    def draw(self):
        self.canvas.update()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        QTimer.singleShot(0,self.draw)

    def open_file(self):
        path = QFileDialog.getOpenFileName(self,"MRP","","MRP (*.mrp)")[0]
        if path:
            self.reopen(Path(path))

    def reopen(self,path):
        def load(*args):
            doc = read_document(path)
            return doc, (qimage(doc.composite),"completed",["MRP"])
        def show(loaded):
            doc, result = loaded
            self.clear_preview()
            self.canvas.attach(doc)
            metadata = doc.meta
            self.stack.setCurrentIndex(1)
            self.title.setText(path.name)
            self.identity = self.preview_key = None
            self.inspecting = True
            self.display(result)
            if "raw_sha256" not in metadata:
                self.say(self.trx("旧工程未记录底图指纹，请核对原图","Legacy project · verify original"))
        self.submit("open",load,show)

    def counts(self,states):
        return "    ".join(f"{self.state_text(k)}  {v}" for k,v in Counter(states).items())

    def retry(self):
        if not self.retry_batch or self.tasks.current or self.queue:
            return
        pairs, cfg, edits = self.retry_batch
        try:
            current, _, paths = self.values()
        except (EngineError, ValueError, RuntimeError) as exc:
            return self.fail(exc)
        if current != cfg or any(pair not in self.pairs.rows for pair in pairs):
            return self.say(self.trx("配对或设置已改变，请恢复原配置或重新导出",
                                     "Restore the original pairing and settings or export again"))
        log("info", "batch_retry", pages=len(pairs), edited=len(edits))
        self.queue.append((pairs, paths, cfg, edits, None))
        self.start_next()

    def start_next(self):
        pairs,paths,cfg,edits,guard = self.queue.popleft()
        try:
            if self.values()[0]!=cfg or any(pair not in self.pairs.rows for pair in pairs):
                return self.say("配对或设置已改变，请重新导出")
        except Exception as exc:
            return self.fail(exc)
        def plan(w,t,n,u,p):
            return preflight(w,pairs,p[2],token=t,edits=edits),p[2],w.runner.config
        def ready(planned):
            if guard and not guard():
                return self.say("页面已变化，请重新导出 / Page changed")
            self.confirm(planned)
        self.submit("preflight",plan,ready)

    def export(self,all_pages=False):
        if self.stack.currentIndex()==1 and self.inspecting:
            return self.save_as()
        i = self.current()
        if not self.paths[2].text().strip() or not self.pairs.rows or (not all_pages and i<0):
            return self.say(self.trx("请选择页面与输出目录","Select pages and an output folder"))
        editor = self.stack.currentIndex() == 1
        if all_pages:
            pairs = tuple(self.pairs.rows)
        elif editor:
            pairs = (self.pairs.rows[i],)
        else:
            selected = sorted(self.proxy.mapToSource(idx).row() for idx in self.table.selectionModel().selectedRows())
            pairs = tuple(self.pairs.rows[k] for k in selected or [i])
        if not all_pages and editor:
            try:
                valid = self.preview_key == self.preview_signature(pairs[0], self.values()[0])
            except (ValueError, RuntimeError, EngineError) as exc:
                return self.fail(exc)
            if not valid:
                self.clear_preview()
                return self.say(self.trx("页面或设置已改变，请重新预览","Preview changed · refresh"))
        try:
            cfg,_,paths = self.values()
        except Exception as exc:
            return self.fail(exc)
        doc = self.canvas.doc
        edits = {}
        if doc and not self.inspecting and doc.raw.page_id in {pair.raw.page_id for pair in pairs}:
            doc.finish()
            if doc.version:
                self.stash()
                edits[doc.raw.page_id] = doc.freeze()
        version = doc.version if doc else None
        def valid():
            if doc and doc.version!=version:
                return False
            return (all_pages or len(pairs)>1 or self.current()>=0 and self.pairs.rows[self.current()]==pairs[0])
        busy = bool(self.tasks.current or self.queue)
        if len(self.queue)>=32:
            return self.say("队列已满 / Queue full")
        self.queue.append((pairs,paths,cfg,edits,valid if not busy else None))
        if not busy:
            self.start_next()

    def confirm(self,planned):
        jobs,root,cfg = planned
        tally = Counter("unmatched" if j.status=="unpaired" else j.status for j in jobs)
        summary = "    ".join(f"{self.state_text(k)}  {tally[k]}" for k in
                              ("ready","resume","reused","conflict","excluded","unmatched","failed"))
        self.say(summary)
        policy = self.decide(summary,jobs,cfg)
        if not policy:
            return
        self.flow = Flow()
        def run(w,t,n,u,p):
            if p[2] != root or w.runner.config != cfg:
                raise ValueError("配置变化，请重新预检 / Settings changed")
            current = jobs
            if policy == "version":
                edits = {j.pair.raw.page_id:j.edited for j in jobs if j.edited}
                current = preflight(w,[j.pair for j in jobs],root,policy=policy,token=t,edits=edits)
            elif policy == "overwrite":
                for job in current:
                    if job.status=="conflict":
                        job.status="ready"
            result = self.flow.run(w,current,policy,t,n)
            return result, current
        def complete(outcome):
            result, current = outcome
            failed = [job for job, row in zip(current, result["rows"], strict=True)
                      if row["status"] in ("failed", "cancelled", "conflict")]
            edits = {job.pair.raw.page_id: job.edited for job in failed if job.edited is not None}
            self.retry_batch = (tuple(job.pair for job in failed), cfg, edits) if failed else None
            self.finished(result)
        self.submit("export",run,complete)

    def decide(self,summary,jobs,cfg):
        tr = self.trx
        dialog = QMessageBox(self)
        dialog.setWindowTitle(tr("导出预检","Preflight"))
        dialog.setText(summary)
        dialog.setInformativeText(tr("冲突偏好 · ","Preference · ")+cfg.output.conflict_policy.value)
        roles = QMessageBox.ButtonRole
        buttons = {}
        conflicts = [j for j in jobs if j.status=="conflict"]
        if conflicts:
            dialog.setDetailedText("\n".join(str(p) for j in conflicts for p in j.paths.values()))
            for label,key in ((tr("跳过冲突","Skip"),"skip"),(tr("新版本","Version"),"version"),
                              (tr("确认覆盖","Overwrite"),"overwrite"),(tr("换目录","Folder"),"folder")):
                buttons[dialog.addButton(label,roles.ActionRole)] = key
        else:
            buttons[dialog.addButton(tr("继续","Continue"),roles.AcceptRole)] = "fail"
        cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
        preferred = next((b for b,k in buttons.items() if k=="version"),cancel)
        dialog.setDefaultButton(preferred if cfg.output.conflict_policy.value=="SaveNewVersion" else cancel)
        dialog.exec()
        policy = buttons.get(dialog.clickedButton())
        if policy == "folder":
            self.pick(self.paths[2])
            return None
        return policy

    def finished(self,result):
        self.result = result
        bad = next((r for r in result["rows"] if r.get("error")),None)
        summary = self.counts(r["status"] for r in result["rows"])
        if bad:
            summary += f"  ·  {bad['stage']} / {bad['name']} / {bad['error']}"
        self.say(summary)

    def closeEvent(self,event):
        if not self.leave():
            event.ignore()
            return
        self.timer.stop()
        self.model.clock.stop()
        self.tasks.close()
        self.model.pool.shutdown(wait=False,cancel_futures=True)
        super().closeEvent(event)


def launch(path,models):
    app = QApplication(sys.argv[:1])
    window = Window(path,models)
    window.show()
    return app.exec()

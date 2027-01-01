"""Short, interruptible workbench transitions on Qt's shared animation clock."""
from time import monotonic
from PyQt6.QtCore import QVariantAnimation, QEasingCurve, QEvent, QObject
from PyQt6.QtWidgets import QGraphicsOpacityEffect
from .widgets import _should_animate


def tween(widget, key, start, end, ms, apply, finish=None):
    name = "_transition_" + key
    old = getattr(widget, name, None)
    if old:
        old.stop()
        old.deleteLater()
        setattr(widget, name, None)
    if start == end or not _should_animate(widget):
        apply(end)
        if finish:
            finish()
        return
    anim = QVariantAnimation(widget)
    setattr(widget, name, anim)
    anim.setDuration(ms)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.setStartValue(float(start))
    anim.setEndValue(float(end))
    anim.valueChanged.connect(apply)
    def done():
        setattr(widget, name, None)
        anim.deleteLater()
        if finish:
            finish()
    anim.finished.connect(done)
    anim.start()


def scroll_regions(view, dx, dy):
    vp = view.viewport()
    dirty = getattr(vp, "_motion_dirty", {})
    for key, (box, until) in tuple(dirty.items()):
        dirty[key] = (box.translated(dx, dy), until)
    if hasattr(vp, "_dot_region"):
        vp._dot_region.translate(dx, dy)


def phase(view, key, value, rect, duration=150, *, continuous=False):
    """One repaint clock per viewport, bounded state for recently visible cells."""
    if view is None:
        return 1.
    vp = view.viewport() if hasattr(view, "viewport") else view
    now = monotonic()
    if not hasattr(vp, "_motion_cells"):
        vp._motion_cells = {}
        vp._motion_dirty = {}
        anim = vp._motion_tick = QVariantAnimation(vp)
        anim.setStartValue(0.)
        anim.setEndValue(1.)
        anim.setDuration(1000)
        anim.setLoopCount(-1)
        def tick(_):
            now = monotonic()
            if now < getattr(vp, "_fast_until", 0) and now < getattr(vp, "_next_tick", 0):
                return
            vp._next_tick = now + .08
            dirty = vp._motion_dirty
            for k, (box, until) in tuple(dirty.items()):
                if until <= monotonic():
                    dirty.pop(k, None)
                if vp.isVisible() and vp.rect().intersects(box):
                    vp.update(box)
            if not dirty:
                anim.stop()
        anim.valueChanged.connect(tick)
    if continuous:
        vp._motion_dirty[key] = (rect, now + duration/1000)
        if not vp._motion_tick.state().value:
            vp._motion_tick.start()
        return 1.
    cells = vp._motion_cells
    old = cells.get(key)
    if old is None or old[0] != value:
        if len(cells) >= 512:
            cells.pop(next(iter(cells)))
        instant = not _should_animate(vp) or now < getattr(vp, "_fast_until", 0)
        cells[key] = (value, now if not instant else now-1)
    t = min(1., (now-cells[key][1])*1000/duration)
    if t < 1:
        vp._motion_dirty[key] = (rect, cells[key][1]+duration/1000)
        if vp._motion_tick.state().value == 0:
            vp._motion_tick.start()
    return 1-(1-t)**3


class ButtonFeedback(QObject):
    def __init__(self, button):
        super().__init__(button)
        self.button = button
        self.effect = QGraphicsOpacityEffect(button)
        self.effect.setOpacity(1.)
        button.setGraphicsEffect(self.effect)
        button.pressed.connect(lambda: self.to(.62))
        button.released.connect(lambda: self.to(1.))
        button.installEventFilter(self)

    def to(self, value):
        tween(self.button, "press", self.effect.opacity(), value, 110, self.effect.setOpacity)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Hide, QEvent.Type.EnabledChange):
            self.to(1.)
        return False


class ScrollFade(QObject):
    def __init__(self, table):
        from PyQt6.QtCore import QTimer
        bar = table.verticalScrollBar()
        super().__init__(bar)
        self.bar = bar
        self.opacity = QGraphicsOpacityEffect(bar)
        self.opacity.setOpacity(1.)
        bar.setGraphicsEffect(self.opacity)
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self.dim)
        bar.installEventFilter(self)
        bar.valueChanged.connect(self.reveal)
        bar.sliderReleased.connect(self.reveal)

    def reveal(self, *_):
        if self.opacity.opacity() < 1:
            tween(self.bar, "fade", self.opacity.opacity(), 1., 90, self.opacity.setOpacity)
        self.idle.start(950)

    def dim(self):
        if not self.bar.underMouse() and not self.bar.isSliderDown():
            tween(self.bar, "fade", self.opacity.opacity(), .35, 220, self.opacity.setOpacity)

    def eventFilter(self, bar, event):
        if event.type() == QEvent.Type.Enter:
            self.reveal()
        elif event.type() in (QEvent.Type.Leave, QEvent.Type.Show):
            self.idle.start(950)
        return False


def scroll(table, event):
    bar = table.verticalScrollBar()
    if (event.pixelDelta().y() or not event.angleDelta().y() or bar.isSliderDown()
            or event.modifiers() or not _should_animate(table)):
        return False
    now = monotonic()
    vp = table.viewport()
    if now-getattr(table, "_last_wheel", 0) < .09:
        vp._fast_until = now+.16
    table._last_wheel = now
    current = bar.value()
    base = getattr(table, "_target_y", current) if getattr(table, "_transition_scroll", None) else current
    delta = event.angleDelta().y()/120 * min(160, table.verticalHeader().defaultSectionSize()*.65)
    if (base-current)*delta > 0:
        base = current
    table._target_y = max(bar.minimum(), min(bar.maximum(), base-delta))
    tween(table, "scroll", current, table._target_y, 145,
          lambda y: None if bar.isSliderDown() else bar.setValue(round(y)))
    event.accept()
    return True

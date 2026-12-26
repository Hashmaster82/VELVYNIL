from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout, QWidget, QSizePolicy)

from .motor import clamp


AUTO_HINT = "Недоступно во время автосведения.\nСначала выключите «Автосведение»."


STYLE = """
QWidget { background:#101113; color:#f5efe5; font: 13px 'Segoe UI'; }
QLabel { background: transparent; }
QLabel#logo { font: bold 19px 'Segoe UI'; letter-spacing:5px; }
QLabel#muted { color:#c8c4bf; }
QPushButton,QComboBox { background:#191a1c; border:1px solid #414143;
    border-radius:6px; padding:6px 8px; font-weight:600; }
QPushButton:hover,QComboBox:hover { background:#353436; }
QPushButton:checked,QPushButton#primary { background:#f5d6aa; color:#211a19; }
QPushButton#primary:hover { background:#ffdaa8; }
QPushButton:disabled,QComboBox:disabled,QMenu::item:disabled { color:#818698; }
QProgressBar { background:#191a1c; border:none; border-radius:5px;
    color:#fff4e9; font-weight:600; }
QProgressBar::chunk { background:#92502c; border-radius:5px; }
QTableWidget { border:none; background:#101113; alternate-background-color:#141517;
    selection-background-color:#484037; outline:none; }
QSlider::groove:horizontal { height:4px; border-radius:2px; background:#47474a; }
QSlider::sub-page:horizontal { background:#e2c9a8; border-radius:2px; }
QSlider::handle:horizontal { width:12px; margin:-4px 0; background:#ffe6c4; border-radius:6px; }
QLineEdit#search { background:#191a1c; border:1px solid #414143; border-radius:5px; padding:6px; }
QLineEdit#search:focus { border-color:#dbbe98; }
QPushButton#angle, QPushButton#overview { background:transparent; border:none; border-radius:0; }
QPushButton#angle:hover, QPushButton#overview { border-bottom:2px solid #efd1a8; }
QLabel#library { font:bold 16px 'Segoe UI'; }
QHeaderView::section { background:#101113; color:#b7b4af; border:none; border-bottom:1px solid #454548; padding:4px; }
QTableWidget::item { padding:3px; border-bottom:1px solid #2d2d30; }
QSlider#cross::handle:horizontal { width:14px; margin:-9px 0; border-radius:2px;
    background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #80786d,stop:0.5 #fff0dd,stop:1 #948575); }
QSlider#cross::sub-page:horizontal { background:#47474a; }
QToolTip { color:white; background:#222330; }
"""


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02}:{s:02}"


def button(text, action, name=""):
    b = QPushButton(text)
    b.setObjectName(name)
    b.clicked.connect(lambda checked=False: action())
    b.setFocusPolicy(Qt.NoFocus)
    return b


def screen_button(title, action):
    b = button("\ue740", action)
    b.setStyleSheet("font: 16px 'Segoe MDL2 Assets'; padding: 6px;")
    b.setToolTip(title)
    b.setAccessibleName(title)
    return b


def slider(low, high, value, action, title):
    w = QSlider(Qt.Horizontal)
    w.setRange(low, high)
    w.setValue(value)
    w.setToolTip(title)
    w.setAccessibleName(title)
    w.valueChanged.connect(action)
    return w


def sync(slider, value):
    slider.blockSignals(True)
    slider.setValue(round(value))
    slider.blockSignals(False)


def line(*items):
    row = QHBoxLayout()
    for w in items:
        if w is None:
            row.addStretch()
        elif isinstance(w, str):
            row.addWidget(QLabel(w))
        else:
            row.addWidget(w)
    return row


class Wave(QWidget):
    def __init__(self, ui, i):
        super().__init__()
        self.ui, self.i = ui, i
        self.setFixedHeight(42)
        self.setCursor(Qt.PointingHandCursor)
        self.zoom = 1
        self.drag_region = None
        self.setToolTip("Перемотка · колесо меняет масштаб")

    def region(self):
        d = self.ui.mixer.visible.decks[self.i]
        span = d.duration/self.zoom
        return clamp(d.pos-span/2,0,d.duration-span),span

    def wheelEvent(self,e):
        self.zoom = clamp(self.zoom*(2 if e.angleDelta().y()>0 else .5),1,32)
        self.update()

    def mousePressEvent(self, e):
        d = self.ui.mixer.visible.decks[self.i]
        if d.audio:
            if not self.drag_region:
                self.drag_region = self.region()
            start,span = self.drag_region
            self.ui.seek(self.i,clamp((start+span*e.position().x()/self.width())/d.duration))

    mouseMoveEvent = mousePressEvent

    def mouseReleaseEvent(self,e):
        self.drag_region = None

    def paintEvent(self, e):
        d = self.ui.mixer.visible.decks[self.i]
        if not d.audio:
            return
        p = QPainter(self)
        w, h = self.width(), self.height()
        start,span = self.region()
        cursor = (d.pos-start)/span*w
        if self.ui.studio.grid and d.audio.bpm:
            step = 60/d.audio.bpm
            first = int((start-d.audio.cue)/step)
            stride = max(1,round(4*span/(step*w)))
            for k in range(first, first+int(span/step)+2,stride):
                x = int((d.audio.cue+k*step-start)*w/span)
                p.fillRect(x,0,1,h,QColor(180,202,233,110 if k%4==0 else 43))
        if d.loop:
            a,b = d.loop
            p.fillRect(int((a-start)*w/span),0,int((b-a)*w/span),h,QColor(130,235,179,50))
        if self.zoom>1:
            p.setPen(Qt.white)
            p.drawText(5,12,f"×{self.zoom}")
        peaks = d.audio.peaks
        color = QColor(("#ffa47b", "#96ded5")[self.i])
        for x in range(0, w, 3):
            size = min(h, max(2, int(peaks[min(len(peaks)-1,int((start+span*x/w)*len(peaks)/d.duration))]*h*1.6)))
            color.setAlpha(255 if x < cursor else 130)
            p.fillRect(x, (h-size)//2, 2, size, color)
        p.fillRect(int(cursor), 0, 2, h, QColor("#ffe6c4"))
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ffe6c4"))
        p.drawEllipse(int(cursor)-3, 0, 8, 8)
        p.end()


class Panel(QWidget):
    def __init__(self, ui, i):
        super().__init__()
        self.d = ui.mixer.decks[i]
        col = QVBoxLayout(self)
        col.setContentsMargins(4, 2, 4, 2)
        tag = QLabel("AB"[i])
        tag.setStyleSheet("font:bold 18px 'Segoe UI'; color:"+("#ffa47b", "#96ded5")[i])
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.time = QLabel()
        self.time.setObjectName("muted")
        heading = line(tag, self.title, self.time)
        heading.setStretch(1, 1)
        col.addLayout(heading)
        self.wave = Wave(ui, i)
        col.addWidget(self.wave)
        self.play = button("▶", lambda: ui.play(i))
        self.tempo = QLabel()
        self.tempo.setMinimumWidth(48)
        self.pitch = slider(-80, 80, 0, lambda v: ui.pitch(i, v), "Темп ±8 %")
        self.level = slider(0, 100, 86, lambda v: setattr(self.d, "level", v/100), "Уровень")
        col.addLayout(line(self.play, button("CUE", lambda: ui.seek(i, None)),
                           self.tempo, self.pitch, "Уровень", self.level))

    def refresh(self):
        d = self.wave.ui.mixer.visible.decks[self.wave.i]
        title = d.audio.title if d.audio else "Перетащите трек"
        self.title.setText(self.title.fontMetrics().elidedText(title, Qt.ElideRight, self.title.width()))
        self.title.setToolTip(title)
        bpm = d.audio.bpm*d.speed*d.rpm if d.audio else 0
        self.time.setText(f"{clock(d.pos)} / {clock(d.duration)}    {bpm:.1f} BPM")
        self.play.setText("Ⅱ" if d.play else "▶")
        self.tempo.setText(f"{100*(d.speed-1):+.1f}%")
        sync(self.pitch, 1000*(d.speed-1))
        sync(self.level, 100*d.level)
        if d.v or getattr(self, "last", None) != (id(d.audio), d.pos):
            self.wave.update()
            self.last = id(d.audio), d.pos

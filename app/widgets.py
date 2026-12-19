from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout, QWidget, QSizePolicy)

from .motor import clamp


STYLE = """
QWidget { background:#101116; color:#e3e5ed; font: 13px 'Segoe UI'; }
QLabel { background: transparent; }
QLabel#logo { font: bold 19px 'Segoe UI'; letter-spacing:2px; }
QLabel#muted { color:#a4a9bc; }
QPushButton,QComboBox { background:#21232e; border:1px solid #333644;
    border-radius:6px; padding:6px 10px; font-weight:600; }
QPushButton:hover,QComboBox:hover { background:#343747; }
QPushButton:checked,QPushButton#primary { background:#ffc28f; color:#211a19; }
QPushButton#primary:hover { background:#ffdaa8; }
QPushButton:disabled { color:#818698; }
QProgressBar { background:#21232e; border:none; border-radius:5px;
    color:#fff4e9; font-weight:600; }
QProgressBar::chunk { background:#92502c; border-radius:5px; }
QTableWidget { border:none; background:#15161d; alternate-background-color:#191b23;
    selection-background-color:#32374b; outline:none; }
QSlider::groove:horizontal { height:4px; border-radius:2px; background:#414554; }
QSlider::sub-page:horizontal { background:#a8acbc; border-radius:2px; }
QSlider::handle:horizontal { width:12px; margin:-4px 0; background:#f4f4ff; border-radius:6px; }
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
        self.setToolTip("Перемотка")

    def mousePressEvent(self, e):
        self.ui.seek(self.i, clamp(e.position().x()/self.width()))

    mouseMoveEvent = mousePressEvent

    def paintEvent(self, e):
        d = self.ui.mixer.decks[self.i]
        if not d.audio:
            return
        p = QPainter(self)
        w, h = self.width(), self.height()
        cursor = d.pos/d.duration*w
        peaks = d.audio.peaks
        color = QColor(("#ff987c", "#70dfd4")[self.i])
        for x in range(0, w, 3):
            size = min(h, max(2, int(peaks[x*len(peaks)//w]*h*1.6)))
            color.setAlpha(255 if x < cursor else 130)
            p.fillRect(x, (h-size)//2, 2, size, color)
        p.fillRect(int(cursor), 0, 2, h, Qt.white)
        p.end()


class Panel(QWidget):
    def __init__(self, ui, i):
        super().__init__()
        self.d = ui.mixer.decks[i]
        col = QVBoxLayout(self)
        col.setContentsMargins(4, 2, 4, 2)
        tag = QLabel("AB"[i])
        tag.setStyleSheet("font:bold 18px 'Segoe UI'; color:"+("#ff987c", "#70dfd4")[i])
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
        d = self.d
        title = d.audio.title if d.audio else "Перетащите трек"
        self.title.setText(self.title.fontMetrics().elidedText(title, Qt.ElideRight, self.title.width()))
        self.title.setToolTip(title)
        bpm = d.audio.bpm*d.speed if d.audio else 0
        self.time.setText(f"{clock(d.pos)} / {clock(d.duration)}    {bpm:.1f} BPM")
        self.play.setText("Ⅱ" if d.play else "▶")
        self.tempo.setText(f"{100*(d.speed-1):+.1f}%")
        sync(self.pitch, 1000*(d.speed-1))
        sync(self.level, 100*d.level)
        if d.v or getattr(self, "last", None) != (id(d.audio), d.pos):
            self.wave.update()
            self.last = id(d.audio), d.pos

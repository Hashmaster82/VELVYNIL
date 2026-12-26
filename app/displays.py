"""Общий монитор микшера и полка пластинок."""
from itertools import islice

import numpy as np
from PySide6.QtCore import Qt, QRect, QLine
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QFont, QPen
from PySide6.QtWidgets import QWidget

from .automix import FPS


class Waves(QWidget):
    def __init__(self, window):
        super().__init__(window.view)
        self.w = window
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.hide()

    def paintEvent(self, event):
        m = self.w.mixer.visible
        plan = m.plan
        p = QPainter(self)
        p.setBrush(QColor(10, 13, 20, 239))
        p.setPen(QColor("#515366"))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)
        mid, h = self.width()//2, self.height()//2
        scale = self.width()/5
        p.setFont(QFont("Consolas", 9, QFont.Bold))
        for i, d in enumerate(m.decks):
            if not d.audio:
                continue
            mix = d.audio.mix
            pos = d.pos
            speed = abs(d.v) if abs(d.v) > .05 else d.speed*d.rpm
            incoming = plan and i != m.side
            if incoming and not plan.active:
                pos = plan.cue
                source = m.decks[m.side]
                if not self.w.mixer.preview and 0 <= plan.start-source.pos <= 4.6:
                    pos = self.w.records[i].spin
                speed = (1. if source.returning else source.speed)*plan.ratio if plan.bars else 1.
            y = i*h+h//2
            color = QColor(255, 148, 92) if not i else QColor(81, 219, 230)
            grid = mix.intro if pos < d.duration/2 else mix.outro
            if plan and plan.bars:
                origin = plan.cue if incoming else plan.start
                beat = plan.length/(4*plan.bars)*(plan.ratio if incoming else 1)
            elif grid:
                origin, beat = grid.first, grid.beat
            else:
                origin = beat = 0
            p.save()
            p.setClipRect(67, i*h+2, self.width()-73, h-4)
            if beat:
                first = int((pos-origin)/beat)
                for j in range(first-16, first+17):
                    x = round(mid+(origin+j*beat-pos)*scale/speed)
                    p.setPen(QColor(225, 231, 255, 105 if j%4 == 0 else 43))
                    p.drawLine(x, i*h+3, x, i*h+h-3)
            xs = np.arange(68, self.width()-5, 2)
            indices = np.rint((pos+(xs-mid)*speed/scale)*FPS).astype(int)
            ok = (indices >= 0) & (indices < len(mix.levels))
            energy = mix.levels[indices[ok]]
            for band, gain, ink in [(0, 2.9, color), (3, 3.8, QColor(255,255,255,155))]:
                heights = (np.minimum(1, energy[:,band]*mix.trim*gain)**.65*(h//2-4)).astype(int)
                p.setPen(ink)
                p.drawLines([QLine(int(x), y-int(r), int(x), y+int(r)) for x,r in zip(xs[ok], heights)])
            if plan and not plan.active:
                marker = plan.cue if incoming else plan.start
                x = round(mid+(marker-pos)*scale/speed)
                p.fillRect(x-1, i*h+2, 3, h-4, QColor("#ffcf79"))
            p.restore()
            p.setPen(color)
            suffix = " CUE" if incoming and not plan.active else f" {100*(speed-1):+.1f}%"
            p.drawText(6, y-1, "AB"[i]+suffix)
            if beat:
                p.drawText(8, y+13, f"{60*speed/beat:.1f}")
        p.fillRect(mid-2, 2, 5, 2*h-4, QColor(255,224,162,60))
        p.fillRect(mid, 2, 1, 2*h-4, QColor("#fff2c9"))
        p.end()


class Sleeves(QWidget):
    def __init__(self, window):
        super().__init__()
        self.w = window

    def stack(self):
        w = self.w
        if w.auto:
            return [w.up_next, *islice(w.remaining, 4)] if w.up_next else []
        row = w.table.currentRow()
        start = row if row >= 0 and w.table.selectionModel().isRowSelected(row) else 0
        visible = (t for i,t in enumerate(w.displayed) if i >= start and not w.table.isRowHidden(i))
        return list(islice(visible, 5))

    def paintEvent(self, event):
        tracks = self.stack()
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        light = QLinearGradient(0, 0, w, h)
        light.setColorAt(0, QColor("#51342a"))
        light.setColorAt(.55, QColor("#291e20"))
        light.setColorAt(1, QColor("#171519"))
        p.setBrush(light)
        p.setPen(QColor("#563a31"))
        p.drawRoundedRect(self.rect().adjusted(0,0,-1,-1), 8, 8)
        if tracks and h > 88:
            size = min(int(w*.46), int((h-40)*.79))
            p.save()
            p.translate(w*.43, (h-40)*.54)
            p.scale(size/100, size/100)
            p.setBrush(QColor("#121116"))
            p.drawEllipse(0,-49,98,98)
            for r in range(21,49,3):
                p.setPen(QColor("#393438"))
                p.drawEllipse(49-r,-r,2*r,2*r)
            p.setBrush(QColor("#cf6949"))
            p.drawEllipse(31,-18,36,36)
            for j,t in reversed(list(enumerate(tracks))):
                p.save()
                p.translate(-10*j, -2*j)
                p.rotate(-2-6*j)
                p.fillRect(-49,-48,103,103,QColor(0,0,0,115))
                p.fillRect(-51,-51,102,102,QColor("#efd1a8"))
                icon = getattr(t, "icon", None)
                cover = next((getattr(d.audio, "sleeve", None) for d in self.w.mixer.decks
                              if d.audio and d.audio.track is t), None)
                if cover and not cover.isNull():
                    p.drawPixmap(QRect(-50,-50,100,100), cover)
                elif icon and not icon.isNull():
                    p.drawPixmap(QRect(-50,-50,100,100), icon.pixmap(180,180))
                else:
                    p.fillRect(-50,-50,100,100,QColor(["#ad5138","#326569","#cd9652"][j%3]))
                    p.setPen(QPen(QColor("#ffddab"), 2))
                    for r in range(8,48,5):
                        p.drawEllipse(-r,-r,2*r,2*r)
                p.restore()
            p.restore()
        p.setPen(QColor("#ffbd86"))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        title = "ДАЛЬШЕ" if self.w.auto else "В КОЛЛЕКЦИИ"
        if not tracks:
            title = (self.w.mode.text() or "Подготовка…") if self.w.auto else "Нет треков"
        p.drawText(0, max(0,h-41), w, 19, Qt.AlignCenter, title)
        if tracks:
            t = tracks[0]
            p.setPen(QColor("#ffe9d2"))
            name = p.fontMetrics().elidedText(getattr(t,"title",t.path.stem),Qt.ElideRight,w-16)
            p.drawText(0,h-23,w,18,Qt.AlignCenter,name)
        p.end()

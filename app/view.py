import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .motor import clamp
from .scene import Scene


class View(QOpenGLWidget):
    def __init__(self, window):
        super().__init__()
        self.ui = window
        self.drag = None
        self.place = 0
        self.vinyl = 0
        self.reset()
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

    def reset(self):
        self.yaw = 0
        self.zoom = 1
        self.pitch = math.atan2(.89, .456) if self.ui.focus is not None else math.radians(34.5+28*self.vinyl)
        self.update()

    def initializeGL(self):
        self.scene = Scene()

    def camera(self):
        ratio = self.width()/max(1, self.height())
        focus = self.ui.focus
        target = np.array([0 if focus is None else (-3.37, 3.37)[focus], .65, .13])
        v = self.vinyl
        dist = 5.15+2*v
        lens = dist/5.15*min(1.02-.34*v, ratio/(4.68-.39*v))
        if focus is not None:
            dist, lens = max(7.15, 8.95/ratio), 1
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        cp = math.cos(self.pitch)
        back = np.array([sy*cp, math.sin(self.pitch), cy*cp])
        right = np.array([cy, 0, -sy])
        eye = target+back*clamp(dist*self.zoom, 2.5, 70)
        view = np.eye(4)
        view[:3,:3] = [right, np.cross(back, right), back]
        view[:3,3] = -view[:3,:3]@eye
        f = lens/math.tan(math.radians(16))
        projection = np.array([[f/ratio,0,0,0], [0,f,0,0], [0,0,-1.001,-.08], [0,0,-1,0]])
        return projection@view, eye

    def paintGL(self):
        scale = self.devicePixelRatioF()
        size = round(self.width()*scale), round(self.height()*scale)
        self.scene.draw(self.defaultFramebufferObject(), size, *self.camera(),
                        self.ui.mixer, self.ui.focus, self.place)

    def point(self, p, height=.918):
        vp, eye = self.camera()
        ray = np.linalg.solve(vp, [2*p.x()/self.width()-1, 1-2*p.y()/self.height(), 0, 1])
        direction = ray[:3]/ray[3]-eye
        if direction[1] >= -1e-8:
            return 1000, 1000
        x, _, z = eye+direction*((height-eye[1])/direction[1])
        return x, z

    def hit(self, p):
        x, z = self.point(p)
        i = int(x > 0)
        u = x-(-3.37, 3.37)[i]
        if self.ui.focus in (None, i):
            if math.hypot(u+.48, z) < 1.51:
                return i, "record", math.atan2(z, u+.48)
            a, b = self.point(p, .74)
            if math.hypot(a-(-5.38, 1.36)[i], b-1.41) < .21:
                return i, "play", 0
            if abs(u-1.96) < .17 and abs(z-.67) < .75:
                return i, "speed", 0
        if self.ui.focus is None:
            if abs(x) < .7 and abs(z-1.44) < .22:
                return i, "cross", 0
            if abs(abs(x)-.42) < .18:
                if abs(z-.825) < .4:
                    return i, "level", 0
                k = round((z+1.19)/.32)
                if 0 <= k < 5:
                    return i, "dial", k
        return i, "orbit", 0

    def mousePressEvent(self, e):
        p = e.position()
        i, kind, k = self.hit(p)
        d = self.ui.mixer.decks[i]
        if kind == "play":
            self.ui.play(i)
            return
        if kind in ("record", "cross", "speed"):
            self.ui.manual()
        if kind == "record":
            d.target, d.held = None, True
        self.drag = i, kind, k, p, d.pos, d.knobs[k] if kind == "dial" else 0
        if kind in ("speed", "cross", "level"):
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        p = e.position()
        if not self.drag:
            _, kind, k = self.hit(p)
            self.setCursor(Qt.OpenHandCursor if kind == "orbit" else Qt.PointingHandCursor)
            self.setToolTip(["Усиление","Верхние","Средние","Бас","Фильтр"][k] if kind == "dial" else "")
            return
        i, kind, k, start, pos, value = self.drag
        d = self.ui.mixer.decks[i]
        x, z = self.point(p)
        if kind == "orbit":
            self.yaw -= (p.x()-start.x())*.006
            self.pitch = clamp(self.pitch+(p.y()-start.y())*.006, .05, 1.546)
            start = p
        elif kind == "record":
            angle = math.atan2(z, x-(-3.85, 2.89)[i])
            delta = math.remainder(angle-k, math.tau)
            pos = clamp(pos+delta*1.8/math.tau, 0, d.duration)
            d.target, k = pos, angle
        elif kind == "dial":
            d.knobs[k] = clamp(value+(start.y()-p.y())/120, -1, 1)
        elif kind == "level":
            d.level = clamp((1.09-z)/.53)
        elif kind == "speed":
            d.speed = 1+clamp((z-.67)/8, -.08, .08)
        else:
            self.ui.mixer.cross = clamp(x/1.1+.5)
        self.drag = i, kind, k, start, pos, value
        self.update()

    def mouseReleaseEvent(self, e):
        if self.drag and self.drag[1] == "record":
            i = self.drag[0]
            self.ui.command("release", i, self.ui.mixer.decks[i].target)
        self.drag = None

    def mouseDoubleClickEvent(self, e):
        i, kind, k = self.hit(e.position())
        d = self.ui.mixer.decks[i]
        if kind == "dial":
            d.knobs[k] = 0
        elif kind == "level":
            d.level = .86
        elif kind == "speed":
            d.speed = 1
        elif kind == "cross":
            self.ui.mixer.cross = .5

    def wheelEvent(self, e):
        self.zoom = clamp(self.zoom*1.12**(-e.angleDelta().y()/120), .3, 6)
        self.update()

    def dragEnterEvent(self, e):
        if e.source() is self.ui.table:
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.source() is self.ui.table:
            side = self.ui.focus
            if side is None:
                side = int(self.point(e.position())[0] > 0)
            self.ui.choose(side, self.ui.library[self.ui.table.currentRow()])
            e.acceptProposedAction()

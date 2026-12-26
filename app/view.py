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
        self.deck = None
        self.drag = None
        self.needle = None
        self.place = 0
        self.vinyl = 0
        self.reset()
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

    @property
    def panorama(self):
        return self.ui.screen_mode == "pair" and self.deck is not None

    def sync_camera(self):
        if self.panorama:
            other = self.ui.view if self.deck == 0 else self.ui.left_view
            other.yaw, other.pitch, other.zoom = self.yaw, self.pitch, self.zoom
            other.update()
        self.update()

    def reset(self):
        self.yaw = 0
        self.zoom = 1
        if self.panorama:
            self.pitch = math.pi/2
        elif self.deck is not None:
            self.pitch = math.atan2(.89, .456)
        else:
            self.pitch = math.radians(34.5+28*self.vinyl)
        self.sync_camera()

    def initializeGL(self):
        self.scene = Scene()

    def camera(self):
        ratio = self.width()/max(1, self.height())
        focus = None if self.panorama else self.deck
        target = np.array([0 if focus is None else (-3.37, 3.37)[focus], .65, .13])
        v = self.vinyl
        dist = 5.15+2*v
        lens = dist/5.15*min(1.02-.34*v, ratio/(4.68-.39*v))
        if focus is not None:
            dist, lens = max(7.15, 8.95/ratio), 1
        if self.panorama:
            # Одна камера над центром микшера. Оба экрана охватывают одинаковую высоту.
            target[2] = 0
            narrow = min(s.geometry().width()/s.geometry().height() for s in self.ui.dual_screens)
            dist = 20
            lens = dist*math.tan(math.radians(16))/max(1.95, 2.94/narrow)
        if focus is not None and getattr(self.ui,"studio",None) and self.ui.studio.cinema is not None:
            from time import monotonic
            t = monotonic()-self.ui.studio.cinema
            k = max(0.,math.sin(.12*t))**2
            target += k*(np.array(self.stylus(focus))-target)
            dist *= 1-.52*k
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        cp = math.cos(self.pitch)
        back = np.array([sy*cp, math.sin(self.pitch), cy*cp])
        right = np.array([cy, 0, -sy])
        framing = max(p.framing for i, p in enumerate(self.ui.records) if focus in (None, i))
        target[1] += .43*framing
        distance = clamp(dist*self.zoom, 2.5, 70)
        eye = target+back*(distance+framing*max(0., dist*1.32-distance))
        view = np.eye(4)
        view[:3,:3] = [right, np.cross(back, right), back]
        view[:3,3] = -view[:3,:3]@eye
        f = lens/math.tan(math.radians(16))
        projection = np.array([[f/ratio,0,0,0], [0,f,0,0], [0,0,-1.001,-.08], [0,0,-1,0]])
        if self.panorama:
            # Оптическая ось проходит по внутренней границе каждого экрана.
            projection[0, 2] = 2*self.deck-1
        return projection@view, eye

    def paintGL(self):
        scale = self.devicePixelRatioF()
        size = round(self.width()*scale), round(self.height()*scale)
        pair_aspect = 0
        if self.panorama:
            pair_aspect = 2*max(s.geometry().width()/s.geometry().height()
                                for s in self.ui.dual_screens)
        self.scene.draw(self.defaultFramebufferObject(), size, *self.camera(),
                        self.ui.mixer.visible, None if self.panorama else self.deck, self.place,
                        self.ui.records, 2*self.deck-1 if self.panorama else 0, pair_aspect)

    def point(self, p, height=.918):
        vp, eye = self.camera()
        ray = np.linalg.solve(vp, [2*p.x()/self.width()-1, 1-2*p.y()/self.height(), 0, 1])
        direction = ray[:3]/ray[3]-eye
        if direction[1] >= -1e-8:
            return 1000, 1000
        x, _, z = eye+direction*((height-eye[1])/direction[1])
        return x, z

    def stylus(self,i):
        radius = 144-84*self.ui.records[i].fraction
        dist = math.hypot(196,92)
        a = math.atan2(-92,-196)+math.acos((dist**2+230**2-radius**2)/(460*dist))
        return (-3.37,3.37)[i]+1.48+2.30*math.cos(a),1.02,-.92-2.30*math.sin(a)

    def hit(self, p):
        x, z = self.point(p)
        i = int(x > 0)
        u = x-(-3.37, 3.37)[i]
        if self.panorama or self.deck in (None, i):
            tip, height, depth = self.stylus(i)
            tx,tz = self.point(p,height)
            if self.ui.mixer.decks[i].audio and not self.ui.changes[i] and math.hypot(tx-tip,tz-depth)<.15:
                return i,"needle",0
            radius = math.hypot(u+.48,z)
            if not self.ui.records[i].height and 1.51<=radius<=1.62:
                return i,"rim",0
            if not self.ui.records[i].height and radius < 1.51:
                return i, "record", math.atan2(z, u+.48)
            a, b = self.point(p, .74)
            if abs(b-1.65)<.085 and abs(a-(-3.37,3.37)[i]+1.62)<.22:
                return i,"rpm",1. if a-(-3.37,3.37)[i]<-1.62 else 1.35
            if math.hypot(a-(-5.38, 1.36)[i], b-1.41) < .21:
                return i, "play", 0
            if abs(u-1.96) < .17 and abs(z-.67) < .75:
                return i, "speed", 0
        if self.panorama or self.deck is None:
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
        self.ui.studio.touch()
        if kind=="rpm":
            self.ui.studio.change(i,"rpm",k)
            return
        if kind=="rim":
            self.ui.studio.change(i,"nudge",1.045 if e.button()==Qt.RightButton else .955)
        if kind=="needle":
            self.ui.manual()
            self.needle = (i,d.pos/d.duration,d.play)
            self.ui.command("play",i,False)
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
        self.ui.studio.touch()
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
            self.pitch = clamp(self.pitch+(p.y()-start.y())*.006, .05, math.pi/2 if self.panorama else 1.546)
            self.sync_camera()
            start = p
        elif kind=="needle":
            r = math.hypot(x-(-3.85,2.89)[i],z)
            self.needle = (i,clamp((1.44-r)/.84),self.needle[2])
        elif kind=="rim":
            return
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
        self.release_drag()

    def release_drag(self):
        if self.needle:
            i,fraction,play = self.needle
            self.needle = None
            self.ui.command("seek",i,fraction)
            self.ui.command("play",i,play)
        if self.drag and self.drag[1]=="rim":
            self.ui.command("nudge",self.drag[0],1.)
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
        elif kind == "orbit" and self.panorama:
            self.reset()

    def wheelEvent(self, e):
        self.zoom = clamp(self.zoom*1.12**(-e.angleDelta().y()/120), .3, 6)
        self.sync_camera()

    def dragEnterEvent(self, e):
        if e.source() is self.ui.table:
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.source() is self.ui.table:
            side = self.deck
            if side is None:
                side = int(self.point(e.position())[0] > 0)
            self.ui.choose(side, self.ui.displayed[self.ui.table.currentRow()])
            e.acceptProposedAction()


class LeftView(View):
    """Левый экран с установкой или половиной панорамы."""

    def reset(self):
        super().reset()
        if self.deck is None:
            # Оставляем в кадре передние углы обеих дек.
            self.zoom = 1.14

    def closeEvent(self, event):
        self.ui.leave_dual()
        event.accept()

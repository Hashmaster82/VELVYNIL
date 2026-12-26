"""Смена пластинки. Время в секундах, геометрия в единицах сцены."""
from dataclasses import dataclass, replace
import math

HALF = 3.65
CYCLE = HALF*2
PARK = -math.pi/2  # S-образная трубка смещена у опоры на 12 мм.


def ease(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


@dataclass
class Pose:
    cover: bytes | None
    fraction: float
    spin: float
    speed: float
    park: float = 0
    lift: float = 0
    height: float = 0
    tilt: float = 0
    shift: float = 0
    sleeve: float | None = None
    empty: bool = False
    framing: float = 0
    platter: float | None = None


def resting(deck):
    return Pose(deck.audio.cover if deck.audio else None, deck.pos/(deck.duration or 1),
                deck.pos, deck.v)


def cue_motion(pose, cue, duration, remaining, rate, settled):
    """Подводка винила к первому удару. Время отсчитываем от начала перехода."""
    pose.spin = cue
    # До старта остаётся всё меньше времени на проверку точки входа.
    # Для каждого жеста заданы начало, разгон с торможением, откат и ход.
    for start, forward, back, travel in ((4.6, 1.10, .65, .74),
                                         (2.55, .77, .51, .49),
                                         (1.04, .48, .36, .27)):
        t = start-remaining
        if 0 <= t < forward+back:
            reverse = t >= forward
            span = back if reverse else forward
            x = (t-forward if reverse else t)/span
            distance = travel*settled
            pose.spin += distance*ease(1-x if reverse else x)
            pose.speed = distance*6*x*(1-x)*rate/span*(-1 if reverse else 1)
            break
    pose.fraction = min(1., pose.spin/(duration or 1))


class Change:
    def __init__(self, deck, now):
        self.old = resting(deck)
        self.start = now
        self.scale = 1.
        self.ready = False
        self.cue = 0.

    def elapsed(self, now):
        return (now-self.start)*self.scale

    def prepare(self, now, available, cue):
        # Сохраняем текущую фазу при позднем завершении декодирования.
        t = min(HALF, self.elapsed(now))
        self.scale = max(1., (CYCLE-t)/max(.01, available))
        self.start = now-t/self.scale
        self.cue = cue
        self.ready = True

    def sample(self, deck, now):
        elapsed = min(CYCLE, self.elapsed(now))
        incoming = elapsed >= HALF and self.ready
        t = CYCLE-elapsed if incoming else min(elapsed, HALF)
        p = resting(deck) if incoming else replace(self.old)
        # Разгон до скорости записи и остановка на точке старта.
        # Интеграл линейных участков скорости задаёт угол без скачков.
        u = min(.55, max(0., 1.25-t))
        distance = u*u/.5 if u < .25 else u-.125
        speed = min(1., u/.25)
        if incoming:
            brake = max(0., .22-t)
            distance += max(0., .7-t)-brake**2/.44
            p.spin = self.cue+(distance-1.015)/self.scale
            p.fraction = self.cue/(deck.duration or 1)
            speed -= brake/.22
        else:
            p.spin += (.425-distance+min(t, .7))/self.scale
        p.speed = speed
        p.lift = .096*ease(t/.32)-.148*ease((t-.91)/.29)
        p.park = ease((t-.31)/.6)
        p.height = .79*ease((t-1.27)/.71)
        p.tilt = .25*ease((t-1.62)/.53)
        p.framing = ease((t-.58)/1.24)
        if not self.ready:
            p.framing *= 1-ease((t-3.15)/.5)
        if t >= 1.65:
            insert = ease((t-2.04)/.91)
            leave = max(0., (t-3.03)/.62)
            p.shift = -.53*ease((t-1.7)/.5)+1.02*insert+6*leave**2+30*leave**6
            p.sleeve = p.shift+3.14*(1-insert)+36*max(0., (2.04-t)/.39)**4
        if t >= HALF:
            p.empty = True
        return p

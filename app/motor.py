"""Общий тактовый источник для звука, иглы и вращения винила."""
import math
from threading import RLock

import numpy as np
from scipy.signal import lfilter

from .automix import AUTOMIX_3, AUTOMIX_31, transition


def clamp(x, low=0, high=1):
    return max(low, min(high, x))


def smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


def blend(plan, f):
    """Кривые низа, середины и верха. Все три привязаны к долям записи."""
    # Сначала впускаем тарелки, затем удерживаем оба рисунка перкуссии.
    # Середина меняется вокруг выбранной границы фразы.
    h = f
    if plan.high_shift:
        h = (f-max(0., plan.high_shift))/(1-abs(plan.high_shift))
    high = .5*(smooth(h*3)+smooth(h*3-2))
    center = plan.swap if plan.mid_swap is None else plan.mid_swap
    width = min(plan.mid_span, 2*min(center, 1-center))
    mid = smooth(.5+(f-center)/width)
    if plan.clash:
        # Тихий подвод до обмена и такой же хвост после него.
        mid = .84*mid + .16*smooth(f)
    # Передать низ до атаки бочки, пока предыдущая уже затихла.
    low = smooth((f-plan.swap)*8*plan.bars+1.1)
    top, body = high*(math.pi/2), mid*(math.pi/2)
    return ((1-low, np.cos(body), np.cos(top)),
            (low, np.sin(body), np.sin(top)))


class Deck:
    def __init__(self):
        self.level = .86
        self.inertia = 1.
        self.fx = (0.,0.,0.,0.)
        self.normal = self.mechanics = False
        self.rng = np.random.default_rng()
        self.click = 0
        self.knobs = [0.]*5
        self.load(None)

    def load(self, audio):
        self.audio = audio
        self.loop = None
        self.rpm = self.nudge = 1.
        self.monitor = None
        self.pos = self.v = self.meter = 0.
        self.play = self.held = self.returning = False
        self.target = None
        self.speed = self.bass = 1.
        self.elapsed = self.recovery = 0.
        self.memory = np.zeros((5, 1, 2))

    @property
    def duration(self):
        return self.audio.duration if self.audio else 0

    def release(self):
        if self.target is not None:
            self.pos = self.target
        self.v = 0
        self.held = False
        self.play = bool(self.audio)

    def recover(self, seconds, delay=0.):
        self.initial_speed, self.elapsed = self.speed, -delay
        self.recovery = seconds
        self.returning = seconds > 0 and self.speed != 1

    def process(self, n, rate, bands=None):
        self.meter *= .85
        self.monitor = None
        if self.returning:
            self.elapsed += n/rate
            t = clamp(self.elapsed/self.recovery, 0., 1.)
            self.speed = 1+(self.initial_speed-1)*(1-t)**2*(1+2*t)
            self.returning = t < 1
        drag = self.held and self.target is not None
        stop = self.held or not self.play
        target = clamp((self.target-self.pos)*70, -15, 15) if drag else 0 if stop else self.speed*self.rpm*self.nudge
        hiss, crackle, drive, wow = self.fx
        if wow and not drag:
            target *= 1+wow*math.sin(self.pos*math.tau/1.8)
        if not self.audio or (abs(self.v) < .0001 and abs(target) < .0001):
            self.v = 0
            return None
        tau = .004 if drag else .065 if stop else .032
        if not drag:
            tau *= self.inertia
        v = target+(self.v-target)*np.exp(-np.arange(1, n+1)/(rate*tau))
        self.v = v[-1]
        positions = self.pos+np.cumsum(v)/rate
        if self.loop and not drag:
            start, end = self.loop
            positions = np.where(positions>=end,start+(positions-start)%(end-start),positions)
        self.pos = clamp(positions[-1], 0, self.duration)
        if self.pos >= self.duration and self.v > 0:
            self.play = False
            self.v = 0
        samples = self.audio.samples
        indices = positions*self.audio.rate
        k = np.clip(indices, 0, len(samples)-1).astype(int)
        frac = np.clip(indices-k, 0, 1)[:, None]
        a, b = samples[k], samples[np.minimum(k+1, len(samples)-1)]
        if drag or abs(self.v-1) > .0001:
            left, right = samples[np.maximum(0,k-1)], samples[np.minimum(k+2,len(samples)-1)]
            y = a+.5*frac*(b-left+frac*(2*left-5*a+4*b-right+frac*(3*(a-b)+right-left)))
        else:
            y = a*(1-frac)+b*frac
        y[(positions < 0) | (positions >= self.duration)] = 0
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        y = y[:, :2]*np.minimum(1, abs(v)*12)[:, None]

        def low(x, freq, slot):
            p = math.exp(-2*math.pi*freq/rate)
            result, self.memory[slot] = lfilter([1-p], [1, -p], x, axis=0, zi=self.memory[slot])
            return result

        gain, high, mid, bass, filt = self.knobs
        def eq(x):
            return 10**(x*(1.2 if x < 0 else .45))
        lo, body = low(y, 180, 0), low(y, 3200, 1)
        if bands is None:
            y = lo*eq(bass)+(body-lo)*eq(mid)+(y-body)*eq(high)
        else:
            low_gain, mid_gain, high_gain = (curve[:, None] for curve in bands)
            self.bass = float(low_gain[-1, 0])
            # Ещё один полюс на канале с убранным басом подавляет остаток
            # второй бочки. При единичных коэффициентах полосы дают исходный звук.
            middle = body-lo
            middle -= low(middle, 180, 4)*(1-low_gain)
            # Нормируем ВЧ на частоте Найквиста, иначе при низкой частоте
            # дискретизации тарелки почти полностью остаются в средней полосе.
            scale = .5*(1+math.exp(2*math.pi*3200/rate))
            top = mid_gain+scale*(high_gain-mid_gain)
            y = (lo*eq(bass)*low_gain + middle*eq(mid)*mid_gain
                 + (y-body)*eq(high)*top)
        if filt < 0:
            y = low(y, 20000*200**filt, 2)
        elif filt > 0:
            y -= low(y, 20*400**filt, 3)
        trim = self.audio.trim
        loud = getattr(self.audio,"lufs", -math.inf)
        if self.normal and math.isfinite(loud):
            trim = min(3.,10**((-16-loud)/20))
        y *= trim*2**gain
        if drive:
            y = np.tanh(y*drive)/drive
        if hiss or crackle:
            noise = self.rng.standard_normal(n)
            noise *= hiss+crackle*(self.rng.random(n)<3/rate)
            if bands is not None:
                noise *= bands[2]
            y += (noise*np.minimum(1,abs(v)))[:,None]
        self.monitor = y
        y = y*self.level
        self.meter = max(self.meter, np.max(abs(y)))
        return y


class Mixer:
    def __init__(self, rate=48000):
        self.rate = rate
        self.lock = RLock()
        self.decks = [Deck(), Deck()]
        self.volume = .75
        self.style = AUTOMIX_31
        self.limiter = self.over = False
        self.preview = None
        self.cross = .5
        self._fade_left = 0
        self.plan = self.finished = None
        self.link_bpm = None

    @property
    def visible(self):
        return self.preview or self

    def preview_plan(self, style=None):
        a, b = self.decks
        plan = transition(a.audio, b.audio, 0., 1., style=self.style if style is None else style)
        if plan.bars:
            plan.plan_recovery(b.audio.mix)
        return plan

    def start_preview(self, plan):
        # У копии свои иглы, фильтры и фейдеры. Общие только исходные записи.
        p = Mixer(self.rate)
        for deck, source in zip(p.decks, self.decks):
            deck.load(source.audio)
        p.volume, p.cross = 1., 0.
        p.schedule(0, plan)
        a, b = p.decks
        a.pos = max(0., plan.start-2)
        a.play, a.v = True, 1.
        b.pos = plan.cue
        p.remaining = round((plan.start-a.pos+plan.length+2)*self.rate)
        self.preview = p

    def fade_to(self, balance):
        """Смена вида сразу двигает ползунок, звук следует за ним за 20 мс."""
        with self.lock:
            if not self._fade_left:
                self._fade_pos = self.cross
            self.cross = balance
            self._fade_left = round(.020*self.rate)

    def _balance(self, n):
        target = self.cross
        if not self._fade_left:
            return target
        steps = np.minimum(np.arange(1, n+1), self._fade_left)
        positions = self._fade_pos + (target-self._fade_pos)*(steps/self._fade_left)
        self._fade_pos = positions[-1]
        self._fade_left -= min(n, self._fade_left)
        return positions[:, None]

    def cancel(self):
        self.plan = self.finished = None
        self.link_bpm = None
        for deck in self.decks:
            deck.bass, deck.returning = 1, False

    def queue(self, i, reserve=0, *, more=False):
        a, b = self.decks[i], self.decks[1-i]
        speed = 1 if a.returning else a.speed
        plan = transition(a.audio, b.audio, a.pos, speed, reserve*max(1., a.speed), self.style)
        if self.style == AUTOMIX_3 and plan.bars >= 16 and not (plan.clash or plan.bridge):
            bpm = 240*plan.bars/plan.length
            if (self.link_bpm and abs(bpm*a.speed-self.link_bpm) < .15
                    and abs(a.speed-1) <= .02 and abs(a.speed*plan.ratio-1) <= .02):
                # Сетка следующей пары уже проверена. Продлеваем темп не более
                # чем на одну связку A → B → C, без накопления поправок.
                plan.keep_tempo = True
            elif more and abs(speed*plan.ratio-1) <= .02:
                plan.wait_tempo = True
        if plan.bars:
            plan.plan_recovery(b.audio.mix)
        self.schedule(i, plan)

    def schedule(self, i, plan):
        self.side, self.plan = i, plan
        a = self.decks[i]
        if plan.keep_tempo:
            a.returning = False
        self.link_bpm = (240*plan.bars*(1 if a.returning else a.speed)/plan.length
                         if plan.wait_tempo else None)
        # На короткой записи возврат питча должен завершиться до новой фразы.
        available = (plan.start-a.pos)/max(1., a.speed)
        if a.returning and available < a.recovery-a.elapsed:
            a.recover(min(available, a.recovery-max(0., a.elapsed)))

    def automate(self, n):
        m = self.plan
        i = self.side
        a, b = self.decks[i], self.decks[1-i]
        if a.pos+n*a.speed/self.rate < min(m.start, a.duration):
            return
        if not m.active:
            a.returning = False
            if m.bars:
                a.v = a.speed
            b.speed = b.v = clamp(m.ratio*a.speed, .92, 1.08) if m.bars else 1.
            # Запуск может попасть в середину блока. У обеих дек один отсчёт времени.
            b.pos = m.cue+(a.pos-m.start)*b.speed/a.speed
            m.active = True
            b.play = True
        elapsed = a.pos-m.start+np.arange(1, n+1)*a.speed/self.rate
        f = np.clip(elapsed/max(m.length, 1/self.rate), 0., 1.)
        progress = smooth(f)
        self.cross = float(i+(1-2*i)*progress[-1])
        if m.bars:
            curves = blend(m, f)
        else:
            angle = progress*(math.pi/2)
            gains = np.cos(angle), np.sin(angle)
        out = np.zeros((n, 2), dtype="float32")
        for j, deck in enumerate((a, b)):
            y = deck.process(n, self.rate, curves[j] if m.bars else None)
            if y is not None:
                out += y if m.bars else y*gains[j][:, None]
        if f[-1] >= 1 or a.pos >= a.duration:
            self.cross = self.finished = 1-i
            a.play, a.v = False, 0
            a.bass = b.bass = 1
            if m.bars:
                delay = max(m.recovery_delay/b.speed, 12. if m.wait_tempo else 0.)
                b.recover(m.recovery_duration or 36., delay)
            self.plan = None
        return out

    def render(self, n):
        with self.lock:
            p = self.preview
            if p:
                out = p.render(n)
                p.remaining -= n
                if p.remaining <= 0:
                    self.preview = None
            else:
                out = self.automate(n) if self.plan else None
            if out is None:
                balance = self._balance(n)
                out = np.zeros((n, 2), dtype="float32")
                for i, deck in enumerate(self.decks):
                    y = deck.process(n, self.rate)
                    if y is not None:
                        out += y*np.cos((balance-i)*math.pi/2)
            for d in (() if p else self.decks):
                if d.click > 0:
                    t = np.arange(n)/self.rate
                    out += (.055*np.exp(-170*t)*np.sin(4900*t))[:,None]
                    d.click = 0
                if d.mechanics and d.v:
                    out += (.0008*np.sin(2*math.pi*50*(d.pos+np.arange(n)/self.rate))*min(1,abs(d.v)))[:,None]
            out *= self.volume
            self.over |= bool(np.max(np.abs(out))>=1)
            if self.limiter:
                out = np.sign(out)*(.88+.12*np.tanh((np.abs(out)-.88)/.12))*(np.abs(out)>.88)+out*(np.abs(out)<=.88)
            return np.clip(out, -1, 1)

    def callback(self, out, frames, timing, status):
        out[:] = self.render(frames)

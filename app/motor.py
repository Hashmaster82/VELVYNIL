"""Общий тактовый источник для звука, иглы и вращения винила."""
import math
from threading import RLock

import numpy as np
from scipy.signal import lfilter

from .music import transition


def clamp(x, low=0, high=1):
    return max(low, min(high, x))


class Deck:
    def __init__(self):
        self.level = .86
        self.knobs = [0.]*5
        self.load(None)

    def load(self, audio):
        self.audio = audio
        self.pos = self.v = self.meter = 0.
        self.play = self.held = self.returning = False
        self.target = None
        self.speed = self.bass = 1.
        self.memory = np.zeros((4, 1, 2))

    @property
    def duration(self):
        return self.audio.duration if self.audio else 0

    def release(self):
        if self.target is not None:
            self.pos = self.target
        self.v = 0
        self.held = False
        self.play = bool(self.audio)

    def process(self, n, rate):
        self.meter *= .85
        if self.returning:
            self.speed = 1+(self.speed-1)*math.exp(-n/(rate*2))
            if abs(self.speed-1) < .00001:
                self.speed, self.returning = 1, False
        drag = self.held and self.target is not None
        stop = self.held or not self.play
        target = clamp((self.target-self.pos)*70, -15, 15) if drag else 0 if stop else self.speed
        if not self.audio or (abs(self.v) < .0001 and abs(target) < .0001):
            self.v = 0
            return None
        tau = .004 if drag else .065 if stop else .032
        v = target+(self.v-target)*np.exp(-np.arange(1, n+1)/(rate*tau))
        self.v = v[-1]
        positions = self.pos+np.cumsum(v)/rate
        self.pos = clamp(positions[-1], 0, self.duration)
        if self.pos >= self.duration and self.v > 0:
            self.play = False
            self.v = 0
        samples = self.audio.samples
        indices = positions*self.audio.rate
        k = np.clip(indices, 0, len(samples)-1).astype(int)
        frac = np.clip(indices-k, 0, 1)[:, None]
        y = samples[k]*(1-frac)+samples[np.minimum(k+1, len(samples)-1)]*frac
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
        y = lo*(eq(bass)*self.bass)+(body-lo)*eq(mid)+(y-body)*eq(high)
        if filt < 0:
            y = low(y, 20000*200**filt, 2)
        elif filt > 0:
            y -= low(y, 20*400**filt, 3)
        y *= self.audio.trim*self.level*2**gain
        self.meter = max(self.meter, np.max(abs(y)))
        return y


class Mixer:
    def __init__(self, rate=48000):
        self.rate = rate
        self.lock = RLock()
        self.decks = [Deck(), Deck()]
        self.volume = .75
        self.cross = .5
        self._fade_left = 0
        self.plan = self.finished = None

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
        for deck in self.decks:
            deck.bass, deck.returning = 1, False

    def queue(self, i, reserve=0):
        self.side = i
        a, b = self.decks[i], self.decks[1-i]
        self.plan = transition(a.audio, b.audio, a.pos, 1 if a.returning else a.speed, reserve)

    def automate(self):
        m = self.plan
        i = self.side
        a, b = self.decks[i], self.decks[1-i]
        if a.pos < min(m.start, a.duration):
            return
        if not m.active:
            a.returning = False
            b.pos = b.audio.cue if m.bars else 0
            b.play = m.active = True
            b.speed = b.v = clamp(a.audio.bpm*a.speed/b.audio.bpm, .92, 1.08) if m.bars else 1
        f = clamp((a.pos-m.start)/max(m.length, .001))
        self.cross = i+(1-2*i)*f*f*(3-2*f)
        if m.bars:
            swap = clamp((f-.46)/.08)
            a.bass, b.bass = 1-.96*swap, .04+.96*swap
        if f >= 1 or a.pos >= a.duration:
            self.cross = self.finished = 1-i
            a.play, a.v = False, 0
            a.bass = b.bass = 1
            b.returning = True
            self.plan = None

    def render(self, n):
        with self.lock:
            if self.plan:
                self.automate()
            balance = self._balance(n)
            out = np.zeros((n, 2), dtype="float32")
            for i, deck in enumerate(self.decks):
                y = deck.process(n, self.rate)
                if y is not None:
                    out += y*np.cos((balance-i)*math.pi/2)
            out *= self.volume
            return np.clip(out, -1, 1)

    def callback(self, out, frames, timing, status):
        out[:] = self.render(frames)

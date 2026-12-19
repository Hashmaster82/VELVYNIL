"""Анализ вступления и концовки, выбор точек сведения."""
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .harmony import STEP, MusicMap, analyze_music, compatible


FPS = 100  # Шаг огибающих, отдельно от частоты дискретизации записи.


def envelopes(samples, rate):
    """RMS стереосигнала и трёх полос. Временные буферы ограничены 5 секундами."""
    rows = []
    poles = np.exp(-2*np.pi*np.array([160, 2400])/rate).astype('f')
    state = np.zeros((2, 1, samples.shape[1]), 'f')
    for offset in range(0, len(samples), 5*rate):
        x = samples[offset:offset+5*rate]
        indices = np.arange(0, len(x)*FPS, rate)//FPS
        counts = np.diff(np.append(indices, len(x)))*x.shape[1]

        def rms(y):
            return np.sqrt(np.add.reduceat(y*y, indices, axis=0).sum(axis=1)/counts)

        bands = [rms(x)]
        previous = 0
        for i, p in enumerate(poles):
            low, state[i] = signal.lfilter([1-p], [np.float32(1), -p], x, axis=0, zi=state[i])
            bands.append(rms(low-previous))
            previous = low
        rows.append(np.column_stack([*bands, rms(x-previous)]))
    return np.concatenate(rows)


@dataclass
class Grid:
    first: float
    beat: float
    confidence: float
    hits: np.ndarray = field(repr=False)

    @property
    def bpm(self):
        return 60/self.beat

    def stable(self, start, count):
        # Каждые два такта должны подтверждаться ударами на сетке.
        i = round((start-self.first)/self.beat)
        hits = self.hits[i:i+count]
        return (i >= 0 and len(hits) == count and self.confidence >= .35
                and np.all(hits.reshape(-1, 8).sum(axis=1) >= 5))


def grid(bands, offset):
    """Ищем период, затем уточняем фазу и темп по реальным атакам."""
    if len(bands) < 5*FPS:
        return None
    scale = np.percentile(bands, 95, axis=0)
    flux = np.maximum(0, np.diff(bands, axis=0, prepend=0))
    flux = np.minimum(1, flux/np.maximum(scale, max(.0001, scale.max()*.08)))
    onset = flux @ np.array([1., .45, .25])
    peaks = signal.find_peaks(np.r_[0, onset, 0], distance=7, height=.13)[0]-1
    if len(peaks) < 10:
        return None

    # Дробный период особенно важен для длинных переходов.
    pulse = gaussian_filter1d(onset, 1.2)
    pulse -= pulse.mean()
    corr = signal.correlate(pulse, pulse, mode="full", method="fft")[len(pulse)-1:]
    lags = np.arange(FPS*60/180, FPS*60/70, .1)
    score = sum(w*np.interp(k*lags, np.arange(len(corr)), corr)
                for k, w in ((1, 1.), (2, .65), (4, .35)))
    period = lags[score.argmax()]
    # При почти равных оценках предпочитаем сетку, на которую попадают
    # и бочка, и малый барабан через долю.
    if period/2 >= lags[0] and np.interp(period/2, lags, score) > .94*score.max():
        period /= 2
    # Совместная атака низа и середины отличает бочку от баса на слабой доле.
    strength = onset[peaks]+np.minimum(flux[peaks, 0], flux[peaks, 1])
    bins = np.rint(peaks*100/period).astype(int) % 100
    hist = np.bincount(bins, weights=strength, minlength=100)
    phase = gaussian_filter1d(hist, 4, mode="wrap").argmax()*period/100

    # Номер доли фиксирует пару для регрессии. Синкопы и дроби не тянут сетку.
    for tolerance in (6, 3):
        indices = np.rint((peaks-phase)/period).astype(int)
        near = abs(peaks-(phase+indices*period)) <= tolerance
        if near.sum() < 8:
            return None
        period, phase = np.polyfit(indices[near], peaks[near], 1, w=strength[near]**.5)
    bpm = 60*FPS/period
    if abs(bpm-round(bpm)) < .025:
        period = 60*FPS/round(bpm)
        phase = np.average(peaks[near]-indices[near]*period, weights=strength[near])
    aligned = abs(peaks-(phase+indices*period)) <= 2.5
    beats = indices[aligned]
    if len(beats) < 8:
        return None
    weights = flux[peaks[aligned], 0]+.1*strength[aligned]
    # Сильные повторяющиеся акценты помогают отличить затакт от начала такта.
    accents = np.bincount((beats-beats[0]) % 4, weights=weights, minlength=4)
    accents[0] *= 1.25
    first = beats[0]+accents.argmax()
    hits = np.zeros(max(0, beats[-1]-first+1), bool)
    hits[beats[beats >= first]-first] = True
    confidence = float(np.clip(score.max()/(2*corr[0]), 0, 1))
    return Grid(max(0., float((offset+phase+first*period)/FPS)), float(period/FPS),
                confidence, hits)


@dataclass
class Analysis:
    start: float
    end: float
    trim: float
    intro: Grid | None
    outro: Grid | None
    levels: np.ndarray = field(repr=False)
    fade_in: float = 0.
    fade_out: float = 0.
    music: MusicMap | None = field(default=None, repr=False)

    def dense(self, start, length):
        # Устойчивый средний регистр у обеих записей мешает длинному наложению.
        mid = self.levels[round(start*FPS):round((start+length)*FPS), 2]
        return len(mid) and np.median(mid)*self.trim > .07


def edge(levels, lo, hi, intro):
    # При смене темпа длинное окно может захватить соседнюю часть записи.
    for span in (56*FPS, 18*FPS):
        first, last = (lo, min(hi, lo+span)) if intro else (max(lo, hi-span), hi)
        g = grid(levels[first:last, 1:], first)
        if g:
            start = g.first if intro else g.first+(len(g.hits)-16)*g.beat
            distance = start-lo/FPS if intro else hi/FPS-start-16*g.beat
            if distance < 4*g.beat and g.stable(start, 16):
                return g
        if hi-lo <= 18*FPS:
            break
    return g


def analyze(samples, rate, *, rhythm_only=False):
    levels = envelopes(samples, rate)
    full = levels[:, 0]
    # При расчёте усиления не учитываем паузы между музыкальными частями.
    reference = np.percentile(full, 95)
    windows = np.arange(0, len(full), 40)
    power = np.add.reduceat(full**2, windows)/np.diff(np.append(windows, len(full)))
    active = power[power > max(.00001, reference*.08)**2]
    rms = np.sqrt(np.mean(active)) if len(active) else 0.
    peak = max(float(samples.max()), -float(samples.min()), .001)
    trim = float(min(3., .14/max(.001, rms), 1./peak))
    audible = np.flatnonzero(full > max(.0001, reference*.012))
    if not len(audible):
        return Analysis(0., len(samples)/rate, 1., None, None, levels)
    lo, hi = int(audible[0]), int(audible[-1])+1
    intro = edge(levels, lo, hi, True)
    outro = edge(levels, lo, hi, False)
    result = Analysis(max(0., (lo-1)/FPS), min(len(samples)/rate, (hi+5)/FPS),
                      trim, intro, outro, levels)
    if rhythm_only:
        return result
    result.music = analyze_music(samples, rate)
    # Сколько времени нужно тихому вступлению до рабочего уровня. Оставляем
    # запас в одно окно, чтобы пауза между ударами не считалась затуханием.
    body = windows[power > (.35*rms)**2]
    if len(body):
        result.fade_in = max(0., (body[0]-40-lo)/FPS)
        result.fade_out = max(0., (hi-body[-1]-80)/FPS)
    return result


@dataclass
class Plan:
    start: float
    length: float
    bars: int = 0
    active: bool = False
    cue: float = 0.
    ratio: float = 1.  # Секунды входящей записи на секунду уходящей.
    separate: bool = False


def voices_overlap(a, b, start, cue, length, ratio):
    if not a or not b or a.voice is None or b.voice is None or not a.voice.any() or not b.voice.any():
        return False
    # Проецируем интервалы голоса с первой деки на временную шкалу второй.
    slots = np.flatnonzero(a.voice)*STEP
    for slot in slots[(slots < start+length) & (slots+STEP > start)]:
        lo = cue+max(0., slot-start)*ratio
        hi = cue+min(length, slot+STEP-start)*ratio
        if b.voice[int(lo/STEP):int(np.ceil(hi/STEP))].any():
            return True
    return False


def free_transition(a, b, start, length, cue, speed):
    first, second = a.mix.music, b.mix.music
    if first and second and length > speed and not compatible(
            first.section_key(start, length), second.section_key(cue, length/speed), 1/speed):
        start, length = start+length-speed, speed
    if voices_overlap(first, second, start, cue, length, 1/speed):
        # Закрываем первый канал до открытия второго. Сохраняем начало слова.
        fade = min(length, .16*speed)
        return Plan(start+length-fade, fade, cue=cue, separate=True)
    return Plan(start, length, cue=cue)


def phrase_end(mix):
    """Ближайшая к концу граница фразы или целого такта на сетке аутро."""
    g = mix.outro
    end = g.first+len(g.hits)*g.beat
    if abs(end-mix.end) > 2*g.beat:
        return None
    intro = mix.intro
    if intro and abs(g.beat-intro.beat) < .001:
        # Сохраняем счёт тактов, но фазу берём у последних ударов.
        count = round((end-intro.first)/g.beat)
        for group in (16, 4):
            extra = count % group
            if mix.end-end+extra*g.beat < 4*g.beat:
                return end-extra*g.beat
    return end


def transition(a, b, pos, speed, reserve=0, style=0):
    x, y = a.mix.outro, b.mix.intro
    end = phrase_end(a.mix) if x else None
    if end and y and y.first-b.mix.start < 4*y.beat:
        # Разметка вдвое быстрее или медленнее также может совпадать по тактам.
        for factor in (1, .5, 2):
            ratio = y.beat/x.beat*factor
            pitch = ratio*speed
            if not .92 <= pitch <= 1.08:
                continue
            for bars in ((16,8,4), (16,8,4), (8,4), (4,), (), ())[style]:
                count = 4*bars
                length = count*x.beat
                start = end-length
                incoming = length*ratio
                if (start < pos+reserve or start < a.mix.start+length*.4
                        or y.first+incoming*1.4 > b.mix.end
                        or not x.stable(start, count) or not y.stable(y.first, int(count*factor))):
                    continue
                if bars > 4 and (abs(pitch-1) > .05 or factor != 1
                                 or a.mix.dense(start, length) and b.mix.dense(y.first, incoming)):
                    continue
                first, second = a.mix.music, b.mix.music
                if voices_overlap(first, second, start, y.first, length, ratio):
                    continue
                if first and second and not compatible(first.section_key(start, length),
                                                       second.section_key(y.first, incoming), ratio):
                    continue
                return Plan(start, length, bars, cue=y.first, ratio=ratio)

    if style in (4,5):
        length = max(0., min((3 if style == 4 else .12)*speed, a.mix.end-pos, b.duration*.3))
        return free_transition(a,b,max(pos,a.mix.end-length),length,b.mix.start,speed)
    # Не накладываем два несогласованных ритма на несколько секунд.
    if (style != 1 and end and y and y.first-b.mix.start < 4*y.beat and end-x.beat >= pos
            and not a.mix.fade_out and not b.mix.fade_in
            and x.stable(end-16*x.beat, 16) and y.stable(y.first, 16)):
        length = min(.9*min(x.beat, y.beat*speed), a.duration-(end-x.beat))
        if length > .05:
            return free_transition(a, b, end-x.beat, length, y.first, speed)

    # Тихим вступлениям даём время набрать громкость до затихания старой деки.
    left = max(0., a.mix.end-pos)
    left -= min(4., a.mix.fade_out, left*.25)
    seconds = 4+min(4., b.mix.fade_in)
    length = min(seconds*speed, left*.8, (b.mix.end-b.mix.start)*.35*speed)
    return free_transition(a, b, pos+left-length, length, b.mix.start, speed)

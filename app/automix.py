"""Анализ вступления и концовки, выбор точек сведения."""
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .harmony import MusicMap, analyze_music, compatible


FPS = 100  # Шаг огибающих, отдельно от частоты дискретизации записи.
AUTOMIX_2 = 6
AUTOMIX_3 = 7
AUTOMIX_31 = 8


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
    phrase: int | None = None  # Смещение фразы в долях от first.

    @property
    def bpm(self):
        return 60/self.beat

    def stable(self, start, count):
        # Допускаем сбивку, если соседние такты подтверждают тот же пульс.
        i = round((start-self.first)/self.beat)
        hits = self.hits[i:i+count]
        if i < 0 or len(hits) != count or self.confidence < .35:
            return False
        pairs = hits.reshape(-1, 8).sum(axis=1)
        return bool(np.all(pairs >= 5) or
                    (pairs.min() >= 3 and hits.mean() >= .72
                     and np.all(pairs[:-1]+pairs[1:] >= 10)))


def phrase_offset(g, levels):
    """Ищем повторяющиеся смены аранжировки, сравнивая соседние такты."""
    if len(g.hits) < 96:
        return None
    times = np.rint((g.first+np.arange(len(g.hits)+1)*g.beat)*FPS).astype(int)
    # Один случайный провал или всплеск не должен смещать всю фразу.
    power = levels[times[0]:times[-1], 1:]**2
    sums = np.vstack((np.zeros(3), np.cumsum(power, axis=0)))
    beats = sums[np.minimum(times-times[0], len(power))]
    bars = np.log(beats[4:]-beats[:-4]+1e-4)
    change = np.linalg.norm(bars[4:]-bars[:-4], axis=1)
    peaks = signal.find_peaks(change, distance=8, height=max(.45, 2*float(np.median(change))))[0]
    if len(peaks) < 2:
        return None
    for group, minimum in ((32, 2), (16, 3)):
        offsets = (peaks+4) % group
        votes = np.bincount(offsets, weights=np.minimum(2, change[peaks]), minlength=group)
        support = votes + .6*(np.roll(votes, 1)+np.roll(votes, -1))
        best = int(support.argmax())
        near = (offsets-best+1) % group <= 2
        if near.sum() >= minimum and support[best] >= .4*votes.sum():
            return best
    return None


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
    # На 128 долях даже ошибка в 0,1 кадра смещает фазу на 128 мс.
    # Уточняем период по повторам целых тактов до построения гистограммы.
    fine = period + np.arange(-.7, .701, .01)
    repeats = [k for k in (4, 8, 16, 24, 32) if k*period < len(pulse)*.65]
    if repeats:
        periodicity = sum(np.interp(k*fine, np.arange(len(corr)), corr) for k in repeats)
        period = fine[periodicity.argmax()]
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
    if abs(bpm-round(bpm)) < .025 and abs(bpm-round(bpm))*len(pulse)/bpm < .8:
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

    sections: list = field(default_factory=list, repr=False)

    def dense(self, start, length):
        # Две плотные партии требуют более узкого обмена в средней полосе.
        mid = self.levels[round(start*FPS):round((start+length)*FPS), 2]
        return len(mid) and np.median(mid)*self.trim > .07


def edge(levels, lo, hi, intro):
    # Выбираем самую длинную подтверждённую сетку у края. В коротком
    # окне соседняя часть с другим темпом не сдвигает фазу вступления.
    best, longest = None, 0
    spans = dict.fromkeys(min(hi-lo, seconds*FPS) for seconds in (84, 56, 32, 18))
    for span in spans:
        first, last = (lo, min(hi, lo+span)) if intro else (max(lo, hi-span), hi)
        g = grid(levels[first:last, 1:], first)
        if not g:
            continue
        if best is None:
            best = g
        distance = g.first-lo/FPS if intro else hi/FPS-g.first-len(g.hits)*g.beat
        if distance > (8 if intro else 4)*g.beat or g.hits.mean() < .55:
            continue
        for count in (128, 64, 32, 16):
            start = g.first if intro else g.first+(len(g.hits)-count)*g.beat
            if count > longest and g.stable(start, count):
                best, longest = g, count
                break
        if longest == 128 or (hi-lo <= span and longest*2 > len(g.hits)):
            break
    if best:
        best.phrase = phrase_offset(best, levels)
    return best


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
    # Перекрывающиеся окна позволяют найти пульс после свободного вступления
    # и до смены темпа. Анализ выполняется в потоке загрузки.
    for offset in range(lo, hi-40*FPS, 40*FPS):
        g = grid(levels[offset:min(hi, offset+84*FPS), 1:], offset)
        if g and g.confidence >= .35:
            g.phrase = phrase_offset(g, levels)
            result.sections.append(g)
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
    swap: float = .5  # Доля перехода, на которой меняется бас.
    mid_span: float = .8  # Ширина обмена средними относительно всего перехода.
    clash: bool = False
    recovery_delay: float = 0.
    recovery_duration: float = 0.
    mid_swap: float | None = None  # По умолчанию середина следует за басом.
    high_shift: float = 0.  # Доля перехода, + позднее вступление B, − ранний уход A.
    bridge: bool = False
    wait_tempo: bool = False
    keep_tempo: bool = False

    def plan_recovery(self, mix):
        # 24 такта по умолчанию. Ищем длинный провал атак баса и перкуссии.
        bar = self.length*self.ratio/self.bars
        self.recovery_duration = max(36., 24*bar)
        start = round((self.cue+self.length*self.ratio)*FPS)
        bands = mix.levels[start:start+90*FPS, 1:]
        seconds = len(bands)//FPS
        if seconds < 16:
            return
        attacks = np.maximum(0., np.diff(bands, axis=0, prepend=bands[:1]))
        peaks = attacks[:seconds*FPS].reshape(seconds, FPS, 3).max(axis=1)
        reference = np.percentile(peaks, 80, axis=0)
        quiet = np.all(peaks < np.maximum(reference*.28, .0001), axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
        for lo, hi in edges.reshape(-1, 2):
            if hi-lo >= 16:
                self.recovery_delay = float(lo+1)
                self.recovery_duration = min(self.recovery_duration, float(hi-lo-2))
                break


def free_transition(a, b, start, length, cue, speed):
    first, second = a.mix.music, b.mix.music
    if first and second and length > speed and not compatible(
            first.section_key(start, length), second.section_key(cue, length/speed), 1/speed):
        start, length = start+length-speed, speed
    return Plan(start, length, cue=cue)


def phrase_end(mix):
    """Ближайшая к концу граница фразы или целого такта на сетке аутро."""
    g = mix.outro
    count = len(g.hits)
    end = g.first+count*g.beat
    if abs(end-mix.end) > 4*g.beat+mix.fade_out:
        return None
    # Последний удар в обрезанном файле не гарантирует целую долю после него.
    if end > len(mix.levels)/FPS+.02:
        count -= 1
        end -= g.beat
    if g.phrase is not None:
        return end-(count-g.phrase) % 16*g.beat
    intro = mix.intro
    if intro and abs(g.beat-intro.beat) < .001:
        # Сохраняем счёт тактов, но фазу берём у последних ударов.
        from_intro = round((end-intro.first)/g.beat)
        for group in (16, 4):
            extra = from_intro % group
            if mix.end-end+extra*g.beat < 4*g.beat:
                return end-extra*g.beat
    return end


def bass_swap(a, b, start, cue, beat, ratio):
    """Предпочитаем границу фраз, где первый бас уходит, а второй вступает."""
    def energy(m, t, step):
        edges = np.rint((t+np.arange(0, 129, 16)*step)*FPS).astype(int)
        low = m.levels[:, 1]
        return np.array([np.mean(low[i:j]**2) for i, j in zip(edges, edges[1:])])

    left, right = energy(a, start, beat), energy(b, cue, beat*ratio)
    contrast = left/max(left.max(), 1e-6)-right/max(right.max(), 1e-6)
    # Без явного выигрыша сохраняем симметричный обмен через 16 тактов.
    score = np.cumsum(contrast)[[1, 3, 5]] + [0, .65, 0]
    return (.25, .5, .75)[score.argmax()]


def edge_transition(a, b, pos, speed, reserve=0, style=0):
    x, y = a.mix.outro, b.mix.intro
    end = phrase_end(a.mix) if x else None
    if end and y and y.first-b.mix.start < 8*y.beat+b.mix.fade_in:
        # Разметка вдвое быстрее или медленнее также может совпадать по тактам.
        for factor in (1, .5, 2):
            ratio = y.beat/x.beat*factor
            pitch = ratio*speed
            if not .92 <= pitch <= 1.08:
                continue
            for bars in ((32,16,8,4), (32,16,8,4), (16,8,4), (4,), (), ())[style]:
                count = 4*bars
                length = count*x.beat
                start = end-length
                incoming = length*ratio
                if (start < pos+reserve or start < a.mix.start+length*.4
                        or not x.stable(start, count)):
                    continue
                if bars > 4 and (abs(pitch-1) > .05 or factor != 1):
                    continue
                if bars == 32 and (abs(pitch-1) > .035 or length > .5*(end-a.mix.start)):
                    continue
                cue = y.first
                if y.phrase and y.phrase <= 16 and bars >= 8:
                    shifted = y.first+y.phrase*y.beat
                    if y.stable(shifted, count) and shifted+incoming*1.4 <= b.mix.end:
                        cue = shifted
                if cue+incoming*1.4 > b.mix.end or not y.stable(cue, int(count*factor)):
                    continue
                first, second = a.mix.music, b.mix.music
                clash = bool(first and second and not compatible(
                    first.section_key(start, length), second.section_key(cue, incoming), ratio))
                dense = a.mix.dense(start, length) and b.mix.dense(cue, incoming)
                swap = bass_swap(a.mix, b.mix, start, cue, x.beat, ratio) if bars == 32 else .5
                # При конфликте мелодий оставляем общее время перкуссии,
                # но быстро меняем ведущую партию у границы фразы.
                span = min(.25, 2/bars) if clash else .36 if dense else .8
                return Plan(start, length, bars, cue=cue, ratio=ratio, swap=swap,
                            mid_span=span, clash=clash)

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


def phrases(mix, incoming, bars, earliest, *, limit=None, allow_break=None):
    grids = [mix.intro if incoming else mix.outro, *mix.sections]
    seen = set()
    for g in grids:
        if not g:
            continue
        count = 4*bars
        length = count*g.beat
        if limit is not None:
            if incoming and g.first > mix.start+limit:
                continue
            if not incoming and g.first+len(g.hits)*g.beat < mix.end-limit:
                continue
        offset = g.phrase or 0
        if not incoming and g is mix.outro:
            end = phrase_end(mix)
            if end:
                offset = round((end-g.first)/g.beat) % 16
        for i in range(offset, len(g.hits)-count+1, 16):
            t = g.first+i*g.beat
            if t < earliest or t+length > mix.end+.02:
                continue
            if incoming:
                if t+1.4*length > mix.end:
                    continue
                skipped = t-mix.start
            else:
                if t < mix.start+length*(1 if bars == 32 else .4):
                    continue
                skipped = mix.end-t-length
            key = round(t, 1), round(g.bpm, 1)
            if key in seen or (limit is not None and skipped > limit):
                continue
            if not g.stable(t, count) and not (allow_break and allow_break(g, i, count)):
                continue
            seen.add(key)
            notes = mix.music.section_key(t, length) if mix.music else None
            yield skipped/(mix.end-mix.start), t, g, notes, mix.dense(t, length)


def transition(a, b, pos, speed, reserve=0, style=0):
    if style == AUTOMIX_3:
        from .automix3 import select
        return select(a, b, pos, speed, reserve)
    if style in (AUTOMIX_2, AUTOMIX_31):
        plan = _select(a, b, pos, speed, reserve, 0, preserve=True)
        if style == AUTOMIX_31 and plan.bars < 16:
            # Второй шанс для длинной фразы только на уходящей деке.
            # Не платим за неё более поздним входом B или конфликтом партий.
            longer = _select(a, b, pos, speed, reserve, 0, preserve=True, extend_to=plan.cue)
            if longer.bars == 16 and not longer.clash and longer.mid_span > .36:
                plan = longer
        if plan.bars in (16, 32):
            _arrange(plan, a.mix, b.mix, protect_accent=style == AUTOMIX_31)
        return plan
    return _select(a, b, pos, speed, reserve, style)


def _select(a, b, pos, speed, reserve, style, preserve=False, extend_to=None):
    base = edge_transition(a, b, pos, speed, reserve, style)
    if style >= 4:
        return base
    # При небольшом выигрыше сохраняем исходную длину обеих записей.
    def cost(bars, clash, dense, skipped):
        return 1.25*clash + .65*dense + skipped*1.6 - bars/16

    best = cost(base.bars, base.clash, base.mid_span == .36, 0) if base.bars else .85
    choice = None
    lengths = ((32,16,8,4), (32,16,8,4), (16,8,4), (4,))[style]
    if extend_to is not None:
        lengths = (16,)
    for bars in lengths:
        if -bars/16+.09 >= best:
            break
        left = sorted(phrases(a.mix, False, bars, pos+reserve), key=lambda p:p[0])
        if not left:
            continue
        right = sorted(phrases(b.mix, True, bars, 0), key=lambda p:p[0])
        if preserve:
            # Ограничиваем только поиск внутренних фраз. Отсчёт от слышимых
            # границ, уже проигранное время и начальная тишина не учитываются.
            fraction, seconds = (.25, 120) if extend_to is not None else (.2, 60)
            left = [p for p in left if p[0] <= fraction and a.mix.end-p[1]-4*bars*p[2].beat <= seconds]
            right = [p for p in right if p[0] <= .2 and p[1]-b.mix.start <= 60]
            if extend_to is not None:
                right = [p for p in right if p[1] <= extend_to+.02]
        for lost, start, x, k1, d1 in left:
            for skip, cue, y, k2, d2 in right:
                if cost(bars, False, False, lost+skip)+.09 >= best:
                    break
                ratio = y.beat/x.beat
                if abs(speed*ratio-1) > (.035 if bars == 32 else .05 if bars > 4 else .08):
                    continue
                clash = not compatible(k1, k2, ratio)
                dense = d1 and d2
                score = cost(bars, clash, dense, lost+skip)+.09
                if score < best:
                    best = score
                    choice = Plan(start, bars*4*x.beat, bars, cue=cue, ratio=ratio,
                                  mid_span=min(.25, 2/bars) if clash else .36 if dense else .8,
                                  clash=clash)
    if choice and choice.bars == 32:
        choice.swap = bass_swap(a.mix, b.mix, choice.start, choice.cue, choice.length/128, choice.ratio)
    return choice or base


def _bar_levels(mix, start, length, bars):
    """RMS низа и середины по тактам с учётом усиления исходной записи."""
    edges = np.rint(np.linspace(start, start+length, bars+1)*FPS).astype(int)
    levels = mix.levels[:, 1:3]
    edges = edges.clip(0, len(levels))
    if np.any(np.diff(edges) <= 0):
        return None
    return np.array([np.sqrt(np.mean(levels[i:j]**2, axis=0))
                     for i, j in zip(edges, edges[1:])]) * mix.trim


def _arrange(plan, a, b, *, protect_accent=False):
    left = _bar_levels(a, plan.start, plan.length, plan.bars)
    right = _bar_levels(b, plan.cue, plan.length*plan.ratio, plan.bars)
    if left is None or right is None:
        return
    if protect_accent and plan.bars == 32 and plan.swap != .5:
        if not _bass_support(left, right, plan.swap):
            plan.swap = .5
    center = round(plan.swap*plan.bars)
    if plan.bars == 16:
        # Проверяем сам стык и соседние такты. Тишина с обеих сторон
        # не должна выигрывать за счёт одинаково низких уровней.
        def jump(i):
            x, y = left[i-2:i, 0], right[i:i+2, 0]
            if min(x.min(), y.min()) < .015:
                return np.inf
            return max(abs(20*np.log10(x[-1]/y[0])),
                       abs(20*np.log10(x.mean()/y.mean())))

        candidates = (4, 12)
        if protect_accent:
            candidates = [i for i in candidates if _bass_support(left, right, i/16)]
        best = min(candidates, key=jump, default=8)
        baseline, alternative = jump(8), jump(best)
        if ((np.isfinite(baseline) or protect_accent) and np.isfinite(alternative)
                and alternative+3 <= baseline):
            plan.swap = best/16
            plan.mid_swap = .5

    if plan.clash or plan.mid_span <= .36:
        return
    # Если у одной деки есть свободное место в середине, оставляем
    # ведущую партию другой ещё на четыре такта или вводим её раньше.
    def leads(i):
        x, y = np.median(left[i:i+4, 1]), np.median(right[i:i+4, 1])
        if x >= .05 and y < .07 and x >= 1.6*y:
            return 1
        if y >= .05 and x < .07 and y >= 1.6*x:
            return -1
        return 0

    late = leads(center) == 1
    early = leads(center-4) == -1
    if late != early:
        plan.mid_swap = (center + (4 if late else -4))/plan.bars


def _bass_support(left, right, swap):
    """3.1 меняет центр только ради устойчивой опоры на соседней фразе."""
    # Берём именно те такты, на которых изменится источник низа. Рост
    # уровня на границе фраз сам по себе не повод переносить акцент.
    center, other = len(left)//2, round(swap*len(left))
    lo, hi = sorted((center, other))
    current, alternate = (left, right) if other < center else (right, left)
    old, new = current[lo:hi, 0], alternate[lo:hi, 0]
    # Не менее трёх из четырёх тактов выигрывают около 6 дБ.
    return np.mean((new >= .03) & (new >= 2*old)) >= .75

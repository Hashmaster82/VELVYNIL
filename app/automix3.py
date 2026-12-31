"""AUTOMIX 3.0. Сравнение фраз по огибающим до запуска аудиоперехода."""
from heapq import nsmallest

import numpy as np

from .automix import FPS, Plan, bass_swap, edge_transition, phrases
from .harmony import compatible
from .motor import blend


def _break(g, i, count):
    """Один короткий пропуск между двумя подтверждёнными участками сетки."""
    if count < 64 or g.confidence < .55:
        return False
    hits = g.hits[i:i+count]
    edges = np.flatnonzero(np.diff(np.r_[False, ~hits, False]))
    gaps = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b-a >= 4]
    if len(gaps) != 1:
        return False
    a, b = gaps[0]
    return (a >= 16 and b <= count-16 and b-a <= 16 and
            hits[:a].mean() >= .85 and hits[b:].mean() >= .85 and
            hits[a-8:a].all() and hits[b:b+8].all())


def _options(mix, incoming, bars, earliest):
    limit = min(60., .2*(mix.end-mix.start))
    for _, t, g, key, dense in phrases(mix, incoming, bars, earliest,
                                       limit=limit, allow_break=_break):
        count = 4*bars
        gap = None
        if not g.stable(t, count):
            # Брейк принимаем только при реальном затишье в нижней полосе.
            i = round((t-g.first)/g.beat)
            edges = np.flatnonzero(np.diff(np.r_[False, ~g.hits[i:i+count], False]))
            a, b = max(zip(edges[::2], edges[1::2]), key=lambda pair: pair[1]-pair[0])
            low = mix.levels[:, 1]
            def rms(j, k):
                x = low[round((t+j*g.beat)*FPS):round((t+k*g.beat)*FPS)]
                return np.sqrt(np.mean(x*x)) if len(x) else 0.
            if rms(a, b) >= .4*min(rms(a-8, a), rms(b, b+8)):
                continue
            gap = (float(a/count), float(b/count))
        yield t, g, key, dense, gap


def _skip(a, b, plan):
    tail = max(0., a.end-plan.start-plan.length)
    head = max(0., plan.cue-b.start)
    relative = tail/max(.01, a.end-a.start)+head/max(.01, b.end-b.start)
    # Потеря минуты музыки ради короткого сведения особенно нежелательна.
    return 1.6*relative + .012*(tail+head) + .022*max(0., tail+head-plan.length-12)


def _cost(a, b, p):
    return (_skip(a, b, p)+1.9*p.clash+.5*(p.mid_span == .36)+.18*p.bridge
            -p.bars/16)


def _covers_gap(mix, start, length, bars, gap):
    # Сетка может держаться на одних тарелках. Проверяем, что на другой
    # деке в каждом такте брейка действительно остаётся опора внизу.
    lo, hi = gap
    count = max(1, round(bars*(hi-lo)))
    edges = np.rint((start+np.linspace(lo, hi, count+1)*length)*FPS).astype(int)
    low = mix.levels[:, 1]
    return all(np.sqrt(np.mean(low[i:j]**2))*mix.trim >= .015
               for i, j in zip(edges, edges[1:]))


def _candidates(a, b, pos, speed, reserve):
    for bars in (32, 16, 8, 4):
        left = list(_options(a, False, bars, pos+reserve))
        if not left:
            continue
        right = list(_options(b, True, bars, 0))
        pairs = []
        for start, x, k1, d1, gap1 in left:
            for cue, y, k2, d2, gap2 in right:
                ratio = y.beat/x.beat
                if abs(speed*ratio-1) > (.035 if bars == 32 else .05 if bars > 4 else .08):
                    continue
                clash = not compatible(k1, k2, ratio)
                bridge = bool(gap1 or gap2)
                if bridge and (clash or (gap1 and gap2) or min(x.confidence, y.confidence) < .55):
                    continue
                p = Plan(start, 4*bars*x.beat, bars, cue=cue, ratio=ratio,
                         clash=clash, bridge=bridge,
                         mid_span=min(.25, 2/bars) if clash else .36 if d1 and d2 else .8)
                if bridge:
                    if gap1 and not _covers_gap(b, cue, p.length*ratio, bars, gap1):
                        continue
                    if gap2 and not _covers_gap(a, start, p.length, bars, gap2):
                        continue
                    p.swap = gap1[0] if gap1 else gap2[1]
                    p.mid_swap = .5
                pairs.append((_cost(a, b, p), p))
        # Ограничиваем дорогую оценку, не тратим места на дубли сетки.
        seen = set()
        for _, p in nsmallest(20, pairs, key=lambda pair: pair[0]):
            key = round(p.start), round(p.cue)
            if key in seen:
                continue
            seen.add(key)
            yield p
            if len(seen) == 4:
                break


def _bands(mix, start, duration, bars):
    edges = np.rint(np.linspace(start, start+duration, bars*4+1)*FPS).astype(int)
    edges = edges.clip(0, len(mix.levels))
    sizes = np.diff(edges)
    if sizes.min() <= 0:
        return None
    power = mix.levels[edges[0]:edges[-1], 1:4]**2
    beats = np.add.reduceat(power, edges[:-1]-edges[0], axis=0)/sizes[:, None]
    return np.sqrt(beats)*mix.trim


def _middle(p, a, b):
    # В конфликтной середине сохраняем быстрый обмен. Иначе сравниваем
    # двух- и четырёхтактовые окончания партии с паузами на другой деке.
    if p.clash or p.mid_span <= .36 or p.bars < 16:
        return
    center = round((p.mid_swap if p.mid_swap is not None else p.swap)*p.bars)
    best = .012
    for delta in (-2, 2, -4, 4):
        j = center+delta
        if not 2 <= j <= p.bars-2:
            continue
        lo, hi = sorted((j, center))
        x, y = (a, b) if delta > 0 else (b, a)
        lead = x[lo:hi, 1]
        space = y[lo:hi, 1]
        if lead.mean() < .05 or space.mean() >= .07:
            continue
        score = (lead-1.4*space).mean()*np.sqrt(abs(delta))
        if score > best:
            best, p.mid_swap = score, j/p.bars


def _attack_phase(mix, start, duration, bars):
    """Фаза повторяющейся атаки баса вблизи обмена, в долях периода."""
    beat = duration/(4*bars)
    indices = np.rint((start+beat*(np.arange(4*bars)[:, None]
                                    +np.arange(-8, 9)/32))*FPS).astype(int)
    low = mix.levels[:, 1]
    samples = low[np.clip(indices, 0, len(low)-1)]
    pulse = np.maximum(0, np.diff(samples, axis=1)).mean(axis=0)
    if pulse.max()*mix.trim < .006 or pulse.max() < 2*pulse.mean():
        return None
    return int(pulse.argmax())/32


def _evaluate(p, a, b):
    """Прогноз RMS по долям без декодирования и рендера в обратном вызове."""
    x = _bands(a, p.start, p.length, p.bars)
    y = _bands(b, p.cue, p.length*p.ratio, p.bars)
    if x is None or y is None:
        return np.inf
    left, right = [np.sqrt(np.mean(z.reshape(p.bars, 4, 3)**2, axis=1)) for z in (x, y)]
    if p.bars >= 16 and not p.bridge:
        if p.bars == 32:
            p.swap = bass_swap(a, b, p.start, p.cue, p.length/128, p.ratio)
        # Не переносим обмен ради мелкой разницы, особенно в брейках.
        def jump(swap):
            j = round(swap*p.bars)
            old, new = left[j-2:j, 0], right[j:j+2, 0]
            if min(old.mean(), new.mean()) < .015:
                return np.inf
            return max(abs(20*np.log10((old[-1]+.001)/(new[0]+.001))),
                       abs(20*np.log10((old.mean()+.001)/(new.mean()+.001))))
        best = min((.25, .5, .75), key=jump)
        if np.isfinite(jump(best)) and jump(best)+3 <= jump(p.swap):
            p.mid_swap, p.swap = p.swap, best
    _middle(p, left, right)
    # При конкурирующих тарелках более громкий верх вводим позже
    # или убираем раньше. Слабые верха оставляем на классической кривой.
    if p.bars >= 8:
        l, r = np.percentile([x[:, 2], y[:, 2]], 80, axis=1)
        if min(l, r) > .008 and max(l, r) > 1.35*min(l, r):
            p.high_shift = (1 if r > l else -1)*min(.25, 4/p.bars)
    f = (np.arange(len(x))+.5)/len(x)
    ga, gb = blend(p, f)
    power = (np.stack(ga, axis=1)*x)**2 + (np.stack(gb, axis=1)*y)**2
    levels = 10*np.log10(power.reshape(p.bars, 4, 3).mean(axis=1)+1e-5)
    j = round(p.swap*p.bars)
    # Различаем краткий акцент и длительную потерю опоры. После паузы
    # с нарастанием не пытаемся искусственно выровнять уровень.
    step = levels[j]-levels[j-1]
    sustained = levels[j:j+4, 0].mean()-levels[max(0, j-4):j, 0].mean()
    low = min(abs(step[0]), abs(sustained))
    if step[0] < -4 and levels[j+1:j+5, 0].max(initial=-100) >= levels[j-1, 0]-2:
        low *= .3
    # Входящая фраза может закончиться тишиной сразу после ухода A.
    end = p.cue+p.length*p.ratio
    future = b.levels[round(end*FPS):round((end+4*p.length*p.ratio/p.bars)*FPS), 1:]
    silence = len(future) and np.max(future)*b.trim < .01
    # У одинакового BPM могут различаться фазы низких ударов. Оцениваем
    # только уверенные атаки в четырёх тактах вокруг обмена.
    offset = (j-2)*p.length/p.bars
    window = 4*p.length/p.bars
    phase_a = _attack_phase(a, p.start+offset, window, 4)
    phase_b = _attack_phase(b, p.cue+offset*p.ratio, window*p.ratio, 4)
    double = phase_a is not None and phase_b is not None and abs(phase_a-phase_b) >= .094
    return (.45*double+.65*silence+.16*max(0., low-2.5)+.05*max(0., abs(step[1])-4)
            +.045*max(0., np.max(np.abs(np.diff(levels[:, 2])))-6))


def select(first, second, pos, speed, reserve):
    a, b = first.mix, second.mix
    base = edge_transition(first, second, pos, speed, reserve)
    best = np.inf if base.bars else 1.35
    choice = base
    for p in ([base] if base.bars else []) + list(_candidates(a, b, pos, speed, reserve)):
        cost = _cost(a, b, p)+_evaluate(p, a, b)
        # При почти равной оценке оставляем переход по краям записей.
        if cost + (.08 if choice is base and p is not base else 0.) < best:
            choice, best = p, cost
    return choice

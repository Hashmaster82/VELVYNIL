"""Локальный кэш анализа. В базе только числа и массивы без pickle."""
from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import sqlite3

import numpy as np

from .automix import Analysis, Grid, analyze, edge_transition, FPS
from .harmony import MusicMap

HOME = Path(os.getenv("LOCALAPPDATA") or Path.home())/"VELVYNIL"
MOODS = ["Разогрев", "Вечеринка", "Ночной эфир", "Закат"]


def pack(m):
    data = dict(levels=m.levels, notes=m.music.notes,
                tonic=-1 if m.music.tonic is None else m.music.tonic,
                meta=[m.start, m.end, m.trim, m.fade_in, m.fade_out, m.lufs])
    data["count"] = len(m.sections)
    for name, g in [("intro", m.intro), ("outro", m.outro), *enumerate(m.sections)]:
        name = str(name)
        if g:
            data[name] = [g.first, g.beat, g.confidence, -1 if g.phrase is None else g.phrase]
            data[name+"hits"] = g.hits
    buf = BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def unpack(blob):
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        def grid(name):
            if name in data:
                first, beat, confidence, phrase = map(float, data[name])
                return Grid(first, beat, confidence, data[name+"hits"],
                            None if phrase < 0 else int(phrase))
        k = int(data["tonic"])
        music = MusicMap(data["notes"], None if k < 0 else k)
        start, end, trim, fi, fo, loud = map(float, data["meta"])
        m = Analysis(start, end, trim, grid("intro"), grid("outro"), data["levels"], fi, fo, music)
        m.sections = [grid(str(i)) for i in range(int(data["count"]))]
        m.lufs = loud
        return m


def cached(path, samples, rate):
    db = None
    key = None
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        import importlib.util
        key = (f"6/{stat.st_size}/{stat.st_mtime_ns}/{rate}/{len(samples)}/"
               f"{bool(importlib.util.find_spec('pyloudnorm'))}")
        db = sqlite3.connect(HOME/"analysis.db", timeout=1)
        db.execute("CREATE TABLE IF NOT EXISTS tracks(path TEXT PRIMARY KEY, stamp TEXT, data BLOB)")
        row = db.execute("SELECT data FROM tracks WHERE path=? AND stamp=?", (str(path), key)).fetchone()
        if row:
            try:
                return unpack(row[0])
            except Exception:
                pass
    except (OSError, sqlite3.Error):
        pass
    finally:
        if db:
            db.close()
    m = analyze(samples, rate)
    m.lufs = float("-inf")
    if len(samples) >= rate*.4 and rate >= 8000:
        try:
            import pyloudnorm
            # Считаем длинные записи частями, ограничивая память фильтров.
            meter = pyloudnorm.Meter(rate)
            chunks = np.array_split(samples[:, :2], max(1, (len(samples)+rate*120-1)//(rate*120)))
            power = [10**(meter.integrated_loudness(c)/10) for c in chunks]
            if sum(power):
                m.lufs = float(10*np.log10(np.mean(power)))
        except (ImportError, ValueError, ZeroDivisionError):
            pass
    if db and key and m.music:
        try:
            with closing(sqlite3.connect(HOME/"analysis.db")) as conn, conn:
                conn.execute("REPLACE INTO tracks VALUES(?,?,?)", (str(path), key, pack(m)))
        except sqlite3.Error:
            pass
    return m


def describe(audio):
    m = audio.mix
    # Доля активного баса и контраст атак после выравнивания громкости.
    bands = m.levels*m.trim
    energy = float(np.clip(4*bands[:,1].mean()+10*np.abs(np.diff(bands[:,0])).mean(),0,1)) if len(bands)>1 else 0
    sections = []
    step = 8*FPS
    for i in range(0,len(bands),step):
        block = bands[i:i+step]
        if not i:
            label = "вступление"
        elif i+step >= len(bands):
            label = "концовка"
        elif block[:,1].mean() > 1.6*bands[i-step:i,1].mean()+.01:
            label = "дроп"
        else:
            label = "основная часть"
        if not sections or sections[-1][1]!=label:
            sections.append((i//FPS,label))
    return energy, sections


def _energy_path(tracks, mood):
    # Размещаем доступные уровни по форме сета. Абсолютная цель могла
    # оставить самый тихий трек на конец разогрева.
    energy = sorted(t.energy for t in tracks if hasattr(t, "profile"))
    if not energy:
        return [0.]
    contour = np.interp(np.linspace(0., 1., len(energy)), (0., .35, .65, .8, 1.), (
        (.18, .38, .6, .55, .85),   # Разогрев
        (.65, .9, .78, .7, .95),   # Вечеринка
        (.22, .33, .42, .25, .2),  # Ночной эфир
        (.85, .65, .5, .38, .15),  # Закат
    )[mood])
    path = np.empty(len(energy))
    path[np.argsort(contour, kind="stable")] = energy
    return path.tolist()


def smart_order(tracks, current, mood, *, advanced=False):
    remaining = [t for t in tracks if t is not current]
    result = []
    if advanced:
        path = _energy_path(remaining, mood)
    while remaining:
        if advanced:
            target = path[min(len(result), len(path)-1)]
            after = path[min(len(result)+1, len(path)-1)]
        else:
            x = len(result)/max(1,len(tracks)-1)
            target = (x,.85,.25,1-x)[mood]
        def score(t):
            if not hasattr(t,"profile"):
                return 100
            cost = abs(t.energy-target)
            if hasattr(current,"profile"):
                plan = edge_transition(current.profile,t.profile,0,1)
                cost += .65*(1-plan.bars/32) + .3*plan.clash
                cost += min(.55, abs((t.bpm or 0)-(current.bpm or 0))/40)
            if advanced:
                # Не заканчиваем на записи, из которой будет трудно выйти.
                # Для второго шага достаточно чисел из готовых профилей.
                future = (abs(n.energy-after)+min(.6, abs((n.bpm or 0)-(t.bpm or 0))/20)
                          for n in candidates if n is not t and hasattr(n, "profile"))
                cost += .45*min(future, default=0.)
                if hasattr(current, "energy"):
                    cost += .4*max(0., abs(t.energy-current.energy)-.22)
            return cost
        # Сравниваем полные переходы только у ближайших кандидатов.
        if len(remaining)>12:
            def rough(t):
                if not hasattr(t,"profile"):
                    return 100
                return abs(t.energy-target)+(min(.55,abs((t.bpm or 0)-(current.bpm or 0))/40) if current else 0.)
            candidates = sorted(remaining,key=rough)[:12]
        else:
            candidates = remaining
        current = min(candidates,key=score)
        remaining.remove(current)
        result.append(current)
    return result

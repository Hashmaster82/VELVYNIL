"""Локальный кэш анализа. В базе только числа и массивы без pickle."""
from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import sqlite3

import numpy as np

from .automix import Analysis, Grid, analyze, transition, FPS
from .harmony import MusicMap, MODEL

HOME = Path(os.getenv("LOCALAPPDATA") or Path.home())/"VELVYNIL"
MOODS = ["Разогрев", "Вечеринка", "Ночной эфир", "Закат"]


def pack(m):
    data = dict(levels=m.levels, notes=m.music.notes,
                voice=[] if m.music.voice is None else m.music.voice,
                tonic=-1 if m.music.tonic is None else m.music.tonic,
                meta=[m.start, m.end, m.trim, m.fade_in, m.fade_out, m.lufs])
    for name in ("intro", "outro"):
        g = getattr(m, name)
        if g:
            data[name] = [g.first, g.beat, g.confidence]
            data[name+"hits"] = g.hits
    buf = BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def unpack(blob):
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        def grid(name):
            if name in data:
                return Grid(*map(float, data[name]), data[name+"hits"])
        k, v = int(data["tonic"]), data["voice"]
        music = MusicMap(data["notes"], v if len(v) else None, None if k < 0 else k)
        start, end, trim, fi, fo, loud = map(float, data["meta"])
        m = Analysis(start, end, trim, grid("intro"), grid("outro"), data["levels"], fi, fo, music)
        m.lufs = loud
        return m


def cached(path, samples, rate):
    db = None
    key = None
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        import importlib.util
        key = (f"2/{stat.st_size}/{stat.st_mtime_ns}/{rate}/{len(samples)}/"
               f"{MODEL.stat().st_mtime_ns if MODEL.exists() else 0}/"
               f"{bool(importlib.util.find_spec('onnxruntime'))}/"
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
        voice = m.music.voice if m.music else None
        singing = voice is not None and voice[int(i/48):int((i+step)/48)].any()
        if not i:
            label = "вступление"
        elif i+step >= len(bands):
            label = "концовка"
        elif singing:
            label = "припев" if block[:,0].mean() > bands[:,0].mean()*1.1 else "куплет"
        elif block[:,1].mean() > 1.6*bands[i-step:i,1].mean()+.01:
            label = "дроп"
        else:
            label = "инструментал"
        if not sections or sections[-1][1]!=label:
            sections.append((i//FPS,label))
    return energy, sections


def smart_order(tracks, current, mood):
    remaining = [t for t in tracks if t is not current]
    result = []
    while remaining:
        x = len(result)/max(1,len(tracks)-1)
        target = (x,.85,.25,1-x)[mood]
        def score(t):
            if not hasattr(t,"profile"):
                return 100
            cost = abs(t.energy-target)
            if hasattr(current,"profile"):
                plan = transition(current.profile,t.profile,0,1)
                cost += .65*(1-plan.bars/16)+plan.separate
                cost += min(.55, abs((t.bpm or 0)-(current.bpm or 0))/40)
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

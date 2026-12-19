"""Чтение треков, плейлистов и анализ ритма."""
from dataclasses import dataclass
import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
from mutagen.id3 import ID3, error
from mutagen.mp3 import MP3
from scipy import signal
import soundfile as sf

ASSETS = Path(__file__).parent / "assets"
MAX_HEADER = 8 * 1024**2


@dataclass(eq=False)
class Track:
    path: Path
    demo: bool = False

    @classmethod
    def read(cls, path, demo=False):
        return cls(path.absolute(), demo)


def stored_path(source, folder):
    try:
        return Path(os.path.relpath(source, folder)).as_posix()
    except ValueError:  # Разные диски Windows.
        return source.as_posix()


def save(path, tracks, shuffle):
    if path.suffix.lower() != ".velvynil" or not tracks:
        raise ValueError("Нужны непустой список и расширение .velvynil")
    entries = [stored_path(t.path, path.parent) for t in tracks]
    data = json.dumps(dict(format="VELVYNIL/2", tracks=entries,
                           order="random" if shuffle else "ordered"),
                      ensure_ascii=False, indent=2).encode()
    if len(data) > MAX_HEADER:
        raise ValueError("Слишком большой список")
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class LegacyPlaylist(ValueError):
    """В SpinDeck/1 нет путей, только встроенные записи."""


def unpack(path, extract_to=None):
    invalid = ValueError("Некорректный плейлист VELVYNIL")
    with path.open("rb") as src:
        size = os.fstat(src.fileno()).st_size
        n = int.from_bytes(src.read(4), "little")
        legacy = 0 < n <= MAX_HEADER and n <= size-4
        if not legacy:
            if size > MAX_HEADER:
                raise invalid
            src.seek(0)
            n = size
        obj = json.loads(src.read(n).decode("utf-8-sig"))
        formats = ("SpinDeck/1",) if legacy else ("VELVYNIL/2", "SpinDeck/2")
        if (not isinstance(obj, dict) or obj.get("format") not in formats
                or obj.get("order") not in ("random", "ordered")
                or not isinstance(obj.get("tracks"), list) or not obj["tracks"]):
            raise invalid
        entries = obj["tracks"]
        shuffle = obj["order"] == "random"
        if not legacy:
            tracks = []
            for name in entries:
                if not isinstance(name, str) or "\x00" in name or Path(name).suffix.lower() != ".mp3":
                    raise invalid
                source = Path(name)
                if source.anchor and not source.is_absolute():
                    raise invalid
                tracks.append(Track.read(Path(os.path.abspath(path.parent / source))))
            return tracks, shuffle

        total = 0
        for item in entries:
            if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                    or type(item.get("size")) is not int or item["size"] <= 0):
                raise invalid
            total += item["size"]
        if total != size-src.tell():
            raise invalid
        if extract_to is None:
            raise LegacyPlaylist()
        return extract_tracks(src, entries, extract_to), shuffle


def extract_tracks(src, entries, folder):
    # Отдельный каталог и порядковые номера защищают от совпадений имён.
    dest = Path(mkdtemp(prefix="VELVYNIL-", dir=folder))
    tracks = []
    for index, item in enumerate(entries, 1):
        stem = re.sub(r'[^\w .()-]', "_", Path(item["name"]).stem)[:80]
        target = dest / f"{index:03} {stem}.mp3"
        with target.open("xb") as out:
            remaining = item["size"]
            while remaining:
                block = src.read(min(remaining, 1024*1024))
                if not block:
                    raise ValueError("Неполный файл VELVYNIL")
                out.write(block)
                remaining -= len(block)
        tracks.append(Track.read(target))
    return tracks


def label(tags, fallback):
    if not tags:
        return fallback, None
    title = " — ".join(filter(None, (
        str(tags.get("TPE1", "")), str(tags.get("TIT2", fallback)))))
    pictures = tags.getall("APIC")
    front = max(pictures, key=lambda p: p.type == 3, default=None)
    return title or fallback, front.data if front else None


def metadata(path):
    with path.open("rb") as src:
        mp3 = MP3(src)
        title, cover = label(mp3.tags, path.stem)
        return title, cover, mp3.info.length


class Audio:
    def __init__(self, track):
        self.track = track
        with track.path.open("rb") as src:
            try:
                tags = ID3(src)
            except (error, ValueError, EOFError):
                tags = None
            self.title, self.cover = label(tags, track.path.stem)
            del tags
            src.seek(0)
            self.samples, self.rate = sf.read(src, dtype="float32", always_2d=True)
        if not len(self.samples):
            raise ValueError("Пустой трек")
        self.duration = len(self.samples)/self.rate
        mono = self.samples[:, 0]
        self.trim = np.clip(.14/max(.001, np.sqrt(np.mean(mono**2))), .45, 1.35)
        points = np.linspace(0, len(mono)-1, 480, dtype=int)
        self.peaks = np.maximum.reduceat(abs(mono), points)
        # Энергия баса в интервалах по 10 мс.
        alpha = 1-math.exp(-2*math.pi*160/self.rate)
        bass = signal.lfilter([alpha], [1, alpha-1], mono)
        indices = np.arange(0, len(mono), self.rate/100).astype(int)
        energy = np.sqrt(np.add.reduceat(bass*bass, indices))
        flux = np.maximum(0, np.diff(energy, prepend=0))
        first = np.argmax(flux >= flux.max()*.2)
        last = len(flux)-1-np.argmax(flux[::-1] >= flux.max()*.04)
        self.end = min(self.duration, last/100+.6)
        f = flux[first:first+12000]
        def corr(n):
            return np.sum(f[n:]*f[:-n])
        best, lag = max((corr(l)+.5*corr(2*l), l) for l in range(34, 81))
        power = np.sum(f*f)
        self.confidence = best/max(power, 1e-12)
        self.bpm, self.cue = 0, first/100
        if power == 0:
            return
        score = 0
        times = np.arange(len(f))
        for k in range(math.ceil(60000/(lag+1)), math.floor(60000/(lag-1))+1):
            bins = np.rint(times*(lag*k/60000)).astype(int) % lag
            hits = np.bincount(bins, weights=f, minlength=lag)
            hits += .65*(np.roll(hits, 1)+np.roll(hits, -1))
            j = int(hits.argmax())
            if hits[j] > score:
                score, self.bpm = hits[j], k/10
                self.cue = max(0, (first+(j-lag if j > lag*.8 else j)-1)/100)


@dataclass
class Plan:
    start: float
    length: float
    bars: int = 0
    active: bool = False


def transition(a, b, pos, speed, reserve=0):
    ratio = a.bpm*speed/(b.bpm or 1)
    if min(a.confidence, b.confidence) > .34 and .92 <= ratio <= 1.08:
        bar = 240/a.bpm
        for bars in (16, 8, 4):
            length = bar*bars
            start = a.cue+math.floor((a.end-a.cue-length+.03)/(8*bar))*8*bar
            if reserve and start < pos+reserve:
                start = a.cue+math.floor((a.end-a.cue-length+.03)/(4*bar))*4*bar
            if start >= pos+reserve and b.end-b.cue > length*ratio/speed+1:
                return Plan(start, length, bars)
    left = max(.02, a.end-pos)
    length = min(4*speed, left*.8, b.duration*.35*speed)
    return Plan(pos+left-length, length)

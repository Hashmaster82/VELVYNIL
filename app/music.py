"""Чтение треков, плейлистов и анализ ритма."""
from dataclasses import dataclass
from enum import IntEnum
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
from mutagen.id3 import ID3, error
from mutagen.mp3 import MP3
import soundfile as sf

from . import catalog
from .automix import Plan, analyze, transition

ASSETS = Path(__file__).parent / "assets"
FORMATS = (".mp3", ".wav", ".flac", ".ogg")
MAX_HEADER = 8 * 1024**2


class Order(IntEnum):
    ORDERED = 0
    RANDOM = 1
    TEMPO = 2
    SMART = 3


@dataclass(eq=False)
class Track:
    path: Path
    demo: bool = False
    bpm: float | None = None

    @classmethod
    def read(cls, path, demo=False):
        return cls(path.absolute(), demo)


def stored_path(source, folder):
    try:
        return Path(os.path.relpath(source, folder)).as_posix()
    except ValueError:  # Разные диски Windows.
        return source.as_posix()


def save(path, tracks, order):
    if path.suffix.lower() != ".velvynil" or not tracks:
        raise ValueError("Нужны непустой список и расширение .velvynil")
    entries = [stored_path(t.path, path.parent) for t in tracks]
    playlist = dict(format="VELVYNIL/2", tracks=entries, order=Order(order).name.lower())
    # Ноль означает, что анализ завершён, но устойчивый ритм не найден.
    if any(t.bpm is not None for t in tracks):
        playlist["bpm"] = [t.bpm for t in tracks]
    data = write_playlist(path, playlist)
    return PlaylistFile(path, tracks, data)


def write_playlist(path, playlist, expected=None):
    data = json.dumps(playlist, ensure_ascii=False, indent=2, allow_nan=False).encode()
    if len(data) > MAX_HEADER:
        raise ValueError("Слишком большой список")
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        temp.write_bytes(data)
        if expected is not None:
            with path.open("rb") as src:
                if src.read(len(expected)+1) != expected:
                    raise ValueError("После открытия файл изменился.")
        os.replace(temp, path)
        return data
    finally:
        temp.unlink(missing_ok=True)


class PlaylistFile:
    """Автосохранение только BPM для строк, уже записанных в файл."""

    def __init__(self, path, tracks, data):
        self.path = path
        self.tracks = tuple(tracks)
        self.saved = [t.bpm for t in tracks]
        self.data = data

    def save_bpm(self):
        tempos = [t.bpm for t in self.tracks]
        if tempos == self.saved:
            return
        playlist = json.loads(self.data.decode("utf-8-sig"))
        playlist["bpm"] = tempos
        self.data = write_playlist(self.path, playlist, expected=self.data)
        self.saved = tempos


class LegacyPlaylist(ValueError):
    """В SpinDeck/1 нет путей, только встроенные записи."""


def unpack(path, extract_to=None):
    tracks, order, _ = open_playlist(path, extract_to)
    return tracks, order


def open_playlist(path, extract_to=None):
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
        data = src.read(n)
        obj = json.loads(data.decode("utf-8-sig"))
        formats = ("SpinDeck/1",) if legacy else ("VELVYNIL/2", "SpinDeck/2")
        if (not isinstance(obj, dict) or obj.get("format") not in formats
                or obj.get("order") not in [mode.name.lower() for mode in Order]
                or not isinstance(obj.get("tracks"), list) or not obj["tracks"]):
            raise invalid
        entries = obj["tracks"]
        order = Order[obj["order"].upper()]
        if not legacy:
            tracks = []
            for name in entries:
                if not isinstance(name, str) or "\x00" in name or Path(name).suffix.lower() not in FORMATS:
                    raise invalid
                source = Path(name)
                if source.anchor and not source.is_absolute():
                    raise invalid
                tracks.append(Track.read(Path(os.path.abspath(path.parent / source))))
            tempos = obj.get("bpm")
            if isinstance(tempos, list) and len(tempos) == len(tracks):
                for track, bpm in zip(tracks, tempos):
                    if type(bpm) in (float, int) and 0 <= bpm <= 1000:
                        track.bpm = float(bpm)
            target = None
            if obj["format"] == "VELVYNIL/2" and path.suffix.lower() == ".velvynil":
                target = PlaylistFile(path, tracks, data)
            return tracks, order, target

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
        return extract_tracks(src, entries, extract_to), order, None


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
    if path.suffix.lower() != ".mp3":
        import mutagen
        info = sf.info(str(path))
        tags = mutagen.File(path, easy=True)
        pictures = getattr(tags, "pictures", [])
        title = " — ".join(str(tags.get(key, [""])[0]) for key in ("artist","title") if tags and tags.get(key))
        return title or path.stem, pictures[0].data if pictures else None, info.duration
    with path.open("rb") as src:
        mp3 = MP3(src)
        title, cover = label(mp3.tags, path.stem)
        return title, cover, mp3.info.length


def tempo(mix):
    beat = mix.intro or mix.outro
    return round(beat.bpm, 2) if beat else 0.


def read_tempo(path):
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError("Пустой трек")
    return tempo(analyze(samples, rate, rhythm_only=True))


class Audio:
    def __init__(self, track, allocate=None):
        self.track = track
        if track.path.suffix.lower() != ".mp3":
            self.title, self.cover, _ = metadata(track.path)
        else:
            with track.path.open("rb") as src:
                try:
                    tags = ID3(src)
                except (error, ValueError, EOFError):
                    tags = None
                self.title, self.cover = label(tags, track.path.stem)
        # По пути libsndfile читает файл напрямую. С файловым объектом каждый
        # блок MP3 требует вызова Python из декодера, пока окно занято отрисовкой.
        with sf.SoundFile(str(track.path)) as source:
            self.rate = source.samplerate
            if allocate and source.frames>0:
                self.block, target = allocate((source.frames, source.channels))
                self.samples = source.read(out=target,always_2d=True)
            else:
                self.samples = source.read(dtype="float32",always_2d=True)
        if not len(self.samples):
            raise ValueError("Пустой трек")
        self.duration = len(self.samples)/self.rate
        points = np.linspace(0, len(self.samples)-1, 480, dtype=int)
        high = np.maximum.reduceat(self.samples, points, axis=0)
        low = np.minimum.reduceat(self.samples, points, axis=0)
        self.peaks = np.maximum(high, -low).max(axis=1)
        self.mix = catalog.cached(track.path, self.samples, self.rate)
        self.lufs = self.mix.lufs
        self.energy, self.sections = catalog.describe(self)
        self.trim, self.end = self.mix.trim, self.mix.end
        beat = self.mix.intro or self.mix.outro
        self.bpm = tempo(self.mix)
        self.confidence = beat.confidence if beat else 0.
        self.cue = self.mix.intro.first if self.mix.intro else self.mix.start


def profile(track):
    from types import SimpleNamespace
    a = Audio(track)
    return SimpleNamespace(mix=a.mix, duration=a.duration, energy=a.energy, bpm=a.bpm, sections=a.sections)


def annotate(track, a):
    from types import SimpleNamespace
    track.profile = SimpleNamespace(mix=a.mix, duration=a.duration)
    track.energy = a.energy
    summary = a.mix.music.summary() if a.mix.music else ""
    track.analysis = summary+f"\nЭнергия {a.energy:.0%} · {a.mix.lufs:.1f} LUFS\n"
    track.analysis += " · ".join(f"{t//60}:{t%60:02} {s}" for t,s in a.sections)

"""Тональность и вокальные участки. Выполняется только в потоке загрузки."""
from dataclasses import dataclass
from functools import lru_cache
from math import gcd, log2
from pathlib import Path
from threading import Lock

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d


RATE = 16000
HOP = 7680
STEP = HOP/RATE
WINDOW = 15600  # 96 спектральных кадров YAMNet по 25 мс с шагом 10 мс.
MODEL = Path(__file__).parent/"assets"/"yamnet.onnx"
_lock = Lock()


@lru_cache(maxsize=1)
def detector():
    try:
        import onnxruntime as ort
    except (ImportError, OSError):
        return None
    if not MODEL.is_file():
        return None
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


# Профили Крумхансл и Кесслера для мажора и минора, начиная с до.
_profiles = np.array([np.roll(profile, n) for profile in (
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
) for n in range(12)])
_profiles -= _profiles.mean(axis=1, keepdims=True)
_profiles /= np.linalg.norm(_profiles, axis=1, keepdims=True)


def chroma(frames):
    """Распределение высот по 12 нотам без привязки к октаве."""
    spectra = abs(np.fft.rfft(frames*np.hanning(WINDOW), axis=1))
    freq = np.fft.rfftfreq(WINDOW, 1/RATE)
    peaks = (spectra == maximum_filter1d(spectra, 5, axis=1))
    # Не приписываем тональность широкому спектру одиночной бочки.
    power = spectra**2
    pitched = power[:, freq >= 190].sum(axis=1) > .04*power.sum(axis=1)
    peaks &= pitched[:, None] & (freq >= 85) & (freq < 2200)
    peaks &= spectra > spectra[:, freq >= 85].max(axis=1, keepdims=True)*.08
    rows, bins = np.nonzero(peaks)
    notes = np.rint(69+12*np.log2(freq[bins]/440)).astype(int) % 12
    result = np.zeros((len(frames), 12))
    np.add.at(result, (rows, notes), spectra[rows, bins]**.75)
    return result/np.maximum(result.sum(axis=1, keepdims=True), 1e-6)


def key(histogram):
    if not len(histogram):
        return None
    notes = histogram.mean(axis=0)
    if (notes > .055).sum() < 3:
        return None
    centered = notes-notes.mean()
    scores = _profiles @ centered/max(np.linalg.norm(centered), 1e-8)
    best = int(scores.argmax())
    if scores[best] < .62 or scores[best]-np.partition(scores, -2)[-2] < .045:
        return None
    return best


def compatible(first, second, ratio):
    if first is None or second is None:
        return True
    # Параллельные тональности имеют одинаковые знаки. Высота на виниле
    # зависит от скорости, даже когда регулятор темпа не трогали вручную.
    def major(k):
        return k % 12+3*(k >= 12)
    interval = (major(second)-major(first)+12*log2(ratio)) % 12
    return min(abs(interval-d) for d in (0, 5, 7, 12)) <= .65


@dataclass
class MusicMap:
    notes: np.ndarray
    voice: np.ndarray | None
    tonic: int | None

    def summary(self):
        k = self.tonic
        names = "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split()
        name = "не определена" if k is None else names[k%12]+(" минор" if k >= 12 else " мажор")
        if self.voice is None:
            return f"Тональность — {name}\nАнализ голоса недоступен. Проверьте ONNX Runtime и yamnet.onnx."
        voice = "обнаружен" if self.voice.any() else "не обнаружен"
        return f"Тональность — {name}\nВокал или речь — {voice}"

    def section_key(self, start, length):
        k = key(self.notes[int(start/STEP):int((start+length)/STEP)])
        return self.tonic if k is None else k


def analyze_music(samples, rate):
    with _lock:
        model = detector()
    notes, voice = [], []
    divisor = gcd(rate, RATE)
    # Ограничиваем память и сохраняем шаг окон на стыках блоков.
    count = (len(samples)*RATE+rate*HOP-1)//(rate*HOP)
    for i in range(0, count, 64):
        n = min(64, count-i)
        size = (n-1)*HOP+WINDOW
        start = round(i*STEP*rate)
        mono = samples[start:start+round(size*rate/RATE)].mean(axis=1)
        wave = signal.resample_poly(mono, RATE//divisor, rate//divisor)
        wave = np.pad(wave[:size], (0, max(0, size-len(wave))))
        if model is not None:
            scores = model.run(["output_0"], {"waveform": wave})[0]
            # Речь, пение, хор, речитатив и напевание.
            voice.append((scores[:, :4].max(axis=1) > .18) |
                         (scores[:, 24:33].max(axis=1) > .025))
        notes.append(chroma(np.lib.stride_tricks.sliding_window_view(wave, WINDOW)[::HOP]))
    notes = np.concatenate(notes)
    # Окно покрывает две соседние ячейки. Оставляем запас на окончания слов.
    voice = maximum_filter1d(np.concatenate(voice), 5) if voice else None
    return MusicMap(notes, voice, key(notes))

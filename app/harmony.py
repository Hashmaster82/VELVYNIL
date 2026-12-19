"""Оценка тональности трека и отдельных участков."""
from dataclasses import dataclass
from math import gcd, log2

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d


RATE = 16000
HOP = 7680
STEP = HOP/RATE
WINDOW = 15600  # Окно 0,975 с при 16 кГц.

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
    tonic: int | None

    def summary(self):
        k = self.tonic
        names = "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split()
        name = "не определена" if k is None else names[k%12]+(" минор" if k >= 12 else " мажор")
        return f"Тональность — {name}"

    def section_key(self, start, length):
        k = key(self.notes[int(start/STEP):int((start+length)/STEP)])
        return self.tonic if k is None else k


def analyze_music(samples, rate):
    notes = []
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
        notes.append(chroma(np.lib.stride_tricks.sliding_window_view(wave, WINDOW)[::HOP]))
    notes = np.concatenate(notes)
    return MusicMap(notes, key(notes))

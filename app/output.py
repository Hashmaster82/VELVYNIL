"""Независимый аудиопроцесс. Окно передаёт команды, в ответ получает положение дек."""
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
import weakref

import numpy as np
import sounddevice as sd

from .motor import Mixer
from .music import Audio


def shared_audio(track):
    audio = Audio(track)
    # Копируем один раз в рабочем потоке. В канал попадает только имя области.
    block = SharedMemory(create=True, size=audio.samples.nbytes)
    weakref.finalize(audio, block.unlink)
    samples = np.ndarray(audio.samples.shape, np.float32, buffer=block.buf)
    samples[:] = audio.samples
    audio.samples, audio.block = samples, block
    return audio


def describe(audio):
    return (audio.block.name, audio.samples.shape,
            {k: getattr(audio, k) for k in ("rate", "duration", "trim", "bpm", "cue")})


def attach(description):
    name, shape, fields = description
    block = SharedMemory(name=name)
    return SimpleNamespace(**fields, block=block,
                           samples=np.ndarray(shape, np.float32, buffer=block.buf))


def apply(m, op, i, value):
    d = m.decks[i]
    if op == "load":
        d.load(value)
    elif op == "start":
        m.cross = i
        m.decks[1-i].play = False
        d.play = True
    elif op == "plan":
        m.side, m.plan = i, value
    elif op == "cancel":
        m.cancel()
    elif op == "fade":
        m.fade_to(value)
    elif op == "play":
        if d.pos >= d.duration:
            d.pos = 0
        d.play = value
    elif op == "seek":
        if value is None:
            d.play = False
            d.pos = d.audio.cue
        else:
            d.pos = value*d.duration
        d.v = 0
    elif op == "release":
        d.target = value
        d.release()
    elif op == "controls":
        m.volume, cross, decks = value
        if cross is not None:
            m.cross = cross
        for deck, (level, knobs, held, target, speed) in zip(m.decks, decks):
            deck.level, deck.knobs = level, knobs
            deck.held, deck.target = held, target
            if speed is not None:
                deck.speed = speed
                deck.returning = False
    else:
        raise ValueError(op)


def output(pipe, silent):
    m = Mixer()
    underruns = 0
    bad_blocks = 0

    def callback(out, frames, timing, status):
        nonlocal underruns, bad_blocks
        underruns += int(status.output_underflow)
        m.callback(out, frames, timing, status)
        if silent:
            peak = np.max(np.abs(out))
            bad_blocks += int(not 0 < peak < 1)
            out.fill(0)

    try:
        m.rate = int(sd.query_devices(kind="output")["default_samplerate"])
        with sd.OutputStream(samplerate=m.rate, channels=2, blocksize=512,
                             dtype="float32", latency="low", callback=callback) as stream:
            pipe.send((m.rate, stream.latency))
            while True:
                commands = pipe.recv()
                if commands is None:
                    break
                prepared = [(op, i, attach(v) if op == "load" else v)
                            for op, i, v in commands]
                # Освобождаем прежние большие области памяти вне блокировки звука.
                previous = [m.decks[i].audio for op, i, _ in prepared if op == "load"]
                with m.lock:
                    for command in prepared:
                        apply(m, *command)
                    decks = [(d.pos, d.v, d.meter, d.speed, d.play, d.returning, d.bass)
                             for d in m.decks]
                    state = (m.cross, m.plan, m.finished, decks, underruns, bad_blocks)
                    m.finished = None
                del previous
                pipe.send(state)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(str(exc))
    finally:
        pipe.close()


class AudioOutput:
    def __init__(self, mixer, silent=False):
        ctx = get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=output, args=(child, silent), daemon=True)
        self.process.start()
        child.close()
        self.mixer = mixer
        self.commands = []
        self.pending = False
        self.references = []
        self.underruns = 0
        self.bad_blocks = 0
        try:
            mixer.rate, self.latency = self.receive()
        except Exception:
            self.close()
            raise

    def receive(self):
        result = self.pipe.recv()
        if isinstance(result, str):
            raise RuntimeError(result)
        return result

    def send(self, op, i=0, value=None):
        self.commands.append((op, i, value))

    def sync(self, auto):
        m = self.mixer
        if self.pending:
            if not self.pipe.poll():
                return
            cross, plan, finished, decks, self.underruns, self.bad_blocks = self.receive()
            self.references.clear()
            # Ответ на предыдущий кадр не должен отменить новую команду пользователя.
            if not self.commands:
                if auto:
                    m.cross, m.plan = cross, plan
                    if finished is not None:
                        m.finished = finished
                for d, state in zip(m.decks, decks):
                    d.pos, d.v, d.meter, speed, d.play, d.returning, d.bass = state
                    if auto:
                        d.speed = speed
        controls = [(d.level, d.knobs, d.held, d.target, None if auto else d.speed)
                    for d in m.decks]
        self.send("controls", 0, (m.volume, None if auto else m.cross, controls))
        # Храним владельца памяти до подтверждения подключения второй стороны.
        self.references = [v for op, _, v in self.commands if op == "load"]
        self.pipe.send([(op, i, describe(v) if op == "load" else v)
                        for op, i, v in self.commands])
        self.commands.clear()
        self.pending = True

    def close(self):
        try:
            self.pipe.send(None)
        except OSError:
            pass
        self.pipe.close()
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

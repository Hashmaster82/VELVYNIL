"""Независимый аудиопроцесс. Окно передаёт команды, в ответ получает положение дек."""
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
import weakref
from queue import Queue, Empty, Full
from threading import Thread
import soundfile as sf

import numpy as np
import sounddevice as sd

from .motor import Mixer
from .music import Audio


def shared_audio(track):
    # Декодирование прямо в общую память, без второй копии длинного трека.
    def allocate(shape):
        block = SharedMemory(create=True,size=shape[0]*shape[1]*4)
        return block, np.ndarray(shape,np.float32,buffer=block.buf)
    audio = Audio(track,allocate)
    weakref.finalize(audio, audio.block.unlink)
    return audio


def describe(audio):
    return (audio.block.name, audio.samples.shape,
            {k: getattr(audio, k) for k in ("rate", "duration", "trim", "bpm", "cue", "lufs")})


def attach(description):
    name, shape, fields = description
    block = SharedMemory(name=name)
    return SimpleNamespace(**fields, block=block,
                           samples=np.ndarray(shape, np.float32, buffer=block.buf))


def apply(m, op, i, value):
    d = m.decks[i]
    if op in ("start","play","load","release","seek","reset","rpm","nudge","loop"):
        m.preview = None
    if d.mechanics and op in ("play","release","seek","rpm","load"):
        d.click = 1
    if op in ("loop","rpm","nudge"):
        setattr(d, op, value)
    elif op == "preview":
        if value is None:
            m.preview = None
        else:
            m.start_preview(value)
    elif op == "settings":
        fx, inertia, normal, limit, mechanics = value
        m.limiter = limit
        for deck in m.decks:
            deck.fx, deck.inertia, deck.normal, deck.mechanics = fx, inertia, normal, mechanics
    elif op == "load":
        d.load(value)
    elif op == "reset":
        for deck in m.decks:
            deck.rpm = deck.nudge = 1.
            deck.loop = None
    elif op == "start":
        m.cross = i
        m.decks[1-i].play = False
        d.play = True
    elif op == "plan":
        m.schedule(i, value)
    elif op == "cancel":
        m.cancel()
    elif op == "fade":
        m.fade_to(value)
    elif op == "play":
        if d.pos >= d.duration:
            d.pos = 0
        d.play = value
    elif op == "seek":
        d.loop = None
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


class Writer:
    def __init__(self, path, rate):
        self.blocks = Queue(1000)
        self.error = None
        self.file = sf.SoundFile(path, "w", samplerate=rate, channels=2)
        self.thread = Thread(target=self.run)
        self.thread.start()

    def run(self):
        try:
            with self.file:
                while True:
                    block = self.blocks.get()
                    if block is None:
                        return
                    self.file.write(block)
        except Exception as exc:
            self.error = str(exc)

    def close(self):
        while self.thread.is_alive():
            try:
                self.blocks.put(None,timeout=.1)
                break
            except Full:
                pass
        self.thread.join()


def output(pipe, silent, device, headphones):
    m = Mixer()
    underruns = 0
    bad_blocks = 0

    writer = monitor = None
    cue = None
    warning = ""
    listen = Queue(8)

    def phones(out, frames, timing, status):
        try:
            out[:] = listen.get_nowait()
        except Empty:
            out.fill(0)

    def callback(out, frames, timing, status):
        nonlocal underruns, bad_blocks
        underruns += int(status.output_underflow)
        m.callback(out, frames, timing, status)
        active = writer
        if active and not active.error:
            try:
                active.blocks.put_nowait(out.copy())
            except Full:
                active.error = "Запись прервана, диск не успевает"
        channel = cue
        if monitor and channel is not None:
            audio = m.decks[channel].monitor
            if audio is not None and len(audio)==frames:
                try:
                    listen.put_nowait(np.clip(audio*.35*m.volume,-1,1))
                except Full:
                    pass
        if silent:
            peak = np.max(np.abs(out))
            bad_blocks += int(not 0 < peak < 1)
            out.fill(0)

    try:
        m.rate = int(sd.query_devices(device,kind="output")["default_samplerate"])
        if headphones is not None:
            try:
                monitor = sd.OutputStream(device=headphones,samplerate=m.rate,channels=2,blocksize=512,callback=phones)
                monitor.start()
            except Exception as exc:
                warning = str(exc)
        with sd.OutputStream(device=device,samplerate=m.rate, channels=2, blocksize=512,
                             dtype="float32", latency="low", callback=callback) as stream:
            pipe.send((m.rate, stream.latency))
            while True:
                commands = pipe.recv()
                if commands is None:
                    break
                audio_commands = []
                for op,i,v in commands:
                    if op == "record":
                        previous_writer, writer = writer, None
                        if previous_writer:
                            previous_writer.close()
                            warning = previous_writer.error or warning
                        if v:
                            try:
                                writer = Writer(v,m.rate)
                            except Exception as exc:
                                warning = str(exc)
                    elif op == "phones":
                        cue = v
                    else:
                        audio_commands.append((op,i,v))
                commands = audio_commands
                if writer and writer.error:
                    warning = writer.error
                    writer.close()
                    writer = None
                prepared = [(op, i, attach(v) if op == "load" else v)
                            for op, i, v in commands]
                # Освобождаем прежние большие области памяти вне блокировки звука.
                previous = [m.decks[i].audio for op, i, _ in prepared if op == "load"]
                with m.lock:
                    for command in prepared:
                        apply(m, *command)
                    visible = m.visible
                    decks = [(d.pos, d.v, d.meter, d.speed, d.play, d.returning, d.bass)
                             for d in visible.decks]
                    state = (bool(m.preview), visible.cross, visible.plan, m.finished, decks, underruns, bad_blocks, m.over, warning, bool(writer))
                    m.over, warning = False, ""
                    m.finished = None
                del previous
                pipe.send(state)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(str(exc))
    finally:
        if writer:
            writer.close()
        if monitor:
            monitor.close()
        pipe.close()


class AudioOutput:
    def __init__(self, mixer, silent=False, device=None, headphones=None):
        self.warning, self.recording, self.over = "", False, False
        ctx = get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=output, args=(child, silent, device, headphones), daemon=True)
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
            previewing, cross, plan, finished, decks, self.underruns, self.bad_blocks, self.over, self.warning, self.recording = self.receive()
            self.references.clear()
            # Ответ на предыдущий кадр не должен отменить новую команду пользователя.
            if not self.commands:
                if auto:
                    m.cross, m.plan = cross, plan
                    if finished is not None:
                        m.finished = finished
                if not previewing:
                    m.preview = None
                elif m.preview:
                    m.preview.cross, m.preview.plan = cross, plan
                for d, state in zip(m.visible.decks, decks):
                    d.pos, d.v, d.meter, speed, d.play, d.returning, d.bass = state
                    if auto or previewing:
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
        self.process.join(15 if self.recording else 2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

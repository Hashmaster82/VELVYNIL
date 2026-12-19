"""Главное окно VELVYNIL и управление очередью."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import random
import sys

from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QIcon, QImage, QPixmap, QSurfaceFormat, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHeaderView,
    QLabel, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import VERSION, music
from .motor import Mixer, clamp
from .output import AudioOutput, apply, shared_audio
from .view import View
from .widgets import STYLE, Panel, button, clock, line, screen_button, slider, sync

LAYOUT = Path(__file__).resolve().parents[1]/".velvynil-layout"


def thumbnail(cover):
    if not cover:
        return QImage()
    return QImage.fromData(cover).scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def read_row(path):
    title, cover, duration = music.metadata(path)
    return title, thumbnail(cover), clock(duration)


def play_order(library, current, shuffle):
    result = list(library)
    if current in result:
        if not shuffle:
            return result[result.index(current)+1:]
        result.remove(current)
    if shuffle:
        random.shuffle(result)
    return result


class Window(QWidget):
    def __init__(self, sound=True):
        super().__init__()
        self.setWindowTitle(f"VELVYNIL {VERSION}")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.mixer = Mixer()
        self.focus = self.restore = None
        self.screen_mode = None
        self.auto = False
        self.library = []
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.pending = [None, None]
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.scans = {}
        self.unread = iter(())
        self.build()
        self.stream = None
        if sound:
            try:
                self.stream = AudioOutput(self.mixer)
            except (RuntimeError, OSError, EOFError) as exc:
                QMessageBox.warning(self, "Нет звука", str(exc))
        self.demo()
        for i in range(2):
            self.load(i, self.library[i])
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(20)

    def build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 8)
        self.normal_margins = root.contentsMargins()
        self.view = View(self)
        logo = QLabel("VELVYNIL")
        logo.setObjectName("logo")
        place = QComboBox()
        place.addItems(["Ночной клуб", "Крыша города", "Орбитальная станция"])
        place.currentIndexChanged.connect(self.world)
        try:
            settings = LAYOUT if LAYOUT.exists() else LAYOUT.with_name(".spindeck-layout")
            layout = clamp(int(settings.read_text()), -50, 50)
        except (ValueError, OSError):
            layout = 0
        self.scale = slider(-50, 50, layout, self.arrange, "Вертушки / треклист")
        self.scale.setFixedWidth(120)
        self.mixer.volume = .68
        volume = slider(0, 100, 68, lambda v: setattr(self.mixer, "volume", v/100), "Громкость")
        volume.setFixedWidth(100)
        self.top = QWidget()
        self.vinyl_button = screen_button("Вертушки на весь экран", lambda: self.expand("vinyl"))
        self.list_button = screen_button("Плейлист на весь экран", lambda: self.expand("list"))
        self.exit_vinyl = screen_button("Вернуться к обычному виду (Esc)", self.escape)
        self.exit_vinyl.setText("\ue73f")
        self.exit_vinyl.setParent(self.view)
        self.exit_vinyl.move(12, 12)
        self.exit_vinyl.adjustSize()
        self.exit_vinyl.hide()
        self.top.setLayout(line(logo, place, None, self.vinyl_button, "Винил", self.scale,
                                "Список", self.list_button, "   Громкость", volume,
                                button("?", self.help)))
        root.addWidget(self.top)
        root.addWidget(self.view, 1)
        self.bottom = QWidget()
        col = QVBoxLayout(self.bottom)
        col.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.bottom)
        self.back = button("←  К микшеру", lambda: self.solo(None))
        self.solo_play = button("▶", lambda: self.play(self.focus))
        self.solo_bar = QWidget()
        self.solo_bar.setLayout(line(self.back, None, self.solo_play))
        self.solo_bar.hide()
        root.addWidget(self.solo_bar)
        self.panels = [Panel(self, i) for i in range(2)]
        mix = QWidget()
        center = QVBoxLayout(mix)
        center.setContentsMargins(6, 2, 6, 2)
        center.addLayout(line(button("Дека A", lambda: self.solo(0)),
                              button("Общий вид", self.view.reset),
                              button("Дека B", lambda: self.solo(1))))
        self.cross = slider(0, 1000, 500, self.balance, "Кроссфейдер")
        center.addLayout(line("A", self.cross, "B"))
        self.toggle = button("Автосведение", self.automix)
        self.toggle.setCheckable(True)
        center.addWidget(self.toggle)
        controls = line(self.panels[0], mix, self.panels[1])
        controls.setStretch(0, 1)
        controls.setStretch(2, 1)
        col.addLayout(controls)
        self.order = QComboBox()
        self.order.addItems(["По списку", "Случайно (Random)"])
        self.count = QLabel()
        self.mode = QLabel()
        self.mode.setObjectName("muted")
        self.save_button = button("Сохранить плейлист", self.save)
        self.open_button = button("Загрузить плейлист", lambda: self.open_files(True))
        self.clear_button = button("Очистить", self.clear_playlist)
        self.clear_button.setToolTip("Очистить плейлист, оставив треки на деках")
        col.addLayout(line(self.count, self.order, self.mode, None, self.clear_button, self.save_button,
            self.open_button,
            button("Демосет", self.demo), button("＋ Добавить MP3", lambda: self.open_files(False), "primary")))
        self.table = QTableWidget(0, 6)
        self.table_max_height = self.table.maximumHeight()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setDragEnabled(True)
        self.table.setDragDropMode(QTableWidget.DragOnly)
        self.table.setIconSize(QSize(32, 32))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(40)
        header = self.table.horizontalHeader()
        header.hide()
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for i, width in enumerate([46, 400, 110, 80, 54, 54]):
            self.table.setColumnWidth(i, width)
        col.addWidget(self.table, 1)
        QShortcut(Qt.Key_Escape, self, activated=self.escape)
        QShortcut(Qt.Key_Space, self, activated=lambda: self.play(self.focus if self.focus is not None
                                                              else int(self.mixer.cross > .5)))
        self.arrange(layout)

    def help(self):
        QMessageBox.information(self, "Как играть",
            "Перетащите трек на пластинку или нажмите A / B. Пробел — пуск и пауза. "
            "Щелчок на волне перематывает трек, CUE возвращает к первой доле.\n\n"
            "Удерживайте винил для торможения. Вращайте и отпустите для продолжения. "
            "Тяните ручки микшера вверх и вниз. Двойной щелчок сбрасывает настройку.\n\n"
            "Тяните фон для поворота камеры, колесо меняет масштаб. "
            "Значки у ползунка разворачивают вертушки или список с волнами. Esc — назад.\n\n"
            "Перед автосведением выберите порядок. Изменение темпа, баланса или позиции "
            "отключает автоматику. Плейлисты хранят пути к MP3.")

    def world(self, index):
        self.view.place = index
        self.view.update()

    def arrange(self, value):
        if self.screen_mode == "list":
            self.expand(None)
        self.view.vinyl = max(0, -value/50)
        self.view.reset()
        self.resize_list()

    def resize_list(self):
        h = self.height()
        if self.screen_mode == "list":
            self.table.setMinimumHeight(42)
            self.table.setMaximumHeight(self.table_max_height)
        else:
            self.table.setFixedHeight(round(clamp(h*(.28+self.scale.value()*.0052), 42, max(42,h-430))))
        compact = self.width() < 1240
        self.save_button.setText("Сохранить" if compact else "Сохранить плейлист")
        self.open_button.setText("Открыть" if compact else "Загрузить плейлист")

    def resizeEvent(self, event):
        self.resize_list()

    def command(self, op, i=0, value=None):
        apply(self.mixer, op, i, value)
        if self.stream:
            self.stream.send(op, i, value)

    def escape(self):
        if self.focus is not None:
            self.solo(None)
        elif self.screen_mode:
            self.expand(None)

    def expand(self, mode):
        if mode == self.screen_mode:
            mode = None
        self.screen_mode = mode
        listing = mode == "list"
        self.list_button.setText("\ue73f" if listing else "\ue740")
        title = "Вернуться к обычному виду (Esc)" if listing else "Плейлист на весь экран"
        self.list_button.setToolTip(title)
        self.list_button.setAccessibleName(title)
        self.resize_list()
        self.update_screen()

    def update_screen(self):
        solo = self.focus is not None
        vinyl = self.screen_mode == "vinyl"
        fullscreen = solo or self.screen_mode is not None
        if fullscreen and not self.isFullScreen():
            self.was_maximized = self.isMaximized()
        if vinyl:
            self.layout().setContentsMargins(0, 0, 0, 0)
        else:
            self.layout().setContentsMargins(self.normal_margins)
        self.top.setVisible(not solo and not vinyl)
        self.bottom.setVisible(not solo and not vinyl)
        self.view.setVisible(solo or self.screen_mode != "list")
        self.exit_vinyl.setVisible(vinyl)
        self.solo_bar.setVisible(solo)
        if fullscreen:
            self.showFullScreen()
        elif self.was_maximized:
            self.showMaximized()
        else:
            self.showNormal()

    def solo(self, i):
        if i is not None:
            if not self.auto:
                self.restore = self.mixer.cross
                self.command("fade", value=i)
        elif self.restore is not None:
            self.command("fade", value=self.restore)
            self.restore = None
        self.focus = i
        self.update_screen()
        self.view.reset()

    def manual(self):
        if self.auto:
            self.auto = False
            self.command("cancel")
            self.cancel_loading()
            self.order.setEnabled(True)
            self.toggle.setChecked(False)
            self.mode.clear()
            if self.focus is not None:
                self.restore = self.mixer.cross
                self.command("fade", value=self.focus)

    def play(self, i):
        self.manual()
        d = self.mixer.decks[i]
        if d.audio:
            self.command("play", i, not d.play)

    def seek(self, i, fraction):
        self.manual()
        if self.mixer.decks[i].audio:
            self.command("seek", i, fraction)

    def pitch(self, i, value):
        self.manual()
        d = self.mixer.decks[i]
        d.returning, d.speed = False, 1+value/1000

    def balance(self, value):
        self.manual()
        self.mixer.cross = value/1000

    def cancel_loading(self):
        for task in self.pending:
            if task:
                task[0].cancel()
        self.pending = [None, None]

    def load(self, i, track, action=None):
        if self.pending[i]:
            self.pending[i][0].cancel()
        self.pending[i] = self.pool.submit(shared_audio if self.stream else music.Audio, track), action, track
        self.mode.setText("Загрузка…")

    def choose(self, i, track):
        self.manual()
        self.load(i, track)

    def automix(self):
        if self.auto or not self.library:
            self.manual()
            self.toggle.setChecked(False)
            return
        self.auto = True
        self.order.setEnabled(False)
        self.cancel_loading()
        a, b = self.mixer.decks
        i = int(b.play and (not a.play or self.mixer.cross > .5))
        d = self.mixer.decks[i]
        current = d.audio.track if d.play and d.audio else None
        self.remaining = iter(play_order(self.library, current, self.order.currentIndex()))
        if current in self.library:
            self.start_auto(i)
        else:
            self.advance(i, "start")

    def start_auto(self, i):
        self.side = i
        self.command("start", i)
        self.advance(1-i, "queue")

    def advance(self, i, action):
        track = next(self.remaining, None)
        if track:
            self.load(i, track, action)
        elif action == "start":
            self.manual()
            self.mode.setText("Нет доступных треков")
        else:
            self.mode.setText("Последний трек")

    def scan_rows(self):
        # Ограничиваем очередь миниатюр и оставляем оба потока дек свободными.
        for row, future in list(self.scans.items()):
            if not future.done():
                continue
            del self.scans[row]
            track = self.library[row]
            if hasattr(track, "info"):  # Дека уже получила точные данные.
                continue
            try:
                track.title, image, duration = future.result()
            except Exception as exc:
                track.info = ("Ошибка", "—")
                track.issue = str(exc)
            else:
                track.icon = QIcon(QPixmap.fromImage(image))
                track.info = ("—", duration)
            self.mark_row(row, track)
        while len(self.scans) < 16:
            row = next(self.unread, None)
            if row is None:
                break
            track = self.library[row]
            if not hasattr(track, "info"):
                self.scans[row] = self.reader.submit(read_row, track.path)

    def tick(self):
        if self.stream:
            try:
                self.stream.sync(self.auto)
            except (RuntimeError, OSError, EOFError) as exc:
                self.stream.close()
                self.stream = None
                self.manual()
                QMessageBox.warning(self, "Нет звука", str(exc))
        if self.scans:
            self.scan_rows()
        m = self.mixer
        for i, task in enumerate(self.pending):
            if not task or task is not self.pending[i] or not task[0].done():
                continue
            future, action, track = task
            self.pending[i] = None
            try:
                audio = future.result()
            except Exception as exc:
                track.info = ("Ошибка", "—")
                self.mark()
                self.mode.setText("Ошибка MP3")
                self.mode.setToolTip(str(exc))
                if action:
                    self.advance(i, action)
                continue
            track.issue = None
            track.title = audio.title
            track.icon = QIcon(QPixmap.fromImage(thumbnail(audio.cover)))
            track.info = (f"{audio.bpm:g} BPM", clock(audio.duration))
            self.command("load", i, audio)
            if action == "queue":
                m.queue(1-i)
                if self.stream:
                    self.stream.send("plan", 1-i, m.plan)
                bars = m.plan.bars
                self.mode.setText(f"Переход · {bars} т." if bars else "Плавный переход")
            else:
                self.mode.clear()
            if action == "start":
                self.start_auto(i)
            self.mark()
        if self.auto:
            if m.finished is not None:
                self.side, m.finished = m.finished, None
                self.advance(1-self.side, "queue")
            elif not any(self.pending) and not m.plan:
                d = m.decks[self.side]
                if not d.play and d.pos >= d.duration:
                    self.manual()
        if self.focus is None:
            sync(self.cross, m.cross*1000)
            for panel in self.panels:
                panel.refresh()
        else:
            self.solo_play.setText("Ⅱ" if m.decks[self.focus].play else "▶")
        pose = (m.cross, *[(id(d.audio), d.pos, d.speed, d.level, tuple(d.knobs), round(d.meter, 3))
                           for d in m.decks])
        if getattr(self, "pose", None) != pose:
            self.view.update()
            self.pose = pose

    def demo(self):
        if not any(t.demo for t in self.library):
            self.library.extend(music.Track.read(p, True) for p in sorted(music.ASSETS.glob("demo*.mp3")))
            self.rows()

    def clear_playlist(self):
        if QMessageBox.question(self, "Очистить плейлист?",
                "Автосведение выключится. Треки на деках и файлы на диске останутся.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.replace_playlist([])
            self.rows()

    def replace_playlist(self, tracks):
        self.manual()
        self.cancel_loading()
        self.remaining = iter(())
        self.mode.clear()
        self.library = tracks

    def rows(self):
        self.count.setText(f"Фонотека  ·  {len(self.library)}")
        self.save_button.setEnabled(bool(self.library))
        self.clear_button.setEnabled(bool(self.library))
        self.toggle.setEnabled(bool(self.library) or self.auto)
        self.table.setRowCount(len(self.library))
        for row, t in enumerate(self.library):
            self.table.setItem(row, 0, QTableWidgetItem(f"  {row+1:02}"))
            title = QTableWidgetItem()
            self.table.setItem(row, 1, title)
            for i in range(2):
                b = button("AB"[i], partial(self.choose, i, t))
                b.setCheckable(True)
                self.table.setCellWidget(row, 4+i, b)
        self.mark()
        for future in self.scans.values():
            future.cancel()
        self.scans.clear()
        self.unread = iter(range(len(self.library)))
        self.scan_rows()

    def mark(self):
        for row, t in enumerate(self.library):
            self.mark_row(row, t)

    def mark_row(self, row, t):
        title = self.table.item(row, 1)
        title.setToolTip(f"{t.path}\n{t.issue}" if getattr(t, "issue", None) else str(t.path))
        title.setText(getattr(t, "title", t.path.stem))
        if hasattr(t, "icon"):
            title.setIcon(t.icon)
        for i, value in enumerate(getattr(t, "info", ("—", "—"))):
            self.table.setItem(row, 2+i, QTableWidgetItem(value))
            audio = self.mixer.decks[i].audio
            self.table.cellWidget(row, 4+i).setChecked(bool(audio and audio.track is t))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить плейлист", "Музыка.velvynil", "VELVYNIL (*.velvynil)")
        if path:
            try:
                music.save(Path(path), self.library, self.order.currentIndex())
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Не удалось сохранить", str(exc))

    def open_files(self, playlist):
        if playlist:
            path, _ = QFileDialog.getOpenFileName(self, "Загрузить плейлист", "", "VELVYNIL (*.velvynil *.spindeck)")
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self, "Добавить MP3", "", "Музыка (*.mp3)")
        self.import_files([Path(p) for p in paths])

    def import_files(self, paths):
        if not paths:
            return
        try:
            if any(p.suffix.lower() in (".velvynil", ".spindeck") for p in paths):
                if len(paths) != 1:
                    raise ValueError("Откройте один плейлист отдельно от MP3")
                if self.auto or any(not t.demo for t in self.library):
                    if QMessageBox.question(self, "Плейлист", "Заменить фонотеку и выключить автосведение? "
                                            "Треки на деках останутся.") != QMessageBox.Yes:
                        return
                try:
                    tracks, shuffle = music.unpack(paths[0])
                except music.LegacyPlaylist:
                    folder = QFileDialog.getExistingDirectory(
                        self, "Старый плейлист. Куда распаковать MP3 в новую подпапку?",
                        str(paths[0].parent))
                    if not folder:
                        return
                    tracks, shuffle = music.unpack(paths[0], Path(folder))
                self.replace_playlist(tracks)
                self.order.setCurrentIndex(int(shuffle))
            else:
                batch = [music.Track.read(p) for p in paths if p.suffix.lower() == ".mp3"]
                if batch:
                    self.library = [t for t in self.library if not t.demo]+batch
            self.rows()
        except (OSError, ValueError, RecursionError) as exc:
            QMessageBox.warning(self, "Не удалось прочитать файл", str(exc))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.import_files([Path(url.toLocalFile()) for url in e.mimeData().urls() if url.isLocalFile()])
        e.acceptProposedAction()

    def closeEvent(self, event):
        self.timer.stop()
        if self.stream is not None:
            self.stream.close()
        self.reader.shutdown(wait=False, cancel_futures=True)
        self.pool.shutdown(wait=False, cancel_futures=True)
        try:
            value = str(self.scale.value())
            if not LAYOUT.exists() or LAYOUT.read_text().strip() != value:
                LAYOUT.write_text(value)
        except OSError as exc:
            print(exc, file=sys.stderr)
        event.accept()


def application():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    app.setApplicationVersion(VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    return app


def run():
    app = application()
    window = Window()
    window.show()
    return app.exec()

"""Главное окно VELVYNIL и управление очередью."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import random
import sys
from time import monotonic

from PySide6.QtCore import Qt, QEvent, QTimer, QSize, QSignalBlocker
from PySide6.QtGui import QIcon, QImage, QPixmap, QSurfaceFormat, QShortcut
from PySide6.QtWidgets import (QApplication, QToolTip, QComboBox, QFileDialog, QHeaderView,
    QLabel, QLineEdit, QMenu, QMessageBox, QProgressBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import VERSION, music, catalog
from .automix import AUTOMIX_3
from .studio import Studio
from .change import Change, CYCLE, HALF, resting, cue_motion, ease
from .motor import Mixer, clamp
from .output import AudioOutput, apply, shared_audio
from .view import LeftView, View
from .displays import Waves, Sleeves
from .scene import ROOMS
from .widgets import AUTO_HINT, STYLE, Panel, button, clock, line, screen_button, slider, sync

LAYOUT = Path(__file__).resolve().parents[1]/".velvynil-layout"


def thumbnail(cover):
    if not cover:
        return QImage()
    return QImage.fromData(cover).scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def read_row(path):
    title, cover, duration = music.metadata(path)
    return title, thumbnail(cover), clock(duration)


def play_order(library, current, order):
    result = list(library)
    if order == music.Order.TEMPO:
        result.sort(key=lambda t: t.bpm or float("inf"))
    if current in result:
        if order != music.Order.RANDOM:
            return result[result.index(current)+1:]
        result.remove(current)
    if order == music.Order.RANDOM:
        random.shuffle(result)
    return result


class LibraryTable(QTableWidget):
    def __init__(self, window):
        super().__init__(0, 6)
        self.ui = window

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete and not event.modifiers():
            if not event.isAutoRepeat():
                self.ui.remove_selected()
            return
        super().keyPressEvent(event)

    def movable(self, e):
        return e.source() is self and not self.ui.auto and self.ui.order.currentIndex()==0

    def dragEnterEvent(self,e):
        if self.ui.auto and e.source() is self and e.type() == QEvent.DragEnter:
            QToolTip.showText(self.viewport().mapToGlobal(e.position().toPoint()), AUTO_HINT, self)
        if self.movable(e) or e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            e.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self,e):
        if e.mimeData().hasUrls():
            self.ui.dropEvent(e)
        elif self.movable(e):
            old = self.currentRow()
            new = self.rowAt(int(e.position().y()))
            if old>=0:
                tracks = self.ui.library
                if new<0:
                    new = len(tracks)-1
                tracks.insert(new,tracks.pop(old))
                self.ui.rows()
                self.selectRow(new)
                e.setDropAction(Qt.CopyAction)
                e.accept()


class Window(QWidget):
    def __init__(self, sound=True):
        super().__init__()
        self.setWindowTitle(f"VELVYNIL {VERSION}")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.mixer = Mixer()
        self.mood = 0
        self.changes = [None, None]
        self.platters = [0.,0.]
        self.frame_time = monotonic()
        self.records = [resting(d) for d in self.mixer.decks]
        self.focus = self.restore = None
        self.screen_mode = None
        self.left_view = None
        self.dual_screens = ()
        QApplication.instance().screenRemoved.connect(self.screen_removed)
        self.auto = False
        self.library = []
        self.playlist_file = None
        self.session_file = LAYOUT.with_name(".velvynil-session")
        self.last_playlist = None
        self.tempo_job = None
        self.waiting_tempo = False
        self.smart_advanced = False
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.pending = [None, None]
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.scans = {}
        self.unread = iter(())
        self.build()
        self.studio = Studio(self)
        self.sleeve_action.setChecked(self.studio.data.get("sleeves", True))
        self.sleeves.setVisible(self.sleeve_action.isChecked())
        self.sleeve_action.toggled.connect(self.set_sleeves)
        self.stream = None
        if sound:
            try:
                device,phones = self.studio.data.get("device"),self.studio.data.get("phones")
                if device is None and phones is None:
                    self.stream = AudioOutput(self.mixer,silent=True) if sound=="check" else AudioOutput(self.mixer)
                else:
                    try:
                        self.stream = AudioOutput(self.mixer,device=device,headphones=phones)
                    except (RuntimeError,OSError,EOFError):
                        self.stream = AudioOutput(self.mixer)
                        self.mode.setText("Выбран системный выход")
            except (RuntimeError, OSError, EOFError) as exc:
                QMessageBox.warning(self, "Нет звука", str(exc))
        if not self.restore_playlist():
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
        place.setFixedWidth(155)
        place.addItems([room[0] for room in ROOMS])
        place.currentIndexChanged.connect(self.world)
        place.setCurrentIndex(place.findText("Ночной клуб"))
        try:
            settings = LAYOUT if LAYOUT.exists() else LAYOUT.with_name(".spindeck-layout")
            layout = clamp(int(settings.read_text()), -50, 50)
        except (ValueError, OSError):
            layout = 0
        self.scale = slider(-50, 50, layout, self.arrange, "Вертушки / треклист")
        self.scale.setFixedWidth(76)
        self.mixer.volume = .68
        volume = slider(0, 100, 68, lambda v: setattr(self.mixer, "volume", v/100), "Громкость")
        volume.setFixedWidth(84)
        self.volume = volume
        self.options = button("☰",lambda:self.studio.menu())
        self.options.setToolTip("Студия · F2")
        self.top = QWidget()
        self.vinyl_button = screen_button("Вертушки на весь экран", lambda: self.expand("vinyl"))
        self.list_button = screen_button("Плейлист на весь экран", lambda: self.expand("list"))
        self.exit_vinyl = screen_button("Вернуться к обычному виду (Esc)", self.escape)
        self.exit_vinyl.setText("\ue73f")
        self.exit_vinyl.setParent(self.view)
        self.exit_vinyl.move(12, 12)
        self.exit_vinyl.adjustSize()
        self.exit_vinyl.hide()
        self.dual_button = button("2 экрана", self.monitor_menu)
        self.dual_button.setToolTip("Выбрать раскладку на двух мониторах")
        self.waves = Waves(self)
        self.waves_button = button("waves", self.refresh_waves)
        self.waves_button.setCheckable(True)
        self.waves_button.setToolTip("Общая шкала времени и доли обеих дек")
        toolbar = line()
        toolbar.addLayout(line(logo, self.dual_button, place, self.waves_button, None), 1)
        toolbar.addLayout(line(button("Дека A", lambda: self.solo(0), "angle"),
                               button("Общий вид", self.reset_camera, "overview"),
                               button("Дека B", lambda: self.solo(1), "angle")))
        toolbar.addLayout(line(None, self.vinyl_button, self.scale, self.list_button,
                               "Громкость", volume, self.options, button("?", self.help)), 1)
        self.top.setLayout(toolbar)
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
        mix.setMinimumWidth(188)
        self.cross = slider(0, 1000, 500, self.balance, "Кроссфейдер")
        self.cross.setObjectName("cross")
        self.cross.setMinimumHeight(26)
        center.addLayout(line("A", self.cross, "B"))
        self.toggle = button("AUTOMIX", self.automix)
        self.toggle.setCheckable(True)
        center.addWidget(self.toggle)
        controls = line(self.panels[0], mix, self.panels[1])
        controls.setStretch(0, 1)
        controls.setStretch(2, 1)
        col.addLayout(controls)
        self.order = QComboBox()
        self.order.addItems(["По списку", "Случайно (Random)", "По темпу", "Умный DJ"])
        self.order.currentIndexChanged.connect(self.rows)
        self.order.currentIndexChanged.connect(self.order_changed)
        self.count = QLabel()
        self.count.setObjectName("library")
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Поиск по фонотеке")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(370)
        self.search.textChanged.connect(lambda: self.studio.filtered(self.studio.filter))
        self.mode = QLabel()
        self.mode.setObjectName("muted")
        playlists = button("Плейлист", lambda: None)
        playlists.setStyleSheet("padding:6px 18px 6px 10px")
        self.playlist_menu = menu = QMenu(playlists)
        playlists.setMenu(menu)
        menu.addAction("Открыть…", lambda: self.open_files(True))
        self.save_action = menu.addAction("Сохранить как…", self.save)
        menu.addAction("Демосет", self.demo)
        self.sleeve_action = menu.addAction("Стопка конвертов")
        self.sleeve_action.setCheckable(True)
        menu.addSeparator()
        self.clear_action = menu.addAction("Очистить", self.clear_playlist)
        col.addLayout(line(self.count, self.search, self.mode, None, self.order, playlists,
            button("＋ Добавить", lambda: self.open_files(False), "primary")))
        self.tempo_progress = QProgressBar()
        self.tempo_progress.setAlignment(Qt.AlignCenter)
        self.tempo_progress.setFormat("Анализ BPM   ·   %v из %m   ·   %p%")
        self.tempo_progress.setFixedHeight(22)
        self.tempo_progress.hide()
        col.addWidget(self.tempo_progress)
        self.table = LibraryTable(self)
        self.table_max_height = self.table.maximumHeight()
        self.table.setShowGrid(False)
        self.table.setToolTip("Shift — диапазон · Delete — убрать из списка · Двойной щелчок — играть на A")
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.cellDoubleClicked.connect(self.play_row)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setDragEnabled(True)
        self.table.setDragDropMode(QTableWidget.DragDrop)
        self.table.setAcceptDrops(True)
        self.table.setDefaultDropAction(Qt.CopyAction)
        self.table.setIconSize(QSize(38, 38))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(46)
        header = self.table.horizontalHeader()
        self.table.setHorizontalHeaderLabels(["№", "Трек", "Темп", "Время", "A", "B"])
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for i, width in enumerate([46, 400, 110, 80, 54, 54]):
            self.table.setColumnWidth(i, width)
        self.sleeves = Sleeves(self)
        self.table.itemSelectionChanged.connect(self.sleeves.update)
        shelf = line(self.table, self.sleeves)
        shelf.setStretch(0, 2)
        shelf.setStretch(1, 1)
        col.addLayout(shelf, 1)
        QShortcut(Qt.Key_Escape, self, activated=self.escape)
        QShortcut(Qt.Key_Space, self, activated=lambda: self.play_visible(self.view))
        self.arrange(layout)

    def set_sleeves(self, enabled):
        self.sleeves.setVisible(enabled)
        self.studio.data["sleeves"] = enabled
        self.studio.save()

    def refresh_waves(self):
        visible = self.waves_button.isChecked() and self.focus is None and not self.screen_mode
        self.waves.setVisible(visible)
        if visible:
            width = min(430, self.view.width()//2)
            self.waves.setGeometry((self.view.width()-width)//2, 5, width, min(96, self.view.height()//3))
            self.waves.update()

    def help(self):
        QMessageBox.information(self, "Как играть",
            "F2 — студия, запись и настройка звука. F9 — созерцание. Ctrl+F — поиск.\n"
            "Тяните головку тонарма для переноса иглы. Обод замедляет диск, правая кнопка ускоряет.\n\n"
            "Перетащите трек на пластинку или нажмите A / B. Пробел — пуск и пауза. "
            "Щелчок на волне перематывает трек, CUE возвращает к первой доле.\n\n"
            "Удерживайте винил для торможения. Вращайте и отпустите для продолжения. "
            "Тяните ручки микшера вверх и вниз. Двойной щелчок сбрасывает настройку.\n\n"
            "Тяните фон для поворота камеры, колесо меняет масштаб. "
            "Значки у ползунка разворачивают вертушки или список с волнами. Esc — назад.\n\n"
            "«2 экрана» — установка и управление на разных экранах или панорама "
            "с микшером по центру. Esc на любом экране возвращает обычное окно.\n\n"
            "waves показывает удары обеих дек. «Плейлист → Стопка конвертов» меняет вид списка.\n"
            "Перед AUTOMIX выберите порядок. Изменение темпа, баланса или позиции "
            "отключает автоматику. Плейлисты хранят пути к аудиофайлам.")

    def world(self, index):
        if self.dual_screens:
            self.left_view.place = index
            self.left_view.update()
        self.view.place = index
        self.view.update()

    def play_visible(self, view):
        self.play(view.deck if view.deck is not None else int(self.mixer.cross > .5))

    def reset_camera(self):
        view = self.left_view if self.dual_screens else self.view
        view.reset()

    def monitor_menu(self):
        screens = sorted(self.screen().virtualSiblings(), key=lambda s: s.geometry().center().x())
        if len(screens) < 2:
            QMessageBox.information(self, "2 экрана",
                "Подключите второй монитор и выберите «Расширить» в настройках экрана Windows.")
            return
        menu = QMenu(self)
        menu.setStyleSheet("QMenu { padding: 5px; border: 1px solid #333644; }"
                           "QMenu::item { padding: 8px 18px; }"
                           "QMenu::item:disabled { color: #ffc28f; background: #21232e; }"
                           "QMenu::item:selected { background: #343747; }")
        pairs = [(a, b) for i, a in enumerate(screens) for b in screens[i+1:]]
        start = max(0, screens.index(self.screen())-1)
        default = self.dual_screens or tuple(screens[start:start+2])
        if default in pairs:
            pairs.remove(default)
        else:
            default = pairs.pop(0)
        choices = {}
        for left, right in [default, *pairs]:
            if len(screens) > 2:
                heading = menu.addAction(f"{left.name()}  →  {right.name()}")
                self.availability(heading, "Это пара экранов. Выберите одну из двух раскладок под ней.", menu)
            for mode, title in (("desk", "Установка слева · Управление справа"),
                                ("pair", "Панорама сверху · Микшер по центру")):
                choices[menu.addAction(title)] = mode, left, right
        if self.dual_screens:
            menu.addSeparator()
            menu.addAction("Один монитор    Esc", self.leave_dual)
        choice = menu.exec(self.dual_button.mapToGlobal(self.dual_button.rect().bottomLeft()))
        menu.deleteLater()
        if choice in choices:
            mode, left, right = choices[choice]
            if left in QApplication.screens() and right in QApplication.screens():
                self.show_dual(mode, left, right)

    def show_dual(self, mode, left, right):
        if self.screen_mode == "list":
            self.expand(None)
        if not self.dual_screens:
            self.saved_geometry = self.saveGeometry()
            self.saved_camera = self.view.pitch, self.view.yaw, self.view.zoom
        if self.left_view is None:
            self.left_view = LeftView(self)
            self.left_view.setWindowTitle("VELVYNIL")
            QShortcut(Qt.Key_Escape, self.left_view, activated=self.leave_dual)
            QShortcut(Qt.Key_Space, self.left_view, activated=lambda: self.play_visible(self.left_view))
        self.dual_screens = left, right
        self.screen_mode = mode
        self.left_view.place = self.view.place
        self.left_view.deck = 0 if mode == "pair" else None
        self.view.deck = 1 if mode == "pair" else None
        self.left_view.reset()
        self.view.reset()
        for window, screen in ((self.left_view, left), (self, right)):
            window.setScreen(screen)
            window.move(screen.geometry().topLeft())
        self.left_view.showFullScreen()
        self.update_screen()

    def screen_removed(self, screen):
        if screen in self.dual_screens:
            self.leave_dual()

    def leave_dual(self):
        if not self.dual_screens:
            return
        self.dual_screens = ()
        self.left_view.release_drag()
        self.view.release_drag()
        self.left_view.hide()
        self.view.deck = None
        self.view.pitch, self.view.yaw, self.view.zoom = self.saved_camera
        self.expand(None)
        self.restoreGeometry(self.saved_geometry)
        self.view.update()

    def arrange(self, value):
        if self.screen_mode == "list":
            self.expand(None)
        self.view.vinyl = max(0, -value/50)
        self.view.reset()
        self.resize_list()

    def resize_list(self):
        h = self.height()
        if self.screen_mode in ("list", "desk"):
            self.table.setMinimumHeight(42)
            self.table.setMaximumHeight(self.table_max_height)
        else:
            self.table.setFixedHeight(round(clamp(h*(.28+self.scale.value()*.0052), 42, max(42,h-430))))
        self.search.setMinimumWidth(130 if self.width() < 1120 else 220)

    def resizeEvent(self, event):
        self.resize_list()

    def availability(self, item, reason, menu=None):
        """Для заблокированной команды указываем причину и способ её включить."""
        item.setProperty("disabledHint", reason)
        item.setEnabled(not reason)
        if reason:
            (menu or item).installEventFilter(self)

    def eventFilter(self, widget, event):
        if event.type() in (QEvent.ToolTip, QEvent.MouseButtonPress, QEvent.MouseButtonRelease):
            pos = event.pos() if event.type() == QEvent.ToolTip else event.position().toPoint()
            menu = isinstance(widget, QMenu)
            item = widget.actionAt(pos) if menu else widget
            reason = item.property("disabledHint") if item and not item.isEnabled() else None
            if reason:
                if event.type() != QEvent.MouseButtonPress:
                    rect = widget.actionGeometry(item) if menu else widget.rect()
                    QToolTip.showText(widget.mapToGlobal(pos), reason, widget, rect, 3500)
                return True
        return super().eventFilter(widget, event)

    def command(self, op, i=0, value=None):
        apply(self.mixer, op, i, value)
        if self.stream:
            self.stream.send(op, i, value)

    def escape(self):
        if self.focus is not None:
            self.solo(None)
        elif self.dual_screens:
            self.leave_dual()
        elif self.screen_mode:
            self.expand(None)

    def expand(self, mode):
        if self.dual_screens:
            self.leave_dual()
        if mode == self.screen_mode:
            mode = None
        self.screen_mode = mode
        listing = mode == "list"
        self.list_button.setText("\ue73f" if listing else "\ue740")
        title = "Вернуться к обычному виду (Esc)" if listing else "Плейлист на весь экран"
        self.list_button.setToolTip(title)
        self.list_button.setAccessibleName(title)
        self.update_screen()

    def update_screen(self):
        solo = self.focus is not None
        vinyl = self.screen_mode == "vinyl"
        fullscreen = solo or self.screen_mode is not None
        if fullscreen and not self.isFullScreen():
            self.was_maximized = self.isMaximized()
        pair = self.screen_mode == "pair"
        desk = self.screen_mode == "desk"
        self.availability(self.scale, "Вертушки на другом экране. Нажмите Esc, чтобы вернуться к одному экрану." if desk else "")
        self.resize_list()
        if vinyl or pair:
            self.layout().setContentsMargins(0, 0, 0, 0)
        else:
            self.layout().setContentsMargins(self.normal_margins)
        self.top.setVisible(not solo and not vinyl and not pair)
        self.bottom.setVisible(not solo and not vinyl and not pair)
        self.view.setVisible(solo or self.screen_mode not in ("list", "desk"))
        self.exit_vinyl.setVisible(vinyl)
        self.solo_bar.setVisible(solo)
        if fullscreen:
            self.showFullScreen()
        elif self.was_maximized:
            self.showMaximized()
        else:
            self.showNormal()

    def solo(self, i):
        if i is None:
            self.studio.cinema = None
            self.view.unsetCursor()
        if self.dual_screens:
            self.leave_dual()
        if i is not None:
            if not self.auto:
                self.restore = self.mixer.cross
                self.command("fade", value=i)
        elif self.restore is not None:
            self.command("fade", value=self.restore)
            self.restore = None
        self.focus = self.view.deck = i
        self.update_screen()
        self.view.reset()

    def manual(self, ending=False):
        if self.mixer.preview:
            self.command("preview")
        if not ending:
            self.changes = [None, None]
        if self.auto:
            self.auto = False
            self.sleeves.update()
            self.waiting_tempo = False
            self.command("cancel")
            self.cancel_loading()
            self.availability(self.order, "")
            self.toggle.setChecked(False)
            self.mode.clear()
            if self.focus is not None:
                self.restore = self.mixer.cross
                self.command("fade", value=self.focus)

    def play(self, i):
        if self.mixer.preview:
            self.command("preview")
            return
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

    def remove_selected(self):
        removed = {id(self.displayed[i.row()]) for i in self.table.selectionModel().selectedRows()
                   if not self.table.isRowHidden(i.row())}
        if not removed:
            return
        self.manual()
        self.library = [t for t in self.library if id(t) not in removed]
        self.remaining = deque()
        self.rows()

    def play_row(self, row, column):
        if column < 4:
            self.manual()
            self.load(0, self.displayed[row], "play_a")

    def choose(self, i, track):
        self.manual()
        self.load(i, track)

    def automix_from(self, track):
        if track in self.library:
            self.manual()
            self.toggle.setChecked(True)
            self.automix(track)

    def automix(self, first=None):
        if self.auto or not self.library:
            self.manual()
            self.toggle.setChecked(False)
            return
        self.changes = [None, None]
        self.command("reset")
        self.first_track = first
        self.up_next = None
        self.remaining = deque()
        self.auto = True
        self.sleeves.update()
        self.availability(self.order, AUTO_HINT)
        self.cancel_loading()
        self.waiting_tempo = self.tempo_job is not None
        if not self.waiting_tempo:
            self.begin_queue()

    def begin_queue(self):
        self.waiting_tempo = False
        a, b = self.mixer.decks
        i = int(b.play and (not a.play or self.mixer.cross > .5))
        d = self.mixer.decks[i]
        current = self.first_track or (d.audio.track if d.play and d.audio else None)
        if self.order.currentIndex() == music.Order.SMART:
            if current in self.library:
                ordered = self.smart_order(current)
                self.show_rows([current,*ordered])
            elif self.smart_advanced != (self.mixer.style == AUTOMIX_3):
                ordered = self.smart_order()
                self.show_rows(ordered)
            else:
                ordered = list(self.displayed)
            self.remaining = deque(ordered)
        else:
            self.remaining = deque(play_order(self.library, current, self.order.currentIndex()))
        if self.first_track in self.library:
            self.remaining.appendleft(self.first_track)
            self.advance(i, "start")
        elif current in self.library:
            self.start_auto(i)
        else:
            self.advance(i, "start")

    def start_auto(self, i):
        self.side = i
        self.command("start", i)
        self.advance(1-i, "queue")

    def advance(self, i, action):
        track = self.remaining.popleft() if self.remaining else None
        self.up_next = track if action == "queue" else None
        self.sleeves.update()
        if track:
            self.load(i, track, action)
        elif action == "start":
            self.manual()
            self.mode.setText("Нет доступных треков")
        else:
            self.mode.setText("Последний трек")

    def scan_rows(self):
        # Ограничиваем очередь миниатюр и оставляем оба потока дек свободными.
        changed = False
        for row, future in list(self.scans.items()):
            if not future.done():
                continue
            del self.scans[row]
            track = self.displayed[row]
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
            changed = True
        if changed and self.search.text():
            self.studio.filtered(self.studio.filter)
        while len(self.scans) < 16:
            row = next(self.unread, None)
            if row is None:
                break
            track = self.displayed[row]
            if not hasattr(track, "info"):
                self.scans[row] = self.reader.submit(read_row, track.path)

    def collect_tempo(self):
        row, future = self.tempo_job
        self.tempo_job = None
        track = self.displayed[row]
        smart = self.order.currentIndex() == music.Order.SMART
        if (not smart and track.bpm is not None) or future.cancelled():
            return
        try:
            result = future.result()
            if smart:
                music.annotate(track, result)
            track.bpm = result.bpm if smart else result
        except Exception as exc:
            track.issue = str(exc)
            track.info = ("Ошибка", "—")
        else:
            self.save_bpm()
        self.mark_row(row, track)

    def smart_order(self, current=None):
        self.smart_advanced = self.mixer.style == AUTOMIX_3
        return catalog.smart_order(self.library, current, self.mood,
                                   advanced=self.smart_advanced)

    def scan_tempo(self):
        if self.tempo_job:
            if not self.tempo_job[1].done():
                return
            self.collect_tempo()
        for completed, row in self.tempo_rows:
            track = self.displayed[row]
            smart = self.order.currentIndex() == music.Order.SMART
            if smart or track.bpm is None:
                self.tempo_progress.setValue(completed)
                self.tempo_progress.show()
                self.tempo_job = row, self.pool.submit(music.profile, track) if smart else self.pool.submit(music.read_tempo, track.path)
                return
        self.tempo_progress.hide()
        self.show_rows(self.smart_order() if self.order.currentIndex() == music.Order.SMART else play_order(self.library, None, music.Order.TEMPO))
        if self.waiting_tempo:
            self.begin_queue()

    def tick(self):
        if self.stream:
            try:
                self.stream.sync(self.auto)
            except (RuntimeError, OSError, EOFError) as exc:
                self.stream.close()
                self.stream = None
                self.manual()
                QMessageBox.warning(self, "Нет звука", str(exc))
        if self.tempo_job:
            self.scan_tempo()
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
                if action in ("queue", "start"):
                    self.advance(i, action)
                continue
            track.issue = None
            if track.bpm != audio.bpm:
                track.bpm = audio.bpm
                self.save_bpm()
            track.title = audio.title
            music.annotate(track, audio)
            track.icon = QIcon(QPixmap.fromImage(thumbnail(audio.cover)))
            if audio.cover:
                audio.sleeve = QPixmap.fromImage(QImage.fromData(audio.cover)).scaled(
                    420, 420, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            track.info = (f"{audio.bpm:g} BPM", clock(audio.duration))
            self.command("load", i, audio)
            if action == "queue":
                change = self.changes[i]
                now = monotonic()
                remaining = CYCLE-min(HALF, change.elapsed(now)) if change else 0
                m.queue(1-i, remaining, more=bool(self.remaining))
                if change:
                    active = m.decks[1-i]
                    available = (m.plan.start-active.pos)/max(1., active.speed)
                    change.prepare(now, available, m.plan.cue)
                if self.stream:
                    self.stream.send("plan", 1-i, m.plan)
                bars = m.plan.bars
                self.mode.setText(f"Переход · {bars} т." if bars else "Плавный переход")
                self.mode.setToolTip(self.studio.plan_hint(m.plan, 1-i, m.style))
            else:
                self.mode.clear()
            if action == "play_a":
                self.command("start", 0)
            elif action == "start":
                self.start_auto(i)
            self.mark()
        if self.auto and not self.waiting_tempo:
            if m.finished is not None:
                self.side, m.finished = m.finished, None
                old = 1-self.side
                self.changes[old] = Change(m.decks[old], monotonic())
                self.advance(old, "queue")
            elif not any(self.pending) and not m.plan:
                d = m.decks[self.side]
                if not d.play and d.pos >= d.duration:
                    self.changes[self.side] = Change(d, monotonic())
                    self.manual(ending=True)
        now = monotonic()
        m = m.visible
        for i, d in enumerate(m.decks):
            change = self.changes[i]
            if self.mixer.preview:
                change = None
            if change and d.play:
                self.changes[i] = change = None
            self.records[i] = change.sample(d, now) if change else resting(d)
        if self.focus is None:
            sync(self.cross, m.cross*1000)
            for panel in self.panels:
                panel.refresh()
        else:
            self.solo_play.setText("Ⅱ" if m.decks[self.focus].play else "▶")
        dt, self.frame_time = now-self.frame_time,now
        for i,d in enumerate(m.decks):
            r = self.records[i]
            change = self.changes[i]
            if (self.auto and not self.mixer.preview and m.plan and not m.plan.active
                    and i != m.side and not d.play and not d.held
                    and (not change or change.elapsed(now) >= CYCLE)):
                active = m.decks[m.side]
                remaining = m.plan.start-active.pos
                # При поздней смене даём игле опуститься до начала подводки.
                settled = ease((change.elapsed(now)-CYCLE)/(.4*change.scale)) if change else 1.
                cue_motion(r, m.plan.cue, d.duration, remaining, active.speed, settled)
                # Под рукой диджея винил проскальзывает по вращающемуся диску.
                self.platters[i] += dt*settled*ease((4.6-remaining)/.25)
            elif self.mixer.preview or not change:
                if self.stream and d.play and not d.held and not d.loop:
                    r.spin = clamp(d.pos+d.v*(.02-self.stream.latency),0,d.duration)
                    r.fraction = r.spin/(d.duration or 1)
                if self.mixer.preview:
                    r.platter = r.spin
                    continue
                if d.held and d.play:
                    self.platters[i] += dt*d.speed*d.rpm
                else:
                    self.platters[i] += dt*d.v
            else:
                self.platters[i] = r.spin
            r.platter = self.platters[i]
        for view in (self.view,self.left_view):
            if view and view.needle:
                i,fraction,_ = view.needle
                self.records[i].lift = .09
                self.records[i].fraction = fraction
        self.studio.tick(now)
        self.refresh_waves()
        # Освещение сцен продолжает меняться и на паузе.
        self.view.update()
        if self.dual_screens:
            self.left_view.update()

    def demo(self):
        if not any(t.demo for t in self.library):
            self.library.extend(music.Track.read(p, True) for p in sorted(music.ASSETS.glob("demo*.mp3")))
            self.rows()

    def clear_playlist(self):
        if QMessageBox.question(self, "Очистить плейлист?",
                "AUTOMIX выключится. Треки на деках и файлы на диске останутся.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.replace_playlist([])
            self.last_playlist = None
            self.remember_playlist()
            self.rows()

    def order_changed(self):
        if self.last_playlist is not None:
            self.remember_playlist()

    def remember_playlist(self):
        try:
            if self.last_playlist is None:
                self.session_file.unlink(missing_ok=True)
                return
            state = dict(path=str(self.last_playlist), order=self.order.currentIndex(), mood=self.mood)
            self.session_file.write_text(json.dumps(state, ensure_ascii=False), encoding="utf8")
        except OSError as exc:
            print(exc, file=sys.stderr)

    def restore_playlist(self):
        try:
            state = json.loads(self.session_file.read_text(encoding="utf8"))
            path = Path(state["path"])
            if not path.is_absolute() or path.suffix.lower() not in (".velvynil", ".spindeck"):
                return False
            tracks, order, target = music.open_playlist(path)
            order = music.Order(state.get("order", order))
            self.mood = clamp(int(state.get("mood",0)),0,3)
        except FileNotFoundError:
            return False
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            print(exc, file=sys.stderr)
            return False
        self.use_playlist(path, tracks, order, target)
        return True

    def use_playlist(self, path, tracks, order, target):
        self.replace_playlist(tracks, target)
        self.last_playlist = path.absolute() if path else None
        with QSignalBlocker(self.order):
            self.order.setCurrentIndex(int(order))
        self.rows()

    def replace_playlist(self, tracks, target=None):
        self.manual()
        self.cancel_loading()
        self.remaining = deque()
        self.mode.clear()
        self.library = tracks
        self.playlist_file = target

    def rows(self):
        if self.tempo_job:
            self.tempo_job[1].cancel()
            self.tempo_job = None
        self.tempo_progress.hide()
        if self.order.currentIndex() in (music.Order.TEMPO, music.Order.SMART):
            self.displayed = list(self.library)
            smart = self.order.currentIndex() == music.Order.SMART
            missing = [i for i, t in enumerate(self.displayed) if (not hasattr(t,"profile") if smart else t.bpm is None)]
            self.tempo_progress.setFormat(("Анализ DJ" if smart else "Анализ BPM")+"   ·   %v из %m   ·   %p%")
            self.tempo_rows = enumerate(missing)
            self.tempo_progress.setRange(0, len(missing))
            self.scan_tempo()
            if self.tempo_job:
                self.show_rows(self.displayed)
            return
        self.show_rows(list(self.library))

    def show_rows(self, tracks):
        self.displayed = tracks
        self.table.clearSelection()
        self.count.setText(f"Фонотека  ·  {len(self.library)}")
        empty = "" if self.library else "Фонотека пуста. Нажмите «＋ Добавить» или откройте плейлист."
        self.availability(self.save_action, empty, self.playlist_menu)
        self.availability(self.clear_action, empty, self.playlist_menu)
        self.availability(self.toggle, "" if self.auto else empty)
        self.table.setRowCount(len(self.library))
        for row, t in enumerate(self.displayed):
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
        for row, t in enumerate(self.displayed):
            self.mark_row(row, t)
        self.studio.filtered(self.studio.filter)

    def mark_row(self, row, t):
        self.sleeves.update()
        title = self.table.item(row, 1)
        detail = getattr(t, "issue", None) or getattr(t, "analysis", "")
        title.setToolTip(f"{t.path}\n{detail}" if detail else str(t.path))
        title.setText(getattr(t, "title", t.path.stem))
        if hasattr(t, "icon"):
            title.setIcon(t.icon)
        for i, value in enumerate(getattr(t, "info", ("—", "—"))):
            if i == 0 and t.bpm and value != "Ошибка":
                value = f"{t.bpm:g} BPM"
            self.table.setItem(row, 2+i, QTableWidgetItem(value))
            audio = self.mixer.decks[i].audio
            self.table.cellWidget(row, 4+i).setChecked(bool(audio and audio.track is t))

    def save_bpm(self):
        if self.playlist_file is None:
            return
        try:
            self.playlist_file.save_bpm()
        except (OSError, ValueError, RecursionError) as exc:
            path = self.playlist_file.path
            self.playlist_file = None
            warning = QMessageBox(QMessageBox.Warning, "BPM не сохранены",
                f"Не удалось обновить {path}.\n{exc}\n"
                "Чтобы сохранить результаты, сохраните плейлист в новый файл.",
                QMessageBox.Ok, self)
            warning.setAttribute(Qt.WA_DeleteOnClose)
            warning.open()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить плейлист", "Музыка.velvynil", "VELVYNIL (*.velvynil)")
        if path:
            try:
                self.playlist_file = music.save(Path(path), self.library, self.order.currentIndex())
                self.last_playlist = self.playlist_file.path.absolute()
                self.remember_playlist()
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Не удалось сохранить", str(exc))

    def open_files(self, playlist):
        if playlist:
            path, _ = QFileDialog.getOpenFileName(self, "Загрузить плейлист", "", "VELVYNIL (*.velvynil *.spindeck)")
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self, "Добавить MP3", "", "Музыка (*.mp3 *.flac *.wav *.ogg)")
        self.import_files([Path(p) for p in paths])

    def import_files(self, paths):
        if not paths:
            return
        paths = [item for p in paths for item in (sorted(f for f in p.rglob("*") if f.suffix.lower() in music.FORMATS and f.is_file()) if p.is_dir() else [p])]
        try:
            if any(p.suffix.lower() in (".velvynil", ".spindeck") for p in paths):
                if len(paths) != 1:
                    raise ValueError("Откройте один плейлист отдельно от MP3")
                if self.auto or any(not t.demo for t in self.library):
                    if QMessageBox.question(self, "Плейлист", "Заменить фонотеку и выключить AUTOMIX? "
                                            "Треки на деках останутся.") != QMessageBox.Yes:
                        return
                try:
                    playlist_path = paths[0]
                    tracks, order, target = music.open_playlist(playlist_path)
                except music.LegacyPlaylist:
                    folder = QFileDialog.getExistingDirectory(
                        self, "Старый плейлист. Куда распаковать MP3 в новую подпапку?",
                        str(paths[0].parent))
                    if not folder:
                        return
                    tracks, order, target = music.open_playlist(paths[0], Path(folder))
                    playlist_path = None  # Архив требует ручного выбора папки.
                self.use_playlist(playlist_path, tracks, order, target)
                self.remember_playlist()
                return
            else:
                batch = [music.Track.read(p) for p in paths if p.suffix.lower() in music.FORMATS]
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
        if self.studio.midi:
            self.studio.midi.close()
        # Поток мог закончить анализ между последним кадром и закрытием окна.
        if self.tempo_job and self.tempo_job[1].done():
            self.collect_tempo()
        if self.left_view is not None:
            self.left_view.hide()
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
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID("VELVYNIL.Desktop")
    app = QApplication(sys.argv)
    app.setApplicationVersion(VERSION)
    app.setWindowIcon(QIcon(str(Path(__file__).parent/"assets"/"velvynil.ico")))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    return app


def run():
    app = application()
    if "--check-build" in sys.argv:
        import tempfile
        global LAYOUT
        with tempfile.TemporaryDirectory() as temp:
            LAYOUT = Path(temp)/"layout"
            catalog.HOME = Path(temp)
            window = Window(sound="check")
            window.show()
            def verify():
                if any(window.pending):
                    QTimer.singleShot(50,verify)
                    return
                ok = window.stream is not None and all(d.audio and d.audio.mix.music is not None and d.audio.lufs > -100 for d in window.mixer.decks)
                if ok and not window.mixer.decks[0].play:
                    window.play(0)
                    QTimer.singleShot(500,verify)
                    return
                ok = ok and window.mixer.decks[0].pos>0
                ok = ok and not window.view.grabFramebuffer().isNull()
                window.close()
                app.exit(0 if ok else 2)
            QTimer.singleShot(400,verify)
            return app.exec()
    window = Window()
    window.show()
    return app.exec()

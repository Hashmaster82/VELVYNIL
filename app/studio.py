"""Дополнительные инструменты VELVYNIL, доступные из меню и по F2."""
import json
import math
from pathlib import Path
from time import monotonic

import sounddevice as sd
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QShortcut, QCursor
from PySide6.QtWidgets import (QMenu, QMessageBox, QInputDialog, QFileDialog,
    QListWidget, QListWidgetItem, QDialog, QVBoxLayout, QLineEdit, QListView)

from . import catalog, music
from .automix import AUTOMIX_2, AUTOMIX_3, AUTOMIX_31
from .widgets import AUTO_HINT, clock

NO_OUTPUT = "Нет аудиовыхода. Выберите устройство в «Выходы звука…» и перезапустите VELVYNIL."
PROFILES = {"Digital": (0,0,0,0), "New Vinyl": (.0006,0,0,0),
            "Vintage": (.002,.022,1.3,.0007), "Old Record": (.005,.065,2,.003)}
STYLES = ["Авто", "Плавное", "Клубное", "Энергичное", "Радио", "Минимальное вмешательство",
          "AUTOMIX 2.0", "AUTOMIX 3.0", "AUTOMIX 3.1"]
COMPARE_STYLES = (0, AUTOMIX_2, AUTOMIX_3, AUTOMIX_31)
MIX_HINT = "Правый щелчок — выбор режима и сравнение переходов A → B"


def action(menu, title, fn, checked=None):
    item = menu.addAction(title)
    item.triggered.connect(lambda *_: fn())
    if checked is not None:
        item.setCheckable(True)
        item.setChecked(checked)
    return item


class Studio:
    def __init__(self,w):
        self.w = w
        self.path = catalog.HOME/"studio.json"
        try:
            self.data = json.loads(self.path.read_text(encoding="utf8"))
            if not isinstance(self.data,dict):
                self.data = {}
        except (OSError,ValueError):
            self.data = {}
        self.profile = "Digital"
        self.fx = PROFILES[self.profile]
        self.inertia = 1.
        self.normal = self.limit = self.mechanics = self.grid = False
        self.cinema = self.sleep = self.midi = None
        self.last = [None,None]
        self.peak = 0
        self.filter = 0
        w.toggle.setText(self.mix_label())
        w.toggle.setContextMenuPolicy(Qt.CustomContextMenu)
        w.toggle.customContextMenuRequested.connect(self.mix_menu)
        w.toggle.setToolTip(MIX_HINT)
        self.previewing = False
        w.table.setContextMenuPolicy(Qt.CustomContextMenu)
        w.table.customContextMenuRequested.connect(self.context)
        QShortcut("F2",w,activated=self.menu)
        QShortcut("Ctrl+F",w,activated=self.find)
        QShortcut("F9",w,activated=self.look)

    def save(self):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data,ensure_ascii=False),encoding="utf8")
            tmp.replace(self.path)
        except OSError as exc:
            self.w.mode.setText("Настройки не сохранены")
            self.w.mode.setToolTip(str(exc))

    def settings(self):
        self.w.command("settings",value=(self.fx,self.inertia,self.normal,self.limit,self.mechanics))

    def toggle(self,key):
        setattr(self,key,not getattr(self,key))
        self.settings()
        for panel in self.w.panels:
            panel.wave.update()

    def vinyl(self,key):
        if key in PROFILES:
            self.fx = PROFILES[key]
        else:
            values = []
            for name,v,scale in zip(["Шум","Щелчки","Насыщение","Детонация"],self.fx,[.01,.1,3,.006]):
                x,ok = QInputDialog.getInt(self.w,"Свой винил",name+" (%)",round(v/scale*100),0,100)
                if not ok:
                    return
                values.append(x*scale/100)
            self.fx = tuple(values)
        self.profile = key
        self.settings()

    def number(self,key,label,initial,maximum):
        v,ok = QInputDialog.getInt(self.w,"VELVYNIL",label,initial,0 if key=="sleep" else 10,maximum)
        if ok:
            if key=="sleep":
                self.sleep = (monotonic()+60*v,self.w.mixer.volume) if v else None
            else:
                self.inertia = v/100
                self.settings()

    def mood(self,i):
        self.w.mood = i
        if self.w.order.currentIndex()==music.Order.SMART:
            self.w.rows()
            if self.w.last_playlist:
                self.w.remember_playlist()
        else:
            self.w.order.setCurrentIndex(music.Order.SMART)

    def preview_hint(self):
        w = self.w
        if w.auto:
            return AUTO_HINT
        if not w.stream:
            return NO_OUTPUT
        if w.stream.recording:
            return "Идёт запись сета. Выберите «Завершить запись»."
        steps = []
        for tag, deck in zip("AB", w.mixer.decks):
            if not deck.audio:
                steps.append(f"Загрузите трек на деку {tag}.")
            elif deck.play:
                steps.append(f"Остановите деку {tag}.")
        return "\n".join(steps)

    def mix_label(self):
        style = self.w.mixer.style
        return STYLES[style] if style in COMPARE_STYLES[1:] else "AUTOMIX"

    def select_style(self, i):
        w = self.w
        previous, w.mixer.style = w.mixer.style, i
        w.toggle.setText(self.mix_label())
        if ((previous == AUTOMIX_3) != (i == AUTOMIX_3)
                and w.order.currentIndex() == music.Order.SMART and not w.auto and not w.tempo_job):
            w.show_rows(w.smart_order())

    def styles(self, menu):
        for i in (*COMPARE_STYLES, *range(1, AUTOMIX_2)):
            action(menu, STYLES[i], lambda i=i:self.select_style(i), self.w.mixer.style == i)

    def mix_menu(self, pos):
        w = self.w
        menu = QMenu(w)
        menu.addSection("Стиль следующего перехода")
        self.styles(menu)
        menu.addSection("Сравнить A → B")
        for i in COMPARE_STYLES:
            item = action(menu, "Слушать · "+STYLES[i], lambda i=i:self.listen(i))
            w.availability(item, self.preview_hint(), menu)
        action(menu, "Остановить предпрослушивание", lambda:w.command("preview"))
        menu.exec(w.toggle.mapToGlobal(pos))
        menu.deleteLater()

    def menu(self):
        w = self.w
        m = QMenu(w)
        action(m,"Созерцание    F9",self.look,self.cinema is not None)
        action(m,"Сон через…",lambda:self.number("sleep","Минуты, 0 отключает",30,720),bool(self.sleep))
        action(m,"Фонотека · поиск и обложки    Ctrl+F",self.find)
        action(m,"Добавить папку…",self.folder)
        lib = m.addMenu("Показывать в списке")
        for i,label in enumerate(["Все записи","Избранное","Дубликаты путей"]):
            action(lib,label,lambda i=i:self.filtered(i),self.filter==i)
        action(m,"История прослушивания",lambda:QMessageBox.information(w,"Последние треки",
               "\n".join(Path(p).stem for p in self.data.get("history",[])[:20]) or "Пока пусто"))
        dj = m.addMenu("Умный DJ")
        w.availability(dj.menuAction(), AUTO_HINT if w.auto else "", m)
        for i,label in enumerate(catalog.MOODS):
            action(dj,label,lambda i=i:self.mood(i),w.mood==i)
        self.styles(m.addMenu("Стиль следующего перехода"))
        listen = action(m,"Прослушать переход A → B",self.listen)
        w.availability(listen, self.preview_hint(), m)
        action(m,"Остановить предпрослушивание",lambda:w.command("preview"))
        record = action(m,"Завершить запись" if w.stream and w.stream.recording else "Записать сет…",self.record)
        w.availability(record, "" if w.stream else NO_OUTPUT, m)
        fx = m.addMenu("Винил · "+self.profile)
        for key in [*PROFILES,"Свой"]:
            action(fx,key,lambda k=key:self.vinyl(k),self.profile==key)
        action(fx,"Инерция…",lambda:self.number("inertia","Инерция двигателя (%)",round(self.inertia*100),400))
        for label,k in [("Звуки механики","mechanics"),("Выравнивание −16 LUFS","normal"),
                        ("Мягкий лимитер","limit"),("Сетка долей","grid")]:
            action(m,label,lambda k=k:self.toggle(k),getattr(self,k))
        for i,d in enumerate(w.mixer.decks):
            sub = m.addMenu("Дека "+"AB"[i])
            tag = "AB"[i]
            reason = "" if d.audio else f"Дека {tag} пуста. Нажмите «{tag}» рядом с треком в фонотеке."
            w.availability(sub.menuAction(), reason, m)
            if d.audio:
                self.deck(sub,i,d)
        action(m,"Отключить наушники",lambda:self.phones(None))
        action(m,"Выходы звука…",self.devices)
        action(m,"MIDI…",self.controller)
        m.exec(QCursor.pos())
        m.deleteLater()

    def phones(self,i):
        if self.w.stream:
            self.w.stream.send("phones",value=i)

    def devices(self):
        try:
            devices = {f"{i} · {d['name']}":i for i,d in enumerate(sd.query_devices()) if d["max_output_channels"]>=2}
            new = {}
            for key,label,default in [("device","Основной выход","Системный"),("phones","Наушники","Отключены")]:
                opts = [default,*devices]
                name,ok = QInputDialog.getItem(self.w,"После перезапуска",label,opts,0,False)
                if not ok:
                    return
                new[key] = devices.get(name)
            if new["phones"] is not None and new["phones"] == (new["device"] if new["device"] is not None else sd.default.device[1]):
                raise ValueError("Нужны разные выходы")
            self.data.update(new)
            self.save()
        except Exception as e:
            QMessageBox.warning(self.w,"Звук",str(e))

    def controller(self):
        try:
            import mido
            port,ok = QInputDialog.getItem(self.w,"MIDI","Ноты 36/37 — пуск A/B, CC 1 — баланс, 2/3 — уровни",
                                          ["Отключить",*mido.get_input_names()],0,False)
            if ok:
                if self.midi:
                    self.midi.close()
                    self.midi = None
                if port!="Отключить":
                    self.midi = mido.open_input(port)
        except Exception as e:
            QMessageBox.warning(self.w,"MIDI",str(e))

    def plan_hint(self, plan, side, style):
        a, b = self.w.mixer.decks
        if side:
            a, b = b, a
        tail = max(0., a.audio.mix.end-plan.start-plan.length)
        head = max(0., plan.cue-b.audio.mix.start)
        labels = "BA" if side else "AB"
        lines = [f"{STYLES[style]} · {plan.bars} т." if plan.bars else STYLES[style],
                 f"Пропуск · конец {labels[0]} {tail:.1f} с + начало {labels[1]} {head:.1f} с = {tail+head:.1f} с"]
        if plan.bars:
            mid = plan.swap if plan.mid_swap is None else plan.mid_swap
            lines.append(f"Бас после {plan.bars*plan.swap:g} т. · середина после {plan.bars*mid:g} т.")
        if plan.high_shift:
            lines.append("Поздний вход верхов" if plan.high_shift > 0 else "Ранний уход верхов")
        if plan.bridge:
            lines.append("Переход через брейк")
        if plan.keep_tempo:
            lines.append("Общий темп трёх записей")
        return "\n".join(lines)

    def listen(self, style=None):
        mixer = self.w.mixer
        style = mixer.style if style is None else style
        plan = mixer.preview_plan(style)
        self.w.command("preview", value=plan)
        self.previewing = True
        self.w.toggle.setToolTip(self.plan_hint(plan, 0, style)+"\n"+MIX_HINT)

    def record(self):
        stream = self.w.stream
        if stream.recording:
            stream.send("record")
            return
        path,_ = QFileDialog.getSaveFileName(self.w,"Запись сета","Set.wav","WAV (*.wav);;MP3 (*.mp3)")
        if path and Path(path).suffix.lower() in (".wav",".mp3"):
            sources = [t.path for t in self.w.library]+[d.audio.track.path for d in self.w.mixer.decks if d.audio]
            if any(Path(path).resolve()==p.resolve() for p in sources):
                QMessageBox.warning(self.w,"Запись","Выберите файл вне исходных записей фонотеки.")
                return
            self.w.command("preview")
            stream.send("record",value=path)

    def deck(self,m,i,d):
        action(m,"Слушать в наушниках",lambda:self.phones(i))
        action(m,"33⅓ / 45 об/мин",lambda:self.change(i,"rpm",1.35 if d.rpm==1 else 1.),d.rpm>1)
        for n in (4,8,16,32):
            item = action(m,f"Петля · {n} долей",lambda n=n:self.loop(i,n))
            reason = "" if d.audio.bpm else "Темп трека не определён. Загрузите трек с известным BPM."
            self.w.availability(item, reason, m)
        action(m,"Выйти из петли",lambda:self.change(i,"loop",None))
        marks = self.data.setdefault("cue",{}).setdefault(str(d.audio.track.path),{})
        for k in "1234":
            action(m,"Поставить CUE "+k,lambda k=k:self.mark(marks,k,d.pos))
            if k in marks:
                action(m,"CUE "+k+" · "+clock(marks[k]),lambda k=k:self.w.seek(i,min(1.,marks[k]/d.duration)))

    def mark(self,marks,key,pos):
        marks[key] = pos
        self.save()

    def change(self,i,key,value):
        self.w.manual()
        self.w.command(key,i,value)

    def loop(self,i,n):
        d = self.w.mixer.decks[i]
        length = 60*n/d.audio.bpm
        if length<=d.duration:
            start = min(d.pos,d.duration-length)
            self.change(i,"loop",(start,start+length))

    def folder(self):
        path = QFileDialog.getExistingDirectory(self.w,"Папка с музыкой")
        if path:
            self.w.import_files([Path(path)])

    def find(self):
        w = self.w
        dlg = QDialog(w)
        dlg.setWindowTitle("Двойной щелчок выбирает трек в фонотеке")
        dlg.resize(780,520)
        layout = QVBoxLayout(dlg)
        search = QLineEdit()
        search.setPlaceholderText("Исполнитель, название или имя файла")
        layout.addWidget(search)
        items = QListWidget()
        items.setViewMode(QListView.IconMode)
        items.setMovement(QListView.Static)
        items.setResizeMode(QListView.Adjust)
        items.setIconSize(QSize(100,100))
        items.setGridSize(QSize(170,118))
        layout.addWidget(items)
        tracks = list(w.displayed)
        for t in tracks:
            item = QListWidgetItem(getattr(t,"title",t.path.stem))
            if hasattr(t,"icon"):
                item.setIcon(t.icon)
            item.setToolTip(item.text())
            items.addItem(item)
        def update(text):
            for i,t in enumerate(tracks):
                item = items.item(i)
                item.setHidden(text.casefold() not in (item.text()+" "+t.path.name).casefold())
        search.textChanged.connect(update)
        items.itemDoubleClicked.connect(lambda *_:dlg.accept())
        if dlg.exec() and items.currentRow()>=0:
            t = tracks[items.currentRow()]
            if t in w.displayed:
                self.filtered(0)
                w.table.selectRow(w.displayed.index(t))
        dlg.deleteLater()

    def matches(self, track):
        query = self.w.search.text().strip().casefold()
        return not query or query in f"{track.path.name} {getattr(track, 'title', '')}".casefold()

    def filtered(self,index):
        from collections import Counter
        self.filter = index
        self.w.sleeves.update()
        counts = Counter(str(t.path).casefold() for t in self.w.displayed)
        for row,t in enumerate(self.w.displayed):
            hide = (index==1 and str(t.path) not in self.data.get("stars",[])) or (index==2 and counts[str(t.path).casefold()]<2)
            self.w.table.setRowHidden(row,hide or not self.matches(t))

    def context(self,p):
        w = self.w
        row = w.table.rowAt(p.y())
        if row<0:
            return
        t = w.displayed[row]
        stars = self.data.setdefault("stars",[])
        path = str(t.path)
        def star():
            (stars.remove if path in stars else stars.append)(path)
            self.save()
            self.filtered(self.filter)
        def edit(move):
            if t not in w.library or w.auto:
                return
            old = w.library.index(t)
            w.library.remove(t)
            if move:
                w.library.insert(max(0,old+move),t)
            w.rows()
        m = QMenu(w)
        action(m,"Automix отсюда",lambda:w.automix_from(t))
        action(m,"Избранное",star,path in stars)
        for n,label in [(-1,"Выше"),(1,"Ниже"),(0,"Убрать из списка")]:
            reason = AUTO_HINT if w.auto else ""
            if not reason and n and w.order.currentIndex() != 0:
                reason = "Порядок задаёт программа. Выберите «По списку», чтобы перемещать треки."
            w.availability(action(m,label,lambda n=n:edit(n)), reason, m)
        m.exec(QCursor.pos())
        m.deleteLater()

    def look(self):
        w = self.w
        if self.cinema is not None:
            w.solo(None)
            return
        if w.focus is None:
            w.solo(w.side if w.auto and hasattr(w,"side") else int(w.mixer.cross>.5))
        self.cinema = monotonic()
        self.touch()

    def touch(self):
        if self.cinema is not None:
            self.idle = monotonic()
            self.w.solo_bar.show()
            self.w.view.unsetCursor()

    def tick(self,now):
        w = self.w
        if self.previewing and not w.mixer.preview:
            self.previewing = False
            w.toggle.setToolTip(MIX_HINT)
        if self.midi:
            try:
                for msg in self.midi.iter_pending():
                    if msg.type=="note_on" and msg.velocity and msg.note in (36,37):
                        w.play(msg.note-36)
                    if msg.type=="control_change":
                        if msg.control==1:
                            w.balance(msg.value*1000/127)
                        if msg.control in (2,3):
                            w.mixer.decks[msg.control-2].level = msg.value/127
            except Exception:
                self.midi = None
        if w.stream:
            if w.stream.warning:
                w.mode.setText(w.stream.warning)
                w.stream.warning = ""
            if w.stream.over:
                self.peak = now+1
            w.options.setText("● REC" if w.stream.recording else "PEAK" if now<self.peak else "☰")
        for i,d in enumerate(w.mixer.decks):
            if d.play and d.audio and self.last[i] is not d.audio.track:
                self.last[i] = d.audio.track
                history = self.data.setdefault("history",[])
                history.insert(0,str(d.audio.track.path))
                del history[100:]
                self.save()
        if self.sleep:
            end,volume = self.sleep
            if now>end-10:
                w.mixer.volume = volume*max(0,(end-now)/10)
            if now>=end:
                from .change import Change
                w.manual()
                for i,d in enumerate(w.mixer.decks):
                    w.command("play",i,False)
                    w.changes[i] = Change(d,now)
                self.sleep = None
                w.volume.setValue(0)
        if self.cinema is not None:
            v = w.view
            if w.auto and hasattr(w,"side") and w.side!=w.focus:
                w.focus = v.deck = w.side
            if now-self.idle>3:
                w.solo_bar.hide()
                v.setCursor(Qt.BlankCursor)
                t = now-self.cinema
                v.yaw = math.sin(t*.09)*.33
                v.pitch = 1.02+.22*math.sin(t*.12)
                v.zoom = .84+.14*math.cos(t*.12)
                v.update()

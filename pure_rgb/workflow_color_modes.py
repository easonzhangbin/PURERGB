"""Engine buttons and temporary previews for the native paper menu."""
from collections import OrderedDict
from copy import copy, deepcopy

from PyQt6.QtCore import QEvent, QTimer, pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .live_worker import EDITING_DOCUMENT_KEYS
from .native import sha256
from .preview_ui import Work
from .workflow_retained_fit import fit_key
from .workflow_ui_model import ENGINES, RESULT_MODES


ENGINE_LABELS = {"native": "NegPy 原生", "nikon": "Nikon CMS", "flex": "X5 演算"}


def commit_color(project, recipe, label):
    """Roll back a failed discrete colour edit, including the user's redo branch."""
    photo = project.photo()
    before = deepcopy(photo)
    # History entries refer to immutable snapshots. Copy the command list only,
    # so switching paper never clones a whole session of masks and recipes.
    history = copy(project._edit_history())
    history.commands = [command.copy() for command in history.commands]
    try:
        project.set_recipe(recipe, label=label)
    except (OSError, ValueError, RuntimeError):
        photo.clear()
        photo.update(before)
        project.edit_histories[photo["id"]] = history
        raise


class ColorModes(QWidget):
    currentIndexChanged = pyqtSignal(int)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.setAccessibleName("转换引擎")
        self.engines = tuple(ENGINES)
        self.index = 0
        self.paper_viewport = None
        self.photo_id = None
        self.buttons = {}
        self.timer = QTimer(self, singleShot=True, interval=170)
        self.timer.timeout.connect(self.try_mode)
        self.pending = self.active = self.image = None
        self.cache = OrderedDict()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.group = QButtonGroup(self)
        for index, key in enumerate(self.engines):
            button = QPushButton(ENGINE_LABELS[key])
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(0)
            button.setAccessibleName(ENGINES[key])
            button.setToolTip(ENGINES[key] + "\n适屏悬停试看 · 点击采用")
            button.setProperty("engine", key)
            button.installEventFilter(self)
            self.buttons["engine", key] = button
            self.group.addButton(button, index)
            row.addWidget(button, 1)
        self.group.idClicked.connect(self.setCurrentIndex)
        column.addLayout(row)
        self.calibrate = QPushButton("灰点校准…")
        self.calibrate.setToolTip("在当前引擎的精确适屏画面上选择已知中性灰。仅调整当前照片，可撤销。")
        self.calibrate.clicked.connect(self._calibrate)
        column.addWidget(self.calibrate)
        self.buttons["engine", "native"].setChecked(True)
        self.calibrate.hide()

    def bind_paper(self, paper):
        # Use the combo's catalog as the single source for both trial and selection.
        self.paper_viewport = paper.view().viewport()
        self.paper_viewport.setMouseTracking(True)
        self.paper_viewport.installEventFilter(self)
        paper.highlighted.connect(self._highlight_paper)

    def _highlight_paper(self, index):
        paper = self.host.paper
        if not self.isVisible() or self.currentData() != "native" or not paper.view().isVisible():
            return
        key = paper.itemData(index)
        selection = ("native", key)
        if self.pending == selection or (self.active and self.active["selection"] == selection):
            return
        self.cancel()
        if key and index != paper.currentIndex():
            self.pending = selection
            self.timer.start()

    def _calibrate(self):
        from .scanner_neutral import calibrate_scanner_neutral

        self.cancel()
        calibrate_scanner_neutral(self.host)

    def findData(self, engine):
        return self.engines.index(engine)

    def currentData(self):
        return self.engines[self.index]

    def setCurrentIndex(self, index):
        if self.index == index:
            return
        self.cancel()
        self.index = index
        self.buttons["engine", self.currentData()].setChecked(True)
        self.currentIndexChanged.emit(index)

    def sync(self, photo):
        self.setCurrentIndex(self.findData(photo["engine"]))
        self.photo_id = photo["id"]
        self.calibrate.setVisible(photo["engine"] != "native")

    def eventFilter(self, watched, event):
        if watched is self.paper_viewport:
            if event.type() in (QEvent.Type.Enter, QEvent.Type.MouseMove):
                # Re-entering the same row need not emit highlighted again.
                self._highlight_paper(self.host.paper.view().indexAt(event.position().toPoint()).row())
            elif event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
                self.cancel()
        elif event.type() == QEvent.Type.Enter:
            self.cancel()
            if watched.isEnabled() and not watched.isChecked():
                self.pending = (watched.property("engine"), None)
                self.timer.start()
        elif event.type() in (QEvent.Type.Leave, QEvent.Type.Hide, QEvent.Type.EnabledChange):
            self.cancel()
        return False

    def cancel(self):
        self.timer.stop()
        self.pending = None
        w = self.host
        active, self.active = self.active, None
        if active and active["token"] == w.token and active.get("submitted"):
            if any(job and job["token"] == w.token for job in (w.live.active, w.live.pending)):
                w._invalidate_edited_frame()
        if self.image is not None and w.canvas.interactive_image is self.image:
            w.canvas.set_interactive_image(None)
        self.image = None

    def _available(self):
        w = self.host
        return (not w.closing and w.step == 3 and not w.tasks.busy and not w.loading
                and w.current_photo() and w.current_photo()["id"] == self.photo_id
                and w.canvas.fit_mode and w._can_show_tone_frame() and w._tone_drag is None
                and w.canvas.interactive_image is None and not w.base_display_pending
                and not w.preview_activity.active and w._shown_frame_matches())

    def try_mode(self):
        """A detached draft, the existing preview worker, and no exact follow-up on hover."""
        w = self.host
        selection, self.pending = self.pending, None
        if not selection or not self._available() or w.live.pending or w.live.active:
            return
        engine, paper = selection
        try:
            photo = deepcopy(w.current_photo())
            if engine != photo["engine"]:
                w.project._activate_engine(photo, engine)
            if paper is not None:
                photo["drafts"][engine]["paper"] = paper
            recipe, _ = w.project._highlight_reference_recipe(photo)
            job = w.project.source_job(photo)
            if not job:
                return
            repair = w.project.repair_context(photo, recipe)
            if bool(repair) != bool(w.shown_context.get("repair_plan_sha256")):
                return
            manifest = w.project.workspace.root / "runs" / job["id"] / "manifest.json"
            context = w.preview_context(recipe=recipe, repair_plan=repair)
            context["engine"] = engine
            key = fit_key(manifest, context, repair, w.native_fit_edge)
            if not key:
                return
            stamp = (key, w.display_revision, w.proof_space)
            label = w.paper.itemText(w.paper.findData(paper)) if paper else ENGINES[engine]
            self.active = dict(token=w.token, stamp=stamp, label=label, selection=selection, manifest=manifest,
                               context=context, repair=repair)
            if stamp in self.cache:
                self._show(self.active, self.cache[stamp])
                return
            retained = w.retained_fits.latest(key)
            if retained:
                self._read(self.active, retained["records"][0])
                return
            # Native repair masks require an exact request. Never bypass them in a proxy.
            if repair and engine == "native":
                self.cancel()
                return
            w.token += 1
            self.active.update(token=w.token, submitted=True)
            w.live.submit(dict(
                token=w.token, manifest=str(manifest), manifest_sha256=sha256(manifest),
                mode=RESULT_MODES[engine], draft_recipe=recipe,
                controls={k: v for k, v in recipe.items()
                          if k in (*EDITING_DOCUMENT_KEYS, "exposure_ev", "cool_tone")},
                full_resolution=False, tone_edit=True, engine_proxy=True, interactive_edge=704,
                defer_reference=True, repair_plan=repair,
            ))
        except (OSError, ValueError, RuntimeError, KeyError):
            # A missing profile or source is reported by the normal selection path.
            self.cancel()

    def reuse_trial(self):
        """Clicking a validated trial needs refinement only, never a second proxy."""
        w = self.host
        if not self.cache:
            return False
        try:
            recipe = w.project.prepare_highlight_reference()
            repair = w.project.repair_context(recipe=recipe)
            context = w.preview_context(recipe=recipe, repair_plan=repair)
            key = fit_key(w.project.preview_base(), context, repair, w.native_fit_edge)
        except (ValueError, OSError):
            return False
        image = self.cache.get((key, w.display_revision, w.proof_space))
        if image is None:
            return False
        w.canvas.set_interactive_image(image, "快速预览 · 正在准备精确画面")
        return True

    def receive(self, event):
        active = self.active
        if not active or not active.get("submitted") or event["token"] != active["token"]:
            return False
        self._read(active, event["records"][0], event)
        return True

    def _read(self, active, record, event=None):
        w = self.host
        target, proof, discard = w.display_target, w.proof_space, w.live.discard

        def read():
            try:
                return w.display_cache.get_interactive_image(record, target, proof=proof)
            finally:
                if event is not None:
                    discard(event)

        work = Work(active["token"], read)
        work.signals.done.connect(lambda _, image: self._show(active, image))
        work.signals.failed.connect(lambda *_: self.cancel() if self.active is active else None)
        w.tone_display_pool.start(work)

    def _show(self, active, image):
        w = self.host
        if (self.active is not active or active["token"] != w.token or not self._available()
                or image is None or image.isNull()):
            return
        key, revision, proof = active["stamp"]
        if (revision != w.display_revision or proof != w.proof_space or
                key != fit_key(active["manifest"], active["context"], active["repair"], w.native_fit_edge)):
            return
        if image.sizeInBytes() <= 704 * 704 * 4:
            self.cache[active["stamp"]] = image
            self.cache.move_to_end(active["stamp"])
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
        self.image = image
        w.canvas.set_interactive_image(image, "试看 · " + active["label"])

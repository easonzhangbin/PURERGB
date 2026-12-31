"""Render the first Native gesture on the verified capture while the RAW worker is cold."""

from pathlib import Path
from weakref import proxy

from PyQt6.QtCore import QThreadPool

from .diagnostics import event, span
from .measurement_method import smart_support_requested, uses_native_endpoints
from .preview_ui import Work


class ColdCaptureFeedback:
    """Keep one small authenticated source; its SDK objects run on a serial pool."""

    def __init__(self, window):
        self.window = window
        self.pool = QThreadPool(window)
        self.pool.setMaxThreadCount(1)
        self.key = self.owner = self.active = self.pending = None
        # Only the worker attests these identities. Keep no extra image buffers.
        self._bindings = {}
        self.generation = 0
        self.priming = False
        self.wanted_base = self.prepared_base = self.warming = None

    def prime(self, binding):
        if self.window.closing:
            return
        path, digest = binding["manifest"], binding["digest"]
        self._bindings.pop(path, None)
        self._bindings[path] = binding
        if len(self._bindings) > 8:
            self._bindings.pop(next(iter(self._bindings)))
        key = (path, digest, binding["capture_sha256"])
        if self.key == key and (self.owner is not None or self.priming):
            return
        self.generation += 1
        generation = self.generation
        self.key, self.owner, self.pending = key, None, None
        self.priming = True
        self.prepared_base = self.wanted_base = None

        def read():
            if generation != self.generation:
                return None
            from .density_preview_v44 import DensityPreviewCache
            from .draft_preview import DraftPreview, _identity
            from .native_capture_proxy import read_capture_proxy

            verified = {(p, sha): tuple(identity) for p, sha, identity in binding["inputs"]}
            if any(_identity(p) != identity for (p, _), identity in verified.items()):
                return None
            owner = DraftPreview(path, digest, Path(path).parent, authenticated_inputs=verified)
            cache = owner.density_preview = DensityPreviewCache(owner)
            # The local owner holds its cache. Queued renders hold the owner until they finish.
            cache.owner = proxy(owner)
            cache.cold_capture = read_capture_proxy(owner.path.parent, owner.manifest, attested_digest=binding["capture_sha256"])
            return owner if cache.cold_capture is not None else None

        def ready(_, owner):
            if not self.window.closing and generation == self.generation:
                self.owner, self.priming = owner, False
                self.schedule_displayed_base()

        work = Work(0, read)
        work.signals.done.connect(ready)
        work.signals.failed.connect(lambda token, _: ready(token, None))
        self.pool.start(work)

    def warm_displayed_base(self, binding, context):
        """Prepare only the small upstream RGB16 base of the exact frame now on screen."""
        w = self.window
        if (w.closing or not context or context.get("engine") != "native"
                or w._tone_drag is not None
                or w.shown_context is not context or w.display_target is None):
            return
        recipe = context["recipe"]
        if not uses_native_endpoints(recipe) or smart_support_requested(recipe):
            return
        if binding is None:
            # A retained Fit can return without another packet from the worker.
            if not self._bindings:
                return
            try:
                binding = self._bindings.get(str(w.project.preview_base().resolve()))
            except (OSError, RuntimeError, ValueError):
                return
            if binding is None:
                return
            self.prime(binding)
        if self.key != (binding["manifest"], binding["digest"], binding["capture_sha256"]):
            return
        # The SDK base precedes orientation and the four finishing control groups.
        # Crop, ROI, RAW exposure in native_controls, and native headroom remain dependencies.
        finish = {"exposure_ev", "output_controls", "post_controls", "common_positive_controls", "output_orientation"}
        dependencies = {key: value for key, value in recipe.items() if key not in finish}
        if recipe.get("common_positive_controls"):
            from .native_headroom import native_tonal_evs

            if (evs := native_tonal_evs(recipe)) is not None:
                dependencies["native_tonal_evs"] = evs
        # A repaired settled image can supply its upstream base only when its
        # repair was actually replayed. The next gesture must validate the plan again.
        receipt = context.get("repair_plan_sha256")
        if receipt and not (context.get("preview_quality") or {}).get("repair_replay"):
            return
        self.wanted_base = ((dependencies, receipt), context)
        self.schedule_displayed_base()

    def schedule_displayed_base(self):
        w = self.window
        if (not self.wanted_base or self.owner is None or self.warming is not None or self.active is not None
                or w.closing or w._tone_drag is not None):
            return
        key, context = self.wanted_base
        if context.get("repair_plan_sha256") and not w._can_show_tone_frame():
            return
        self.wanted_base = None
        if context is not w.shown_context or self.prepared_base == (key, self.owner.density_preview.cold_capture.base_key):
            return
        recipe = context["recipe"]
        repair = None
        if receipt := context.get("repair_plan_sha256"):
            repair = w.project.repair_context(recipe=recipe)
            if not repair or repair.get("receipt_sha256") != receipt:
                return
        generation = self.generation
        owner, target, proof = self.owner, w.display_target, w.proof_space
        self.warming = job = object()

        def prepare():
            from .native_original_preview import try_original_density_screen
            from .workflow_display_cache import _interactive_converted_image

            if generation != self.generation or self.active is not None:
                return False
            request = dict(mode="native", controls={}, tone_edit=True, draft_recipe=recipe, interactive_edge=704)
            with span("native_cold_prepare_display_base", confirmed_repair=bool(repair)):
                validated, mode, _ = owner._validate(request)
                if repair:
                    from .repair_plan import validate_frame

                    validate_frame(repair, validated, owner.manifest, mode)
                    request.update(repair_plan=repair, defer_repair=True)
                if not try_original_density_screen(owner, request, validated, mode, capture_only=True, base_only=True):
                    return False
                # Open the actual proof/display transforms on one pixel. The real gesture
                # converts its own pixels against its current display and proof profile.
                base, icc = owner.density_preview.cold_capture.base
                _interactive_converted_image(base[:1, :1], icc, target, proof, 1)
                return owner.density_preview.cold_capture.base_key

        def completed(_, prepared_key):
            if self.warming is job:
                self.warming = None
            if w.closing:
                return
            if prepared_key and generation == self.generation:
                self.prepared_base = (key, prepared_key)
            self.schedule_displayed_base()

        work = Work(0, prepare)
        work.signals.done.connect(completed)
        work.signals.failed.connect(lambda token, _: completed(token, False))
        self.pool.start(work, -1)

    def submit(self, request):
        w = self.window
        if not request.get("tone_edit") or not request.get("interactive_edge") or request.get("mode") != "native":
            return False
        key = (str(Path(request["manifest"]).resolve()), request["manifest_sha256"])
        if self.key is None or self.key[:2] != key:
            return False
        request["capture_sha256"] = self.key[2]
        if (self.owner is None or w.display_target is None
                or (w.live.process is not None and w._tone_source_is_resident() and not w.live.active)
                or request.get("engine_proxy")
                or not w._can_show_tone_frame() or (request.get("repair_plan") and not request.get("defer_repair"))
                or not uses_native_endpoints(request["draft_recipe"]) or smart_support_requested(request["draft_recipe"])):
            return False
        self.wanted_base = None
        if self.active is not None:
            self.pending = request
        else:
            self._start(request)
        return True

    def _start(self, request):
        w = self.window
        token = self.active = request["token"]
        owner, target, proof, revision = self.owner, w.display_target, w.proof_space, w.display_revision
        generation = self.generation
        context = w.preview_contexts[token]

        def render():
            if w.closing or generation != self.generation or token != w.token:
                return None
            from .native_original_preview import try_original_density_screen
            from .workflow_display_cache import _interactive_converted_image

            recipe, mode, _ = owner._validate(request)
            frame = try_original_density_screen(owner, request, recipe, mode, capture_only=True)
            if frame is None:
                return None
            pixels, _, icc = frame
            quality = owner.preview_quality
            if request.get("defer_repair"):
                from .repair_plan import validate_frame

                validate_frame(request["repair_plan"], recipe, owner.manifest, mode)
                quality = {**quality, "repair_deferred": True}
            image = _interactive_converted_image(pixels, icc, target, proof, 1)
            return image, quality

        def finish(_, result):
            self.active = None
            if w.closing:
                return
            pending, self.pending = self.pending, None
            if result is not None and revision == w.display_revision and generation == self.generation:
                image, quality = result
                w._present_tone_image(token, {**context, "preview_quality": quality}, image)
            elif result is None and w.token == token and generation == self.generation:
                w.live.submit(request)
            else:
                w._finish_pending_tone_release(token)
            if pending is not None and pending["token"] == w.token:
                if not self.submit(pending):
                    w.live.submit(pending)
            elif w.tone_preview_timer.isActive():
                if result is not None and revision == w.display_revision and generation == self.generation:
                    w._dispatch_queued_tone_preview(token, context)
                else:
                    w.dispatch_tone_preview()

        def failed(_, message):
            event("capture_feedback_fallback", reason=message)
            finish(token, None)

        work = Work(token, render)
        work.signals.done.connect(finish)
        work.signals.failed.connect(failed)
        self.pool.start(work, 1)

    def close(self):
        self.generation += 1
        self.pool.clear()
        self.pool.waitForDone()
        if self.owner is not None:
            self.owner.close()
        self.key = self.owner = self.pending = None
        self._bindings.clear()

"""Borrow a verified full-grid Native draft while saving the source for dust review."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile


def _digest(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measurement_identity(recipe, roi, source, config, window):
    """Bind a diagnostic to the measured corrected pixels, metering policy and process."""
    from .workspace import source_recipe_identity

    return _digest([
        source_recipe_identity(recipe), list(roi), source.shape, source.dtype.str,
        hashlib.sha256(memoryview(source).cast("B")).hexdigest(),
        asdict(config.process), recipe["smart_metering"], asdict(window),
    ])


def offer_for_anchor(anchor):
    if not anchor or not anchor.get("owned") or anchor["mode"] != "native":
        return None
    if "repair_source_offer" not in anchor:
        report = anchor["manifest"]
        if not report.get("repair_measurement_identity"):
            return None
        anchor["repair_source_offer"] = dict(directory=str(anchor["directory"]), manifest_sha256=_digest(report))
    return anchor["repair_source_offer"]


def borrow_offer(live, parent):
    """Pin both files across preview shutdown. A cache on another volume simply misses."""
    from .diagnostics import event

    offer = getattr(live, "repair_source_offer", None)
    if not offer:
        return None, None
    temp = None
    try:
        origin = Path(offer["directory"])
        if origin.parent.resolve() != (live.directory / "draft-analysis").resolve():
            return None, None
        temp = tempfile.TemporaryDirectory(prefix=".dust-anchor-", dir=parent)
        for name in ("manifest.json", "native.tiff"):
            os.link(origin / name, Path(temp.name) / name)
        return temp, {**offer, "directory": temp.name}
    except OSError as exc:
        if temp:
            temp.cleanup()
        event("dust_render_anchor_unavailable", reason=str(exc))
        return None, None


def checked_offer(request, recipe, roi, source, config, window, *, want_color):
    from .draft_preview import _anchor_recipe, _saved_color_valid
    from .diagnostics import event
    from .measurement_method import validate_saved_smart_measurement

    offer = request.get("repair_render_anchor")
    if (not offer or request.get("only_mode") != "native" or request.get("transient_preview")
            or recipe.get("measurement_method") != "smart_zonal"):
        return None, None
    try:
        folder = Path(offer["directory"])
        saved = json.loads((folder / "manifest.json").read_bytes())
        if (_digest(saved) != offer["manifest_sha256"] or saved["state"] != "complete"
                or saved["raw_hashes_unchanged"] is not True or saved["inputs"] != request["inputs"]
                or saved["source_shape"] != list(source.shape) or list(roi) != saved["roi"]
                or not validate_saved_smart_measurement(saved)
                or saved["repair_measurement_identity"] != measurement_identity(recipe, roi, source, config, window)):
            return None, None
        diag = saved["smart_density_processing"]
        advisory = diag.get("automatic_avoidance") or {}
        if advisory.get("fallback") or advisory.get("candidate_trial_error"):
            return None, None
        if (not want_color or saved["recipe"] != _anchor_recipe(recipe, "native")
                or not _saved_color_valid(saved, "native")):
            return diag, None
        record = saved["results"]["native"]
        if record["shape"] != saved["source_shape"] or record["icc_sha256"] != saved["icc_sha256"]:
            return diag, None
        # The exact bytes read now are the bytes passed to inspect_tiff below.
        # A replaced file cannot combine an old digest and new TIFF contents.
        payload = (folder / "native.tiff").read_bytes()
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            return diag, None
        return diag, (payload, saved)
    except (OSError, KeyError, ValueError, TypeError):
        event("dust_render_anchor_unavailable", reason="invalid-or-incomplete-draft")
        return None, None

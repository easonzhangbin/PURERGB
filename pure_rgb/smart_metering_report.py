"""Diagnostic zone readings and advisory candidates for the smart density meter."""

from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from .measurement_method import checked_smart_metering
from .shared_density_metering_v43 import window_from_document
from .smart_metering import smart_density_window, smart_pixel_support


def _digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _zone_readings(source, roi, document, support=...):
    """Exact selected areas; bounded samples of linear transmission for the hover display."""
    if support is ...:
        support = smart_pixel_support(source.shape, roi, document)
    x0, y0, x1, y1 = roi
    rows, cols = document["zones"]
    # Zone limits use the same half-open edges as the displayed grid.
    xe = [(x1 - x0) * i // cols for i in range(cols + 1)]
    ye = [(y1 - y0) * i // rows for i in range(rows + 1)]
    stride = max(1, math.ceil(max(x1 - x0, y1 - y0) / 512))
    records = []
    for top, bottom in zip(ye, ye[1:]):
        for left, right in zip(xe, xe[1:]):
            total = (bottom - top) * (right - left)
            mask = None if support is None else support[top:bottom, left:right]
            count = total if mask is None else int(np.count_nonzero(mask))
            values = source[
                y0 + top : y0 + bottom : stride, x0 + left : x0 + right : stride
            ]
            if mask is not None:
                values = values[mask[::stride, ::stride]]
            values = values.reshape(-1, 3)
            if count and not len(values):
                # Preserve even a one-pixel-wide manual inclusion in the readout.
                first_y, first_x = divmod(int(mask.argmax()), right - left)
                values = source[y0 + top + first_y, x0 + left + first_x][None, :]
            values = values[np.isfinite(values).all(axis=1)]
            low = median = high = None
            if len(values):
                log_values = np.log10(np.maximum(values, 1e-6))
                low, median, high = np.quantile(
                    log_values, [0.05, 0.50, 0.95], axis=0
                ).tolist()
            records.append(
                dict(
                    source_xyxy=[x0 + left, y0 + top, x0 + right, y0 + bottom],
                    total_pixel_area=total,
                    supported_pixel_area=count,
                    retained_fraction=count / total if total else 0.0,
                    diagnostic_sample_count=len(values),
                    median_log_rgb=median,
                    low_log_rgb=low,
                    high_log_rgb=high,
                )
            )
    return records


def _suggestions(source, roi, policy):
    if not policy:
        return None
    from .automatic_metering_v31 import detect_automatic_avoidance
    from .immutable_source_v44 import certificate_for

    cert = certificate_for(source)

    def detect():
        # Preserve the certified immutable source object whenever it is already
        # contiguous and read-only; taking .view() breaks certificate_for() and
        # forces serial 1-core execution plus repeated full-source SHA-256 scans.
        if source.flags.c_contiguous and not source.flags.writeable:
            return detect_automatic_avoidance(source, roi, policy)
        readonly = np.ascontiguousarray(source).view()
        readonly.setflags(write=False)
        return detect_automatic_avoidance(readonly, roi, policy)

    try:
        report = cert.automatic_result(roi, policy, detect) if cert else detect()
    except ValueError as error:
        # Failing an optional diagnostic must not erase an already measured window.
        return dict(
            application_action="suggest",
            candidate_exclusions=[],
            automatic_exclusions=[],
            fallback="diagnostic-unavailable",
            reason=str(error),
        )
    if report.get("automatic_exclusions"):
        raise ValueError("智能分区异常提示返回了未经确认的排除区域。")
    return report


def _candidate_impact(source, config, roi, meter, window, candidates):
    # Model exactly the geometry produced by explicitly accepting the group in the UI.
    rectangles = [
        list(box)
        for box in dict.fromkeys(
            tuple(box) for box in [*meter["excluded_rois"], *candidates]
        )
    ]
    if len(rectangles) > 64:
        return None
    trial = smart_density_window(
        source, config, roi, {**meter, "excluded_rois": rectangles}
    )
    return dict(
        units="optical-density",
        dense_delta=(np.asarray(window.log_dense) - trial.log_dense).tolist(),
        thin_delta=(np.asarray(window.log_thin) - trial.log_thin).tolist(),
    )


def make_receipt(source, roi, recipe, window, *, config=None):
    from .zonal_highlights import smart_highlight_evidence

    document = checked_smart_metering(recipe["smart_metering"])
    support = smart_pixel_support(source.shape, roi, document["metering"])
    result = asdict(window)
    result["metadata"]["zonal_metering"] = dict(
        statistic="selected-linear-source-log10-p05-p50-p95",
        zone_records=_zone_readings(source, roi, document["metering"], support),
    )
    advisory = _suggestions(source, roi, document.get("automatic_avoidance"))
    if (
        config is not None
        and advisory
        and not advisory.get("fallback")
        and advisory.get("candidate_exclusions")
    ):
        try:
            impact = _candidate_impact(
                source,
                config,
                roi,
                document["metering"],
                window,
                advisory["candidate_exclusions"],
            )
        except ValueError as error:
            advisory["candidate_trial_error"] = str(error)
        else:
            if impact is not None:
                advisory["candidate_impact"] = impact
    info = dict(
        version=1,
        contract_document=document,
        metering_window=result,
        automatic_avoidance=advisory,
        highlight_evidence=smart_highlight_evidence(source, roi, result, support, config),
    )
    info["sha256"] = _digest(info)
    return info


def validate_receipt(manifest):
    """An independent pixel/source check is required by callers reusing saved images."""
    try:
        info = manifest["smart_density_processing"]
        if (
            info["version"] != 1
            or info["contract_document"]
            != checked_smart_metering(manifest["recipe"]["smart_metering"])
            or info["sha256"]
            != _digest({k: v for k, v in info.items() if k != "sha256"})
        ):
            return False
        window = window_from_document(
            json.loads(json.dumps(info["metering_window"], allow_nan=False))
        )
        if window.provider not in ("negpy-original", "smart-masked-native-v1") or list(
            window.analysis.roi
        ) != list(manifest["roi"]):
            return False
        reported = dict(info["metering_window"])
        reported["metadata"] = {
            k: v for k, v in reported["metadata"].items() if k != "zonal_metering"
        }
        return _digest(reported) == _digest(manifest["density_window"])
    except (ValueError, KeyError, TypeError, OverflowError, AttributeError):
        return False

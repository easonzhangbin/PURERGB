"""Installed PURE Neg CLI transactions. Never edit its signed review records."""

import hashlib
import io
import json
import os
from contextlib import contextmanager, suppress
from pathlib import Path
import subprocess
import threading

import numpy as np
import tifffile

from .native import sha256
from .preview_data import _checked_pixels, contiguous_rgb_layout, deflate_rgb_strips, validate_rgb_file
from .raw_import import file_identity
from .workspace import write_json

DEFAULT_BACKEND = Path("/Applications/PURE Neg.app/Contents/Resources")
_BACKEND_CACHE_LOCK = threading.RLock()
_BACKEND_IDENTITY_CACHE = None


def _backend_stat_stamp(root):
    names = [
        "runtime/node",
        "runtime/image-codec",
        "src/cli.cjs",
        "src/processor.cjs",
        "src/review.cjs",
        "src/tiff.cjs",
        "src/brush.cjs",
    ]
    seen = set(names)
    for directory in (
        root / "src",
        root / "vendor",
        root / "runtime/FibreNet.mlmodelc",
    ):
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                name = str(path.relative_to(root))
                if name not in seen:
                    seen.add(name)
                    names.append(name)
    return tuple((name, file_identity(root / name)) for name in names)


def backend_identity(root=DEFAULT_BACKEND):
    global _BACKEND_IDENTITY_CACHE
    root = Path(root).resolve(strict=True)
    stamp = (str(root), _backend_stat_stamp(root))
    with _BACKEND_CACHE_LOCK:
        cached = _BACKEND_IDENTITY_CACHE
    if cached is not None and cached[0] == stamp:
        return {
            "root": cached[1]["root"],
            "files": dict(cached[1]["files"]),
            "fingerprint": cached[1]["fingerprint"],
        }
    assets = {name: sha256(root / name) for name, _ in stamp[1]}
    result = {
        "root": str(root),
        "files": assets,
        "fingerprint": hashlib.sha256(
            json.dumps(assets, sort_keys=True).encode()
        ).hexdigest(),
    }
    if _backend_stat_stamp(root) == stamp[1]:
        with _BACKEND_CACHE_LOCK:
            _BACKEND_IDENTITY_CACHE = (stamp, {
                "root": result["root"],
                "files": dict(assets),
                "fingerprint": result["fingerprint"],
            })
    return result


def _env_for_pixels(pixel_count, *, overlap_models=True):
    from .workflow_performance import hardware_info, system_memory_pressure

    env = os.environ.copy()
    hardware = hardware_info()
    threads = env.get("PURE_RGB_IO_THREADS", str(hardware["cpu_count"]))
    if not threads.isdecimal() or int(threads) < 2 or env.get("PURENEG_CONSERVE_MEMORY") == "1":
        return env
    if system_memory_pressure() != "normal" or (hardware["total_memory_bytes"] or 0) < 16 * 1024**3:
        return env
    # PURE Neg also uses 64 MP as the boundary for its large-scan memory path.
    if pixel_count <= 64_000_000:
        env.setdefault("PURENEG_TIFF_WORKERS", str(min(4, int(threads))))
        if overlap_models:
            env.setdefault("PURENEG_OVERLAP_MODELS", "1")
    return env


def _detection_environment(source):
    with tifffile.TiffFile(source) as tif:
        page = tif.pages[0]
        pixel_count = page.imagewidth * page.imagelength
    return _env_for_pixels(pixel_count, overlap_models=True)


def _command_environment(command, flags):
    if command not in ("redetect", "preview", "confirm"):
        return None
    review_path = flags.get("review")
    if not review_path:
        return None
    try:
        doc = json.loads(Path(review_path).read_text())
        width = int(doc.get("width") or 0)
        height = int(doc.get("height") or 0)
        if width > 0 and height > 0:
            return _env_for_pixels(width * height, overlap_models=(command == "redetect"))
    except (OSError, ValueError, TypeError):
        return None
    return None


def run_cli(root, work_root, command, flags, on_progress=lambda event: None, *, environment=None):
    root, work_root = Path(root).resolve(), Path(work_root).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    if environment is None:
        environment = _command_environment(command, flags)
    argv = [
        str(root / "runtime/node"),
        str(root / "src/cli.cjs"),
        command,
        "--work-dir",
        str(work_root),
    ]
    for name, value in flags.items():
        if name in ("input", "output", "review", "edits"):
            value = Path(value).resolve()
        argv.extend(["--" + name, str(value)])
    expected = {
        "prepare": "review",
        "inspect-review": "review",
        "preview": "preview",
        "confirm": "result",
        "redetect": "redetected",
    }[command]
    final = None
    with (work_root / "stderr.log").open("ab") as stderr:
        process = subprocess.Popen(
            argv,
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            encoding="utf-8",
        )
        try:
            for line in process.stdout:
                if len(line) > 4_000_000:
                    raise ValueError("PURE Neg 返回的数据行过大")
                event = json.loads(line)
                if event.get("type") == "progress":
                    on_progress(event)
                elif event.get("type") == "error":
                    raise RuntimeError(event.get("message", "PURE Neg 处理失败"))
                elif event.get("type") == expected:
                    final = event
            code = process.wait()
            if code != 0 or final is None:
                raise RuntimeError(
                    f"PURE Neg 未完成 {command}，退出码 {code}；请查看 stderr.log"
                )
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    return final


def _bind_source(record):
    path = Path(record["path"])
    before = file_identity(path)
    if sha256(path) != record["sha256"]:
        raise ValueError("样片 TIFF 已变化，哈希核验失败")
    validate_rgb_file(path, before[2])
    if file_identity(path) != before:
        raise ValueError("审核源 TIFF 在读取期间改变")
    return before


@contextmanager
def _repair_rows(path, file_size, *, digest_out=None):
    with path.open("rb") as stream, tifffile.TiffFile(stream) as tif:
        layout = contiguous_rgb_layout(tif, file_size)
        if layout is None:
            compressed = deflate_rgb_strips(tif, file_size)
            if compressed is None:
                pixels, icc = _checked_pixels(path)
                yield pixels.shape, icc, pixels.__getitem__
                return
            shape, icc, strips = compressed
            rest = None

            def read_strips(rows):
                nonlocal rest
                output = np.empty((rows.stop - rows.start, *shape[1:]), dtype=np.uint16)
                start = 0
                while start < len(output):
                    if rest is None or not len(rest):
                        rest = next(strips, None)
                        if rest is None:
                            raise ValueError("除尘 TIFF 的压缩像素区不完整")
                    copied = min(len(rest), len(output) - start)
                    output[start : start + copied] = rest[:copied]
                    rest = rest[copied:]
                    start += copied
                return output

            try:
                yield shape, icc, read_strips
                if next(strips, None) is not None:
                    raise ValueError("除尘 TIFF 的压缩像素区尺寸不匹配")
            finally:
                strips.close()
            return

        shape, icc, offset, dtype = layout
        row_bytes = shape[1] * shape[2] * dtype.itemsize
        hasher = hashlib.sha256() if digest_out is not None else None
        bytes_read = 0
        expected_pixel_bytes = shape[0] * row_bytes
        if hasher is not None:
            stream.seek(0)
            remaining = offset
            while remaining > 0:
                chunk = stream.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("除尘 TIFF 头部不完整")
                hasher.update(chunk)
                remaining -= len(chunk)
        else:
            stream.seek(offset)

        def read(rows):
            nonlocal bytes_read
            size = (rows.stop - rows.start) * row_bytes
            packed = stream.read(size)
            if len(packed) != size:
                raise ValueError("除尘 TIFF 的像素区不完整")
            if hasher is not None:
                hasher.update(packed)
                bytes_read += size
            return np.frombuffer(packed, dtype=dtype).reshape(-1, *shape[1:])

        yield shape, icc, read
        if hasher is not None and bytes_read == expected_pixel_bytes:
            while True:
                tail = stream.read(1 << 20)
                if not tail:
                    break
                hasher.update(tail)
            if stream.tell() == file_size:
                digest_out.append(hasher.hexdigest())


def verify_repair(source, cleaned, mask, *, source_identity=None):
    paths = Path(source["path"]), Path(cleaned), Path(mask)
    if source_identity is None:
        source_identity = _bind_source(source)
    before = tuple(map(file_identity, paths))
    if before[0] != source_identity:
        raise ValueError("审核源 TIFF 在除尘期间改变")
    mask_bytes = paths[2].read_bytes()
    mask_sha = hashlib.sha256(mask_bytes).hexdigest()
    coverage = tifffile.imread(io.BytesIO(mask_bytes))
    if coverage.ndim == 3 and coverage.shape[2] == 1:
        coverage = coverage[..., 0]
    cleaned_digest = []
    with (_repair_rows(paths[0], before[0][2]) as (shape, original_icc, original),
          _repair_rows(paths[1], before[1][2], digest_out=cleaned_digest) as (actual_shape, actual_icc, actual)):
        if (actual_shape != shape or min(shape[:2]) <= 0 or actual_icc != original_icc
                or coverage.shape != shape[:2] or coverage.dtype != np.uint8):
            raise ValueError("除尘结果尺寸、RGB16、ICC 或蒙版不匹配")
        changed_pixels = mask_pixels = outside = 0
        rows = max(1, (1024 * 1024) // shape[1])
        for start in range(0, shape[0], rows):
            band = slice(start, min(start + rows, shape[0]))
            mask_band = coverage[band]
            before_rgb, after_rgb = original(band), actual(band)
            changed = before_rgb[..., 0] != after_rgb[..., 0]
            changed |= before_rgb[..., 1] != after_rgb[..., 1]
            changed |= before_rgb[..., 2] != after_rgb[..., 2]
            changed_pixels += int(np.count_nonzero(changed))
            mask_pixels += int(np.count_nonzero(mask_band))
            outside += int(np.count_nonzero(changed & (mask_band == 0)))
        if outside:
            raise ValueError(f"除尘蒙版外有 {outside} 像素变化，结果未通过")
    cleaned_sha = cleaned_digest[0] if cleaned_digest else sha256(paths[1])
    if tuple(map(file_identity, paths)) != before:
        raise ValueError("除尘 TIFF 或蒙版在核验期间改变")
    return {
        "path": str(cleaned),
        "sha256": cleaned_sha,
        "icc_sha256": hashlib.sha256(actual_icc).hexdigest(),
        "shape": list(shape),
        "mask_path": str(mask),
        "mask_sha256": mask_sha,
        "changed_pixels": changed_pixels,
        "mask_pixels": mask_pixels,
        "outside_mask_changed_pixels": outside,
    }


def prepare(request, on_progress):
    root = Path(request["directory"]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    identity = backend_identity(request.get("backend", DEFAULT_BACKEND))
    source = request["source"]
    source_identity = _bind_source(source)
    receipt = {
        "state": "preparing",
        "source": source,
        "backend": identity,
        "work_root": str(root / "backend-work"),
        "revision": request["revision"],
    }
    write_json(root / "receipt.json", receipt)
    result = run_cli(
        identity["root"],
        receipt["work_root"],
        "prepare",
        {
            "input": source["path"],
            "output": root / "published",
            "polarity": request.get("polarity", "bright"),
            "detect": request.get("detect", "dust,scratches,fibers"),
            "sensitivity": request.get("sensitivity", 1),
        },
        on_progress,
        environment=_detection_environment(source["path"]),
    )
    review = result["review"]
    if review["depth"] != 16:
        raise ValueError("PURE Neg 审核源位深发生变化")
    validation = verify_repair(source, review["cleanedPath"], review["maskPath"],
                               source_identity=source_identity)
    receipt.update(
        state="ready",
        review_path=result["reviewPath"],
        review=review,
        preview=validation,
        keep_rebate=bool(review.get("rebateBakedIn")),
        protected_regions=[],
        edits={"excludedRegions": [], "strokes": []},
    )
    write_json(root / "receipt.json", receipt)
    return receipt


REDETECT_THRESHOLD_FIELDS = (
    "dust", "fibers", "scratches", "patches", "curl", "softness"
)


def _keep_rebate(request, receipt):
    # Older receipts only recorded the last choice on the detection transaction.
    previous = receipt.get("redetection", {}).get("keep_rebate", False)
    current = receipt.get("keep_rebate", previous) or receipt.get("review", {}).get("rebateBakedIn", False)
    value = request.get("keep_rebate", current)
    if type(value) is not bool:
        raise ValueError("保留片边选项必须是布尔值")
    return value


def _redetect_thresholds(request, receipt=None):
    """Map the dialog's percent-style request onto PURE Neg 0.5..2 factors."""
    thresholds = {}
    for field in REDETECT_THRESHOLD_FIELDS:
        value = request.get(field, 1.0)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"重新检测 {field} 灵敏度必须是数值")
        value = float(value)
        if not 0.5 <= value <= 2.0:
            raise ValueError(f"重新检测 {field} 灵敏度必须在 0.5 到 2 之间")
        thresholds[field] = value
    return thresholds, _keep_rebate(request, receipt or {})


def redetect(request, on_progress):
    """Re-run detection with explicit thresholds against the same source.

    The CLI builds a brand-new signed review and remaps prior exclusions; the
    bridge re-verifies the new raster/mask against the immutable source before
    swapping the receipt's review pointer.
    """
    path = Path(request["receipt"]).resolve()
    original = path.read_bytes()
    receipt = json.loads(original)
    if receipt["state"] not in ("ready", "previewed"):
        raise ValueError("审核不可重新检测；请重新分析，不能改写签名记录或锁")
    if request["revision"] != receipt["revision"]:
        raise ValueError("当前配方与审核来源不一致，请重新除尘")
    current = backend_identity(receipt["backend"]["root"])
    if current["fingerprint"] != receipt["backend"]["fingerprint"]:
        raise ValueError("PURE Neg 引擎自分析后发生变化，请重新除尘")
    source_identity = _bind_source(receipt["source"])
    edits = request.get("edits", receipt["edits"])
    if set(edits) - {"excludedRegions", "strokes"}:
        raise ValueError("本桥接只支持灰尘排除与补修，不包含牛顿环")
    thresholds, keep_rebate = _redetect_thresholds(request, receipt)
    import uuid

    edits_path = path.parent / ("edits-" + uuid.uuid4().hex + ".json")
    edits_path.write_text(
        json.dumps(edits, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )
    flags = {
        "review": receipt["review_path"],
        "edits": edits_path,
        "dust-sensitivity": thresholds["dust"],
        "fiber-sensitivity": thresholds["fibers"],
        "scratch-sensitivity": thresholds["scratches"],
    }
    # PURE Neg 0.4.8 takes only the three original thresholds.
    for key, flag in (("patches", "patch-sensitivity"), ("curl", "fiber-curl"), ("softness", "fiber-softness")):
        if thresholds[key] != 1.0:
            flags[flag] = thresholds[key]
    if keep_rebate:
        flags["keep-rebate"] = "yes"

    # Redetection builds a separate review. Keep the current one usable even
    # if the worker is terminated before the new pixels have been verified.
    result = run_cli(current["root"], receipt["work_root"], "redetect", flags, on_progress)
    review = result["review"]
    if review["depth"] != 16:
        raise ValueError("PURE Neg 重新检测源位深发生变化")
    remapped_edits = {
        "excludedRegions": result.get("excludedRegions", []),
        "strokes": edits["strokes"],
    }
    # The signed review always points to the unedited detector output.
    rendered = result.get("preview")
    if rendered is None:
        if any(remapped_edits.values()) or keep_rebate:
            raise ValueError("PURE Neg 未返回保留人工修改和片边设置的预览，已保留原审核")
        rendered = review
    validation = verify_repair(
        receipt["source"], rendered["cleanedPath"], rendered["maskPath"],
        source_identity=source_identity,
    )
    if path.read_bytes() != original:
        raise ValueError("重新检测期间审核已变更，已保留当前审核")
    receipt.pop("live_preview_stage", None)
    receipt.pop("edits_path", None)
    receipt.update(
        state="ready",
        review_path=result["reviewPath"],
        review=review,
        preview=validation,
        edits=remapped_edits,
        keep_rebate=keep_rebate,
        protected_regions=rendered.get("protectedRegions", []),
        redetection={
            "thresholds": thresholds,
            "keep_rebate": keep_rebate,
            "unmatched_exclusions": result.get("unmatchedExclusions", 0),
            "edits_path": str(edits_path),
        },
    )
    write_json(path, receipt)
    return receipt


def revise(request, on_progress, confirm=False):
    path = Path(request["receipt"]).resolve()
    receipt = json.loads(path.read_text())
    if receipt["state"] not in ("ready", "previewed"):
        raise ValueError("审核不可继续；请重新分析，不能改写签名记录或锁")
    if request["revision"] != receipt["revision"]:
        raise ValueError("当前配方与审核来源不一致，请重新除尘")
    current = backend_identity(receipt["backend"]["root"])
    if current["fingerprint"] != receipt["backend"]["fingerprint"]:
        raise ValueError("PURE Neg 引擎自分析后发生变化，请重新分析")
    source_identity = _bind_source(receipt["source"])
    edits = request.get("edits", receipt["edits"])
    if set(edits) - {"excludedRegions", "strokes"}:
        raise ValueError("本桥接只支持灰尘排除与补修，不包含牛顿环")
    import uuid

    edits_path = path.parent / ("edits-" + uuid.uuid4().hex + ".json")
    encoded_edits = json.dumps(
        edits, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if len(encoded_edits.encode("utf-8")) > 8_000_000:
        raise ValueError("审核选择文件超过 PURE Neg 接口限制")
    edits_path.write_text(encoded_edits)
    flags = {"review": receipt["review_path"], "edits": edits_path}
    keep_rebate = _keep_rebate(request, receipt)
    if keep_rebate:
        flags["keep-rebate"] = "yes"
    elif receipt.get("review", {}).get("rebateBakedIn"):
        raise ValueError("原检测结果已应用片边保护，请先重新检测")
    replace_live = not confirm and bool(request.get("replace_live_preview"))
    previous_stage = receipt.get("live_preview_stage") if replace_live else None
    previous_edits = receipt.get("edits_path") if previous_stage else None
    if confirm:
        flags.update(
            output=request["output"],
            format="tiff",
            mask="yes",
            **{
                "export-settings": '{"space":"keep","depth":"keep","compression":"none"}'
            },
        )
    if confirm:
        receipt.update(state="confirming", edits=edits, edits_path=str(edits_path))
        write_json(path, receipt)
    try:
        result = run_cli(
            current["root"],
            receipt["work_root"],
            "confirm" if confirm else "preview",
            flags,
            on_progress,
        )
        cleaned = result["paths"]["cleaned"] if confirm else result["cleanedPath"]
        mask = result["paths"]["mask"] if confirm else result["maskPath"]
        validation = verify_repair(receipt["source"], cleaned, mask, source_identity=source_identity)
    except BaseException as error:
        if confirm:
            receipt.update(state="uncertain", error=str(error))
            write_json(path, receipt)
        raise
    receipt.update(
        state="confirmed" if confirm else "previewed",
        edits=edits,
        edits_path=str(edits_path),
        keep_rebate=keep_rebate,
        protected_regions=result.get("protectedRegions", []),
        preview=validation,
    )
    if confirm:
        receipt["published"] = result
    if replace_live:
        receipt["live_preview_stage"] = str(Path(cleaned).parent)
    else:
        receipt.pop("live_preview_stage", None)
    write_json(path, receipt)
    if previous_stage:
        # Only reclaim files from the previous automatic preview after the
        # receipt points at the verified replacement. The signed review and
        # published outputs are outside this temporary stage.
        stage = Path(previous_stage).resolve()
        review_dir = Path(receipt["review_path"]).resolve().parent
        if stage.parent == review_dir and stage.name.startswith("preview-") and stage != Path(cleaned).resolve().parent:
            with suppress(OSError):
                for name in ("cleaned.tiff", "dust-mask.tiff", "report.json"):
                    (stage / name).unlink(missing_ok=True)
                stage.rmdir()
            if previous_edits:
                old_input = Path(previous_edits)
                if old_input.parent == path.parent and old_input.match("edits-*.json"):
                    with suppress(OSError):
                        old_input.unlink(missing_ok=True)
    return receipt

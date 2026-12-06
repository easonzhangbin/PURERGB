"""Replay a certified linear triplet for editing when an original is offline."""

from copy import deepcopy
from types import SimpleNamespace

from negpy.services.rendering.image_processor import ImageProcessor

from .decoded_cache import restore_source, source_anchor
from .native import triplet_decode_config
from .raw_import import _digest, is_standard_import, validate_frozen_import


def source_unavailable(paths, *, requires_raw=False):
    reason = "此项预览需要原件。" if requires_raw else "此项预览缺少可验证的缓存。"
    return ValueError(
        f"原始 RAW 离线：{paths[0]}。{reason}"
        "请连接存放原片的磁盘，或将 RAW 放回原位置后重试。"
    )


class _CaptureProcessor(ImageProcessor):
    """Use the pinned SDK's normal source cache with decoding disabled after binding."""

    def bind_capture(self, meta, source, manifest, file_path, params):
        recipe = manifest["recipe"]
        receipt = meta["receipt"]
        if (meta["negpy_cache_key"][0] != file_path or meta["import_token"] != _digest(receipt)
                or [b["path"] for b in receipt["bands"]] != recipe["raw"]
                or [b["role"] for b in receipt["bands"]] != list("RGB")):
            raise ValueError("离线缓存的通道或导入身份不匹配")
        self.pure_chromatic_aberration = recipe.get("chromatic_aberration", False)
        self.pure_lens_profile = recipe.get("lens_profile")
        self.pure_registration_check = recipe.get("registration_check")
        self.pure_raw_import_receipt = deepcopy(receipt)
        self.pure_raw_import_token = meta["import_token"]
        self.pure_flatfield_sampled_source_mean_absolute_change = meta["flatfield_sampled_change"]
        validate_frozen_import(self, manifest, source)
        camera = meta["camera_metadata"]
        if (not isinstance(camera, (tuple, list)) or len(camera) != 2
                or not isinstance(meta["color_space"], str) or not meta["color_space"]):
            raise ValueError("离线缓存缺少印相所需的相机色彩信息")
        self._cam_xyz_by_path[file_path] = tuple(camera)
        self.capture_path = file_path
        self.capture_scan = params.rgbscan
        self.capture_pixels = source, None, meta["color_space"]
        try:
            # Let the SDK construct the key for the actual settings and offline
            # file timestamps. All subsequent calls must hit that exact source.
            self._load_source_f32(file_path, params)
        finally:
            self.capture_pixels = None

    def _load_source_f32(self, file_path, params, fast_decode=False, unmix=True):
        if (file_path != self.capture_path or params.rgbscan != self.capture_scan
                or params.hdr.hdr_enabled or params.stitch.stitch_enabled or fast_decode or not unmix):
            raise source_unavailable(self.offline_raw_paths, requires_raw=True)
        return super()._load_source_f32(file_path, params, fast_decode, unmix)

    def _decode_oriented_f32(self, file_path, params, *args, **kwargs):
        if self.capture_pixels is None:
            raise source_unavailable(self.offline_raw_paths, requires_raw=True)
        return self.capture_pixels


def open_capture(owner):
    from .workflow_retained_fit import offline_capture_binding

    recipe = owner.recipe
    manifest = owner.manifest
    if (not is_standard_import(recipe.get("raw_import"))
            or manifest.get("raw_hashes_unchanged") is not True):
        raise source_unavailable(owner.offline_raw_paths)
    red, green, blue = recipe["raw"]
    config = triplet_decode_config(green, blue)
    shape = source_anchor(manifest)["flatfield_reference_shape"] if recipe.get("flatfield") else None
    processor = _CaptureProcessor(use_gpu=False)
    processor.offline_raw_paths = owner.offline_raw_paths
    try:
        binding = offline_capture_binding(manifest)
        restored = restore_source(processor, manifest, recipe, config.to_dict(), shape,
                                  red, config, frozen=True, offline=True)
        if restored is None:
            raise source_unavailable(owner.offline_raw_paths)
        source, certificate = restored
        if binding is not None and binding != offline_capture_binding(manifest):
            binding = None
        return SimpleNamespace(processor=processor, config=config, source=source, retained_fit_binding=binding), certificate
    except BaseException:
        processor.cleanup()
        processor.destroy_all()
        raise

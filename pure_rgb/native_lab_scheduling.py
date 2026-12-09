"""Run the original Lab stages on only the input pixels needed by fit grids."""

from dataclasses import dataclass

import numpy as np
from negpy.features.lab.logic import chroma_denoise_sigma, gaussian_kernel_1d
from negpy.features.lab.models import SharpenMethod

from .diagnostics import span


_MIN_SOURCE_PIXELS = 1024 * 1024
_TILE_PIXELS = 4 * 1024 * 1024
_FILTER_ALIGNMENT = 16


def _lab_halo(config, scale_factor):
    if config.glow_amount > 0 or config.halation_strength > 0:
        return None
    if config.sharpen > 0 and (config.sharpen_auto_masking or config.sharpen_method != SharpenMethod.USM):
        return None
    sigma = chroma_denoise_sigma(config.chroma_denoise, scale_factor)
    chroma = len(gaussian_kernel_1d(sigma)) // 2 + 1 if sigma else 0
    sharpen = max(len(gaussian_kernel_1d(config.sharpen_radius)) // 2, 2) if config.sharpen > 0 else 0
    # Chroma's low-pass gradient reads one extra pixel. Fixed USM reads
    # blur or gradient/morphology support from the preceding chroma result.
    return chroma + sharpen


@dataclass(frozen=True)
class LabGridSchedule:
    grids: tuple
    source_pixels: int
    scheduled_pixels: int
    left: int
    right: int
    bands: tuple

    def render(self, image, processor, context, *, check=None, fused=False):
        outputs = tuple(np.empty(((y1 - y0 + step - 1) // step, (x1 - x0 + step - 1) // step, 3),
                                 dtype=np.float32)
                        for (x0, y0, x1, y1), step in self.grids)
        name = "native_preview_fused_rgb_tiles" if fused else "native_preview_sampled_lab"
        with span(name, source_pixels=self.source_pixels, scheduled_pixels=self.scheduled_pixels,
                  grids=len(self.grids), bands=len(self.bands)):
            for start, end, low, high in self.bands:
                if check is not None:
                    check()
                support = image[low:high, self.left:self.right]
                tile = processor(support, context, (self.left, low)) if fused else processor(support, context)
                for output, ((x0, y0, x1, y1), step) in zip(outputs, self.grids):
                    first = max(0, (start - y0 + step - 1) // step)
                    stop = min(len(output), (min(end, y1) - y0 + step - 1) // step)
                    if first < stop:
                        output[first:stop] = tile[y0 + first * step - low:y0 + stop * step - low:step,
                                                  x0 - self.left:x1 - self.left:step]
        return outputs


def grid_intersection(grid, bounds):
    """Clip to requested pixels, preserving the original grid origin."""
    (x, y, r, b), step = grid
    x0, y0, x1, y1 = bounds
    left = x + max(0, (x0 - x + step - 1) // step) * step
    top = y + max(0, (y0 - y + step - 1) // step) * step
    right, bottom = min(r, x1), min(b, y1)
    if left >= right or top >= bottom:
        return None
    return ((left, top, right, bottom), step)


@dataclass(frozen=True)
class RemainingLabGrid:
    """An exact subset already exists. Fill the four surrounding strips on demand."""
    grid: tuple
    cached_grid: tuple
    pixels: np.ndarray
    strips: tuple

    def render(self, image, processor, context, *, check=None, fused=False):
        (x, y, r, b), step = self.grid
        output = np.empty((len(range(y, b, step)), len(range(x, r, step)), 3), dtype=np.float32)

        def paste(grid, pixels):
            (left, top, _, _), _ = grid
            row, column = (top - y) // step, (left - x) // step
            h, w = pixels.shape[:2]
            output[row:row+h, column:column+w] = pixels

        paste(self.cached_grid, self.pixels)
        for schedule in self.strips:
            result, = schedule.render(image, processor, context, check=check, fused=fused)
            paste(schedule.grids[0], result)
        return (output,)


def shared_tile_capacity():
    from .output_orientation_cache import cache_budget_bytes

    # The tile passes allocate several float RGB and Lab buffers at once.
    return max(_TILE_PIXELS, min(_TILE_PIXELS * 4, cache_budget_bytes() // 128))


def schedule_remaining_grid(shape, config, context, grid, cached):
    cached_grid, pixels = cached
    (x, y, r, b), _ = grid
    (left, top, right, bottom), _ = cached_grid
    strips = []
    for bounds in ((x, y, r, top), (x, top, left, bottom), (right, top, r, bottom), (x, bottom, r, b)):
        clipped = grid_intersection(grid, bounds)
        if clipped is not None:
            schedule = schedule_lab_grids(shape, config, context, (clipped,), tile_pixels=shared_tile_capacity())
            if schedule is None:
                return None
            strips.append(schedule)
    if sum(s.scheduled_pixels for s in strips) >= shape[0] * shape[1]:
        return None
    return RemainingLabGrid(grid, cached_grid, pixels, tuple(strips))


def schedule_lab_grids(shape, config, context, grids, *, tile_pixels=None):
    """Plan only profitable tiles with the original scale, phase and support."""
    height, width = shape[:2]
    if context.cache_stages or height * width < _MIN_SOURCE_PIXELS:
        return None
    halo = _lab_halo(config, context.scale_factor)
    if not halo:
        return None

    starts_x, starts_y, ends_x, ends_y = zip(*(bounds for bounds, _ in grids))
    left = max(0, (min(starts_x) - halo) // _FILTER_ALIGNMENT * _FILTER_ALIGNMENT)
    right = min(width, (max(ends_x) + halo + _FILTER_ALIGNMENT - 1)
                // _FILTER_ALIGNMENT * _FILTER_ALIGNMENT)
    top, bottom = min(starts_y), max(ends_y)
    tile_width = right - left
    # Keep the horizontal SIMD/tail position from the full source. Since the
    # candidate ends on a vector boundary or the real edge, no new scalar
    # tail can reach a requested pixel through the halo. Try a larger band
    # only when smaller bands overlap enough to make a full pass cheaper.
    source_pixels = height * width
    capacities = (tile_pixels,) if tile_pixels is not None else (_TILE_PIXELS, 2 * _TILE_PIXELS)
    for capacity in capacities:
        rows = max(1, capacity // tile_width)
        bands = []
        for start in range(top, bottom, rows):
            end = min(start + rows, bottom)
            bands.append((start, end, max(0, start - halo), min(height, end + halo)))
        scheduled_pixels = tile_width * sum(high - low for _, _, low, high in bands)
        if scheduled_pixels <= source_pixels * 0.85:
            return LabGridSchedule(tuple(grids), source_pixels, scheduled_pixels, left, right, tuple(bands))
    # On 24MP–96MP sensors, if a full-height Fit or zoomed-out viewport exceeds
    # 0.85× even with 8M-pixel bands, still stream fused ~16M-pixel bands so
    # peak working RAM stays ~600 MiB instead of allocating 4+ GiB of full-grid
    # normalized/printed/Lab intermediates.
    if tile_pixels is None and source_pixels >= 16_000_000:
        capacity = shared_tile_capacity()
        rows = max(1, capacity // tile_width)
        bands = []
        for start in range(top, bottom, rows):
            end = min(start + rows, bottom)
            bands.append((start, end, max(0, start - halo), min(height, end + halo)))
        scheduled_pixels = tile_width * sum(high - low for _, _, low, high in bands)
        if scheduled_pixels <= source_pixels * 1.12:
            return LabGridSchedule(tuple(grids), source_pixels, scheduled_pixels, left, right, tuple(bands))
    return None


def sample_lab_grids(image, config, processor, context, grids, *, check=None):
    """Sample the original Lab stage after any full-image CLAHE."""
    schedule = schedule_lab_grids(image.shape, config, context, grids)
    return None if schedule is None else schedule.render(image, processor, context, check=check)

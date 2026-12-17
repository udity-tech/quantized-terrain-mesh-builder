#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 Lars Backhaus (MPSC Dresden / TU Dresden)
# SPDX-License-Identifier: Apache-2.0

"""
build_terrain -- raw city DEM -> Cesium quantized-mesh-1.0 terrain tileset.

Consumes a raw DEM raster (any projected CRS, simple nodata sentinel, the same
raw DEM the conditioning tools ingest) and emits a CesiumJS-consumable terrain
pyramid: gzipped quantized-mesh-1.0 tiles in a global-geodetic TMS quadtree
(EPSG:4326, 2 root tiles, y counted from south) plus a layer.json manifest
with merged availability rectangles.

Output layout::

    layer.json
    <z>/<x>/<y>.terrain.gz

Pipeline:

1. maxzoom is auto-derived from the native DEM resolution (the tile vertex
   spacing must stay >= the raster resolution in both directions at the DEM
   center latitude); a forced maxzoom overrides it.
2. Heights are resampled per tile-row strip directly at the global vertex
   grid positions: each vertex carries the nodata-aware mean of the DEM
   cells overlapping its cell footprint (integral-image footprint average).
   Levels near maxzoom footprint-average a full-resolution source window;
   coarser levels average a source-space decimation pyramid stage, which
   stays exact where GDAL warp kernels would silently miss a DEM far
   smaller than a destination pixel. Nodata holes are filled from a single
   globally filled base surface, so values agree wherever strips meet.
   Strips are aligned to the global vertex grid, so adjacent tiles share
   edge vertices exactly.
3. Each kept tile is a regular 65x65 vertex grid (64x64 quads, 8192 CCW
   triangles). Heights are quantized to [0, 32767] and delta + zig-zag
   encoded; triangle indices are high-water-mark encoded; west/south/east/
   north edge index lists enable the client-side skirts. The u/v buffers,
   the whole index block and the edge lists are identical for every tile and
   precomputed once; per tile only the heights, normals and header vary.
4. Tile header: ECEF center, min/max height, bounding sphere and horizon
   occlusion point (ellipsoid-scaled frame, computed per Cesium's horizon
   occlusion algorithm so that the point is hidden exactly when every
   vertex is hidden; required for CesiumJS horizon-occlusion culling).
5. Optional octvertexnormals extension (id 1): per-vertex normals from the
   DEM gradient in local ENU, rotated into ECEF, oct-encoded with the same
   mapping CesiumJS AttributeCompression.octDecodeInRange expects.
6. Tiles whose valid-data coverage is below min_coverage are omitted; with
   parent_url set, CesiumTerrainProvider fills them from the parent terrain
   layer (layers are probed front to back, first layer marked available
   serves the tile). Without parent_url the pyramid is forced continuous
   (min_coverage = 0) so the quadtree has a root to refine from.

Nodata is the raw DEM sentinel (-9999 or the raster's declared nodata); the
decimated base raster is nodata-filled once and every strip's holes sample
that same global surface (nearest, clipped extrapolation outside the DEM
bbox; strip regions beyond the data window extend the nearest sampled row
or column), so filled heights are identical wherever strips meet.
height_offset shifts orthometric DEM heights into the
ellipsoidal frame the globe consumes (geoid undulation, ~44 m for Dresden).

numba njit kernels (compiled, nogil): zig-zag delta encoding, high-water-mark
index encoding, oct encoding of vertex normals.

Contract (agent.md #5)::

    build_terrain.py --input-dir DIR --output-dir DIR --params '<json>'
                     [--input dem=path] [--output terrain=name]

stdout: progress lines, then exactly one JSON summary line (last).
stderr: diagnostics. Non-zero exit on failure.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from numba import njit
from rasterio.fill import fillnodata
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from rasterio.windows import Window

_A = 6378137.0
_B = 6356752.314245179
_E2 = (_A * _A - _B * _B) / (_A * _A)
_DEG_TO_M = math.pi * _A / 180.0
_QUANT_MAX = 32767
_OCT_VERTEX_NORMALS_ID = 1
_ROOT_TILES_X = 2
_HEADER = struct.Struct("<3d 2f 4d 3d")
_U32 = struct.Struct("<I")
_EXT = struct.Struct("<BI")
_RESAMPLINGS = (
    "nearest", "bilinear", "cubic", "cubicspline", "average",
    "mode", "max", "min", "med", "q1", "q3", "lanczos",
)
_SRC_RATIO_MAX = 32.0
_PYRAMID_BASE_CELLS = 16_000_000


@njit(cache=True, nogil=True)
def _zigzag_delta_encode(values: np.ndarray, out: np.ndarray) -> None:
    prev = np.int32(0)
    for i in range(values.shape[0]):
        d = values[i] - prev
        prev = values[i]
        out[i] = ((d << 1) ^ (d >> 31)) & 0xFFFF


@njit(cache=True, nogil=True)
def _hwm_encode(indices: np.ndarray, out: np.ndarray) -> None:
    highest = 0
    for i in range(indices.shape[0]):
        idx = indices[i]
        out[i] = (highest - idx) & 0xFFFF
        if idx == highest:
            highest += 1


@njit(cache=True, nogil=True)
def _oct_encode(normals: np.ndarray, out: np.ndarray) -> None:
    for i in range(normals.shape[0]):
        x = normals[i, 0]
        y = normals[i, 1]
        z = normals[i, 2]
        inv = 1.0 / (abs(x) + abs(y) + abs(z))
        px = x * inv
        py = y * inv
        if z < 0.0:
            old_x = px
            px = (1.0 - abs(py)) * (1.0 if px >= 0.0 else -1.0)
            py = (1.0 - abs(old_x)) * (1.0 if py >= 0.0 else -1.0)
        out[i, 0] = math.floor(px * 127.5 + 127.5 + 0.5)
        out[i, 1] = math.floor(py * 127.5 + 127.5 + 0.5)


def _geodetic_to_ecef(
    lat_deg: np.ndarray, lon_deg: np.ndarray, h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    n = _A / np.sqrt(1.0 - _E2 * sin_lat * sin_lat)
    x = (n + h) * cos_lat * np.cos(lon)
    y = (n + h) * cos_lat * np.sin(lon)
    z = (n * (1.0 - _E2) + h) * sin_lat
    return x, y, z


def _decimate_mean(
    arr: np.ndarray, nodata: float,
) -> np.ndarray:
    """Halve a raster with nodata-aware 2x2 block means (last block partial)."""
    h, w = arr.shape
    ph, pw = h + (h % 2), w + (w % 2)
    padded = np.full((ph, pw), nodata, dtype=np.float64)
    padded[:h, :w] = arr
    valid = padded != nodata
    data = np.where(valid, padded, 0.0)
    vh = ph // 2
    vw = pw // 2
    v = valid.reshape(vh, 2, vw, 2).sum(axis=(1, 3))
    s = data.reshape(vh, 2, vw, 2).sum(axis=(1, 3))
    out = np.full((vh, vw), nodata, dtype=np.float32)
    has = v > 0
    out[has] = (s[has] / v[has]).astype(np.float32)
    return out[:math.ceil(h / 2), :math.ceil(w / 2)]


def _build_pyramid(
    src: rasterio.io.DatasetReader, nodata: float, resampling: Resampling,
) -> tuple[list[tuple[np.ndarray, Affine]], tuple[np.ndarray, Affine]]:
    """Decimation pyramid in the source CRS plus a fully filled coarse fill
    surface. Stage k of the pyramid has cell 2^k times the base decimated
    cell; coarse tile levels footprint-average from a stage whose cell is
    within a few times the target grid. The fill surface (64 m class) is
    nodata-filled with an unbounded search, so hole filling always succeeds
    and every strip samples the same global surface."""
    f = max(8, math.ceil(math.sqrt(src.width * src.height
                                   / _PYRAMID_BASE_CELLS)))
    w8 = math.ceil(src.width / f)
    h8 = math.ceil(src.height / f)
    base = np.full((h8, w8), nodata, dtype=np.float32)
    reproject(
        source=rasterio.band(src, 1),
        destination=base,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=nodata,
        dst_transform=src.transform * Affine.scale(src.width / w8,
                                                   src.height / h8),
        dst_crs=src.crs,
        dst_nodata=nodata,
        resampling=resampling,
        init_dest_nodata=True,
    )
    base[~np.isfinite(base)] = nodata
    base = fillnodata(base, mask=base != nodata, max_search_distance=256)
    stages = [(base, src.transform
               * Affine.scale(src.width / w8, src.height / h8))]
    arr, _ = stages[0]
    while arr.shape[0] > 1 or arr.shape[1] > 1:
        arr = _decimate_mean(arr, nodata)
        tf = src.transform * Affine.scale(src.width / arr.shape[1],
                                          src.height / arr.shape[0])
        stages.append((arr, tf))

    f2 = max(64, f)
    w2 = math.ceil(src.width / f2)
    h2 = math.ceil(src.height / f2)
    fill = np.full((h2, w2), nodata, dtype=np.float32)
    reproject(
        source=rasterio.band(src, 1),
        destination=fill,
        src_transform=src.transform,
        src_crs=src.crs,
        src_nodata=nodata,
        dst_transform=src.transform * Affine.scale(src.width / w2,
                                                   src.height / h2),
        dst_crs=src.crs,
        dst_nodata=nodata,
        resampling=resampling,
        init_dest_nodata=True,
    )
    fill[~np.isfinite(fill)] = nodata
    fill = fillnodata(fill, mask=fill != nodata,
                      max_search_distance=max(w2, h2))
    return stages, (fill, src.transform * Affine.scale(src.width / w2,
                                                       src.height / h2))


def _pick_stage(
    stages: list[tuple[np.ndarray, Affine]], target_res: float,
) -> tuple[np.ndarray, Affine]:
    base_res = abs(stages[0][1].a)
    k = 0 if target_res <= base_res else round(
        math.log2(target_res / base_res))
    return stages[min(k, len(stages) - 1)]


def _sample_stage(
    stage: np.ndarray, stage_tf: Affine, xs: np.ndarray, ys: np.ndarray,
    nodata: float, extrapolate: bool = False,
) -> np.ndarray:
    """Nearest sample of a pyramid stage at source-CRS points."""
    h, w = stage.shape
    cols = np.floor((xs - stage_tf.c) / stage_tf.a).astype(np.int64)
    rows = np.floor((ys - stage_tf.f) / stage_tf.e).astype(np.int64)
    inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    if extrapolate:
        inside = np.ones(xs.shape, dtype=bool)
    out = np.full(xs.shape, nodata, dtype=np.float32)
    if inside.any():
        out[inside] = stage[
            np.clip(rows, 0, h - 1)[inside],
            np.clip(cols, 0, w - 1)[inside],
        ]
    return out


class _StaticMesh:
    """Tile-grid pieces that are identical for every tile of every level."""

    def __init__(self, ts: int):
        if ts < 3 or ts % 2 == 0:
            raise ValueError(f"tile_size must be an odd integer >= 3, got {ts}")
        self.ts = ts
        self.n_vertices = ts * ts
        n_cells = ts - 1
        q = np.rint(
            np.arange(ts, dtype=np.float64) * _QUANT_MAX / n_cells
        ).astype(np.int32)
        u = np.tile(q, ts)
        v = np.repeat(q, ts)
        self.u_zz = self._zz(u)
        self.v_zz = self._zz(v)

        r = np.arange(ts - 1, dtype=np.int32)
        c = np.arange(ts - 1, dtype=np.int32)
        a = (r[:, None] * ts + c[None, :]).ravel()
        tris = np.empty(((ts - 1) * (ts - 1) * 2 * 3), dtype=np.int32)
        tris[0::6] = a
        tris[1::6] = a + 1
        tris[2::6] = a + ts
        tris[3::6] = a + 1
        tris[4::6] = a + ts + 1
        tris[5::6] = a + ts
        n_tri = (ts - 1) * (ts - 1) * 2
        hwm = np.empty(tris.shape[0], dtype=np.uint16)
        _hwm_encode(tris, hwm)
        self.index_blob = _U32.pack(n_tri) + hwm.tobytes()

        west = np.arange(ts, dtype=np.int32) * ts
        south = np.arange(ts, dtype=np.int32)
        east = west + (ts - 1)
        north = (ts - 1) * ts + south
        parts = []
        for edge in (west, south, east, north):
            parts.append(_U32.pack(ts))
            parts.append(edge.astype(np.uint16).tobytes())
        self.edge_blob = b"".join(parts)

    @staticmethod
    def _zz(values: np.ndarray) -> np.ndarray:
        out = np.empty(values.shape[0], dtype=np.uint16)
        _zigzag_delta_encode(values, out)
        return out


def _auto_maxzoom(res_m: float, lat_deg: float, ts: int) -> int:
    n_cells = ts - 1
    cap_lon = (
        180.0 * _DEG_TO_M * math.cos(math.radians(lat_deg)) / (n_cells * res_m)
    )
    cap_lat = 180.0 * _DEG_TO_M / (n_cells * res_m)
    cap = min(cap_lon, cap_lat)
    return max(0, math.floor(math.log2(cap))) if cap >= 1.0 else 0


def _tile_ranges(bounds: tuple[float, float, float, float], z: int) -> tuple[
    int, int, int, int,
]:
    w, s, e, n = bounds
    tile_w = 180.0 / (1 << z)
    x0 = max(0, math.floor((w + 180.0) / tile_w))
    x1 = min((1 << (z + 1)) - 1, math.floor((e + 180.0) / tile_w))
    y0 = max(0, math.floor((s + 90.0) / tile_w))
    y1 = min((1 << z) - 1, math.floor((n + 90.0) / tile_w))
    return x0, x1, y0, y1


def _footprint_average(
    arr: np.ndarray, tf: Affine, xs: np.ndarray, ys: np.ndarray,
    half_x: np.ndarray, half_y: np.ndarray, nodata: float,
) -> np.ndarray:
    """Value at each point = mean of the raster cells overlapping the point's
    cell footprint (heightmap convention; deterministic for any resolution
    ratio, unlike GDAL warp kernels whose source buckets silently miss rasters
    far smaller than a destination pixel)."""
    h, w = arr.shape
    valid = (arr != nodata) & np.isfinite(arr)
    data = np.where(valid, arr, 0.0).astype(np.float64)
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = data.cumsum(axis=0).cumsum(axis=1)
    iv = np.zeros((h + 1, w + 1), dtype=np.float64)
    iv[1:, 1:] = valid.astype(np.float64).cumsum(axis=0).cumsum(axis=1)
    tx0 = (xs - half_x - tf.c) / tf.a
    tx1 = (xs + half_x - tf.c) / tf.a
    ty0 = (ys - half_y - tf.f) / tf.e
    ty1 = (ys + half_y - tf.f) / tf.e
    c0 = np.clip(np.floor(np.minimum(tx0, tx1)).astype(np.int64), 0, w)
    c1 = np.clip(np.ceil(np.maximum(tx0, tx1)).astype(np.int64), 0, w)
    r0 = np.clip(np.floor(np.minimum(ty0, ty1)).astype(np.int64), 0, h)
    r1 = np.clip(np.ceil(np.maximum(ty0, ty1)).astype(np.int64), 0, h)
    sd = ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]
    sv = iv[r1, c1] - iv[r0, c1] - iv[r1, c0] + iv[r0, c0]
    out = np.full(xs.shape, nodata, dtype=np.float32)
    has = sv > 0
    out[has] = (sd[has] / sv[has]).astype(np.float32)
    return out


def _source_window(
    src: rasterio.io.DatasetReader, sx: np.ndarray, sy: np.ndarray,
    hx: np.ndarray, hy: np.ndarray,
) -> tuple[np.ndarray, Affine] | None:
    """Full-resolution read of the window covering all point footprints."""
    tf = src.transform
    cw0 = math.floor((float((sx - hx).min()) - tf.c) / tf.a)
    cw1 = math.ceil((float((sx + hx).max()) - tf.c) / tf.a)
    rt0 = (float((sy + hy).max()) - tf.f) / tf.e
    rt1 = (float((sy - hy).min()) - tf.f) / tf.e
    rw0 = math.floor(min(rt0, rt1))
    rw1 = math.ceil(max(rt0, rt1))
    cw0, cw1 = max(cw0, 0), min(cw1, src.width)
    rw0, rw1 = max(rw0, 0), min(rw1, src.height)
    if cw1 <= cw0 or rw1 <= rw0:
        return None
    win = Window(cw0, rw0, cw1 - cw0, rw1 - rw0)
    return src.read(1, window=win), src.window_transform(win)

def _enu_to_ecef_normals(
    n_east: np.ndarray, n_north: np.ndarray,
    lat_deg: np.ndarray, lon_deg: np.ndarray,
) -> np.ndarray:
    lat = np.radians(lat_deg)[:, None]
    lon = np.radians(lon_deg)[None, :]
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)
    nx = (-sin_lon * n_east - sin_lat * cos_lon * n_north
          + cos_lat * cos_lon)
    ny = (cos_lon * n_east - sin_lat * sin_lon * n_north
          + cos_lat * sin_lon)
    nz = cos_lat * n_north + sin_lat
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack(
        [nx / norm, ny / norm, nz / norm], axis=-1
    ).reshape(-1, 3)


class _TileEncoder:
    def __init__(
        self, static_mesh: _StaticMesh, out_root: Path,
        with_normals: bool, bounds: tuple[float, float, float, float],
    ):
        self.mesh = static_mesh
        self.out_root = out_root
        self.with_normals = with_normals
        self.bounds = bounds

    def __call__(
        self,
        z: int,
        x: int,
        y: int,
        heights: np.ndarray,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        enu_normals: tuple[np.ndarray, np.ndarray] | None,
    ) -> int:
        ts = self.mesh.ts
        n = self.mesh.n_vertices
        hmin = float(heights.min())
        hmax = float(heights.max())
        if hmax > hmin:
            hq = np.rint(
                (heights - hmin) * (_QUANT_MAX / (hmax - hmin))
            ).astype(np.int32)
            np.clip(hq, 0, _QUANT_MAX, out=hq)
        else:
            hq = np.zeros(n, dtype=np.int32)
        h_zz = np.empty(n, dtype=np.uint16)
        _zigzag_delta_encode(hq.ravel(), h_zz)

        vertex_blob = (
            _U32.pack(n)
            + self.mesh.u_zz.tobytes()
            + self.mesh.v_zz.tobytes()
            + h_zz.tobytes()
        )

        cx, cy, cz = _geodetic_to_ecef(
            np.array([(lat_deg[0] + lat_deg[-1]) * 0.5]),
            np.array([(lon_deg[0] + lon_deg[-1]) * 0.5]),
            np.array([(hmin + hmax) * 0.5]),
        )
        lat_grid = np.broadcast_to(lat_deg[:, None], (ts, ts))
        lon_grid = np.broadcast_to(lon_deg[None, :], (ts, ts))
        vx, vy, vz = _geodetic_to_ecef(lat_grid, lon_grid, heights)
        bsx, bsy, bsz = float(cx[0]), float(cy[0]), float(cz[0])
        radius = float(
            np.sqrt(
                (vx - bsx) ** 2 + (vy - bsy) ** 2 + (vz - bsz) ** 2
            ).max()
        )
        scaled = np.stack(
            [vx / _A, vy / _A, vz / _B], axis=-1
        ).reshape(-1, 3)
        center_scaled = np.array([bsx / _A, bsy / _A, bsz / _B])
        # Only vertices over actual DEM data may drive the horizon point:
        # the grid spans the whole tile rectangle, and far-flung nodata-fill
        # vertices (coarse levels) would push the point to useless extremes.
        in_bounds = (
            (lat_grid >= self.bounds[1] - 0.01)
            & (lat_grid <= self.bounds[3] + 0.01)
            & (lon_grid >= self.bounds[0] - 0.01)
            & (lon_grid <= self.bounds[2] + 0.01)
        ).reshape(-1)
        if in_bounds.any():
            occ = _horizon_occlusion_point(scaled[in_bounds], center_scaled)
        else:
            # Tile grid entirely outside the data bounds: fall back to the
            # scaled data-region center (the convention of the previously
            # deployed DGM tileset).
            ox, oy, oz = _geodetic_to_ecef(
                np.array([(self.bounds[1] + self.bounds[3]) * 0.5]),
                np.array([(self.bounds[0] + self.bounds[2]) * 0.5]),
                np.array([(hmin + hmax) * 0.5]),
            )
            occ = np.array([float(ox[0]) / _A, float(oy[0]) / _A, float(oz[0]) / _B])

        blob = _HEADER.pack(
            bsx, bsy, bsz, hmin, hmax, bsx, bsy, bsz, radius,
            float(occ[0]), float(occ[1]), float(occ[2]),
        )
        blob += vertex_blob + self.mesh.index_blob + self.mesh.edge_blob

        if self.with_normals and enu_normals is not None:
            n_east, n_north = enu_normals
            ecef_normals = _enu_to_ecef_normals(
                n_east, n_north, lat_deg, lon_deg,
            )
            oct_buf = np.empty((n, 2), np.uint8)
            _oct_encode(np.ascontiguousarray(ecef_normals), oct_buf)
            blob += _EXT.pack(_OCT_VERTEX_NORMALS_ID, 2 * n) + oct_buf.tobytes()

        tile_path = self.out_root / str(z) / str(x) / f"{y}.terrain.gz"
        tile_path.parent.mkdir(parents=True, exist_ok=True)
        tile_path.write_bytes(gzip.compress(blob, compresslevel=6, mtime=0))
        return len(blob)


def _merge_runs(rows: dict[int, list[int]]) -> list[list[int]]:
    rects: list[list[int]] = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        start = prev = xs[0]
        for xv in xs[1:]:
            if xv == prev + 1:
                prev = xv
                continue
            rects.append([start, y, prev, y])
            start = prev = xv
        rects.append([start, y, prev, y])
    return rects


def _horizon_occlusion_point(
    scaled: np.ndarray, center_scaled: np.ndarray
) -> np.ndarray:
    """Horizon occlusion point (ECEF), after Cesium's "Computing the horizon
    occlusion point": the point on the bounding-center ray that is hidden
    exactly when every vertex is hidden. CesiumJS horizon-occlusion-culls a
    tile when this point is below the horizon, so it must account for every
    vertex; the previous max-scaled-norm vertex heuristic degenerated to pole
    vertices on tiles whose grid spans far beyond the rendered data (e.g. the
    hemisphere root), making Cesium cull the whole subtree."""
    mag_sq = np.einsum("ij,ij->i", scaled, scaled)
    mag = np.sqrt(mag_sq)
    direction = scaled / mag[:, None]
    mag_sq = np.maximum(mag_sq, 1.0)
    mag = np.maximum(mag, 1.0)
    cos_alpha = direction @ center_scaled
    sin_alpha = np.linalg.norm(np.cross(direction, center_scaled), axis=1)
    cos_beta = 1.0 / mag
    sin_beta = np.sqrt(mag_sq - 1.0) * cos_beta
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 1.0 / (cos_alpha * cos_beta - sin_alpha * sin_beta)
    m = np.where(np.isfinite(m), m, 1.0)
    occ_scaled = center_scaled * float(m.max())
    return np.array(
        [occ_scaled[0] * _A, occ_scaled[1] * _A, occ_scaled[2] * _B]
    )


def _build_layer_json(
    name: str, description: str, attribution: str, version: str,
    bounds: tuple[float, float, float, float], z_min: int, z_max: int,
    availability: list[list[list[int]]], with_normals: bool,
    parent_url: str,
) -> dict:
    layer: dict = {
        "name": name,
        "description": description,
        "attribution": attribution,
        "version": version,
        "format": "quantized-mesh-1.0",
        "schema": "1.0.0",
        "extensions": ["octvertexnormals"] if with_normals else [],
        "projection": "EPSG:4326",
        "scheme": "tms",
        "bounds": list(bounds),
        # availabilityRectangle objects per the quantized-mesh schema
        # (schema/availabilityRectangle.schema.json). CesiumJS reads the
        # range fields as properties (range.startX, ...); the legacy
        # [x0, y0, x1, y1] arrays yield undefined there and silently
        # empty the client-side tile availability (no terrain requests).
        "available": [
            [
                {"startX": r[0], "startY": r[1], "endX": r[2], "endY": r[3]}
                for r in level_ranges
            ]
            for level_ranges in availability
        ],
        "tiles": ["{z}/{x}/{y}.terrain"],
        "minzoom": z_min,
        "maxzoom": z_max,
    }
    if parent_url:
        layer["parentUrl"] = parent_url
    return layer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="build_terrain")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--params", type=str, default="{}")
    parser.add_argument("--input", action="append", default=[],
                        metavar="KEY=VALUE")
    parser.add_argument("--output", action="append", default=[],
                        metavar="KEY=VALUE")
    return parser.parse_args()


def parse_kv_pairs(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected KEY=VALUE, got {pair!r}")
        key, _, value = pair.partition("=")
        out[key] = value
    return out


def _resolve_input(value: str, input_dir: Path) -> str:
    p = Path(value)
    if not p.is_absolute():
        p = input_dir / p
    if not p.is_file():
        raise FileNotFoundError(f"input not found: {p}")
    return str(p.resolve())


def main() -> int:
    started = time.perf_counter()
    ns = parse_args()
    params = json.loads(ns.params)
    input_dir = ns.input_dir.resolve()

    inputs = dict(params.get("inputs") or {})
    inputs.update(parse_kv_pairs(ns.input))
    outputs = parse_kv_pairs(ns.output)

    dem_value = inputs.get("dem")
    if not dem_value:
        raise ValueError("input 'dem' is required")
    dem_path = Path(_resolve_input(dem_value, input_dir))

    ts = int(params.get("tile_size", 65))
    resampling_name = params.get("resampling", "average")
    if resampling_name not in _RESAMPLINGS:
        raise ValueError(
            f"resampling must be one of {_RESAMPLINGS}, got {resampling_name!r}"
        )
    resampling = Resampling[resampling_name]
    height_offset = float(params.get("height_offset", 0.0))
    min_coverage = float(params.get("min_coverage", 0.05))
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be within [0, 1]")
    parent_url = str(params.get("parent_url", ""))
    if not parent_url and min_coverage > 0.0:
        min_coverage = 0.0
        print(
            "WARN: no parent_url, forcing min_coverage=0.0 for a continuous "
            "pyramid", file=sys.stderr,
        )
    with_normals = bool(params.get("octvertexnormals", True))
    maxzoom_param = params.get("maxzoom")

    out_root = (ns.output_dir / outputs.get("terrain", "terrain")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    with rasterio.open(dem_path) as src:
        if src.crs is None:
            raise ValueError(f"DEM has no CRS: {dem_path}")
        src_transform = src.transform
        src_crs = src.crs
        nodata_param = params.get("nodata")
        nodata = float(
            nodata_param if nodata_param is not None
            else (src.nodata if src.nodata is not None else -9999.0)
        )
        res_x, res_y = (abs(src_transform.a), abs(src_transform.e))
        res_m = max(res_x, res_y)
        if src_crs.is_geographic:
            res_m *= _DEG_TO_M
        bounds = transform_bounds(src_crs, "EPSG:4326", *src.bounds,
                                  densify_pts=21)
        center_lat = (bounds[1] + bounds[3]) * 0.5
        z_max = _auto_maxzoom(res_m, center_lat, ts)
        if maxzoom_param is not None:
            forced = int(maxzoom_param)
            if forced > z_max + 1:
                print(
                    f"WARN: forced maxzoom {forced} oversamples the native "
                    f"DEM resolution (auto: {z_max})", file=sys.stderr,
                )
            z_max = forced
        if z_max <= 0:
            raise ValueError(
                f"DEM resolution {res_m} m is too coarse for tiling"
            )

        static_mesh = _StaticMesh(ts)
        encoder = _TileEncoder(static_mesh, out_root, with_normals, bounds)
        workers = min(8, os.cpu_count() or 4)
        n_cells = ts - 1
        cell0_m = (
            180.0 * _DEG_TO_M * math.cos(math.radians(center_lat)) / n_cells
        )
        z_switch = 0
        if cell0_m > _SRC_RATIO_MAX * res_m:
            z_switch = min(
                z_max + 1,
                math.ceil(math.log2(cell0_m / (_SRC_RATIO_MAX * res_m))),
            )
        if z_switch > 0:
            pyramid, fill_surface = _build_pyramid(src, nodata, resampling)
        else:
            pyramid = []
            fill_surface = (np.full((1, 1), nodata, np.float32),
                            Affine(res_m, 0, 0, 0, -res_m, 0))
        availability: list[list[list[int]]] = [[] for _ in range(z_max + 1)]
        kept_rows: dict[int, dict[int, list[int]]] = {}
        total_tiles = 0
        total_uncompressed = 0

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for z in range(z_max, -1, -1):
                x0, x1, y0, y1 = _tile_ranges(bounds, z)
                if x1 < x0 or y1 < y0:
                    continue
                tile_w = 180.0 / (1 << z)
                cell = tile_w / n_cells
                level_tiles = 0
                for y in range(y0, y1 + 1):
                    width = (x1 - x0 + 1) * n_cells + 1
                    x_origin = -180.0 + x0 * n_cells * cell
                    lon_v = x_origin + np.arange(width) * cell
                    lat_v = (-90.0 + y * n_cells * cell) \
                        + np.arange(ts) * cell
                    cmask = (lon_v >= bounds[0] - cell) \
                        & (lon_v <= bounds[2] + cell)
                    rmask = (lat_v >= bounds[1] - cell) \
                        & (lat_v <= bounds[3] + cell)
                    strip = np.full((ts, width), nodata, dtype=np.float32)
                    if cmask.any() and rmask.any():
                        c0 = int(np.argmax(cmask))
                        c1 = width - int(np.argmax(cmask[::-1]))
                        r0 = int(np.argmax(rmask))
                        r1 = ts - int(np.argmax(rmask[::-1]))
                        lon_g, lat_g = np.meshgrid(lon_v[c0:c1], lat_v[r0:r1])
                        sx, sy = transform(
                            "EPSG:4326", src_crs,
                            lon_g.ravel(), lat_g.ravel(),
                        )
                        sx = np.asarray(sx)
                        sy = np.asarray(sy)
                        cos_lat = np.cos(np.radians(lat_g.ravel()))
                        if src_crs.is_geographic:
                            hx = cell * cos_lat / 2.0
                            hy = np.full(sy.shape, cell / 2.0)
                        else:
                            hx = cell * _DEG_TO_M * cos_lat / 2.0
                            hy = np.full(sy.shape, cell * _DEG_TO_M / 2.0)
                        if z >= z_switch:
                            win = _source_window(src, sx, sy, hx, hy)
                        else:
                            target = (
                                cell * _DEG_TO_M
                                * math.cos(math.radians(center_lat)) / 2.0
                            )
                            if src_crs.is_geographic:
                                target /= _DEG_TO_M
                            win = _pick_stage(pyramid, target)
                        if win is not None:
                            arr_w, tf_w = win
                            strip[r0:r1, c0:c1] = _footprint_average(
                                arr_w, tf_w, sx, sy, hx, hy, nodata,
                            ).reshape(r1 - r0, c1 - c0)
                    valid = strip != nodata
                    if not valid.any():
                        continue
                    sub = strip[r0:r1, c0:c1]
                    holes = sub == nodata
                    if holes.any():
                        base_arr, base_tf = pyramid[0]
                        sub[holes] = _sample_stage(
                            base_arr, base_tf, sx[holes.ravel()],
                            sy[holes.ravel()], nodata, extrapolate=True,
                        )
                        holes = sub == nodata
                    if holes.any():
                        fill_arr, fill_tf = fill_surface
                        sub[holes] = _sample_stage(
                            fill_arr, fill_tf, sx[holes.ravel()],
                            sy[holes.ravel()], nodata, extrapolate=True,
                        )
                    strip[r0:r1, c0:c1] = sub
                    if r0 > 0:
                        strip[:r0] = strip[r0]
                    if r1 < ts:
                        strip[r1:] = strip[r1 - 1]
                    if c0 > 0:
                        strip[:, :c0] = strip[:, c0][:, None]
                    if c1 < width:
                        strip[:, c1:] = strip[:, c1 - 1][:, None]
                    strip = strip.astype(np.float64) + height_offset
                    g_rows, g_cols = np.gradient(strip, cell, cell)
                    dh_dx = g_cols / (
                        np.maximum(
                            np.cos(np.radians(lat_v)), 1e-3
                        )[:, None] * _DEG_TO_M
                    )
                    dh_dy = g_rows / _DEG_TO_M
                    futures = []
                    for x in range(x0, x1 + 1):
                        c0 = (x - x0) * n_cells
                        tile_valid = valid[:, c0:c0 + ts]
                        coverage = float(tile_valid.mean())
                        if coverage <= 0.0 or coverage < min_coverage:
                            continue
                        heights = strip[:, c0:c0 + ts].copy()
                        bad = heights == nodata
                        if bad.all():
                            continue
                        if bad.any():
                            print(
                                f"WARN tile {z}/{x}/{y}: "
                                f"{int(bad.sum())} unfilled nodata vertices "
                                "clamped to the tile mean", file=sys.stderr,
                            )
                            heights[bad] = float(heights[~bad].mean())
                        enu = None
                        if with_normals:
                            enu = (
                                np.ascontiguousarray(
                                    -dh_dx[:, c0:c0 + ts]),
                                np.ascontiguousarray(
                                    -dh_dy[:, c0:c0 + ts]),
                            )
                        futures.append(ex.submit(
                            encoder, z, x, y, heights, lat_v,
                            np.ascontiguousarray(lon_v[c0:c0 + ts]), enu,
                        ))
                        kept_rows.setdefault(z, {}).setdefault(y, []).append(x)
                    for fut in futures:
                        total_uncompressed += fut.result()
                    level_tiles += len(futures)
                total_tiles += level_tiles
                rows = kept_rows.get(z, {})
                print(f"level {z}: {level_tiles} tiles")
        if not kept_rows:
            raise ValueError(
                f"no tiles produced from {dem_path.name} "
                f"(bounds {bounds}, nodata {nodata})"
            )
        z_min = min(kept_rows)

    for z, rows in kept_rows.items():
        availability[z] = _merge_runs(rows)

    layer = _build_layer_json(
        name=str(params.get("name", "Terrain")),
        description=str(params.get("description", "")),
        attribution=str(params.get("attribution", "")),
        version=str(params.get("version", "1.0.0")),
        bounds=bounds,
        z_min=z_min,
        z_max=z_max,
        availability=availability,
        with_normals=with_normals,
        parent_url=parent_url,
    )
    (out_root / "layer.json").write_text(
        json.dumps(layer, indent=2), encoding="ascii"
    )

    print(json.dumps({
        "tool": "build_terrain",
        "output_dir": str(out_root),
        "dem": dem_path.name,
        "levels": {"min": z_min, "max": z_max},
        "tiles": total_tiles,
        "bytes_uncompressed": total_uncompressed,
        "bounds_4326": [round(v, 9) for v in bounds],
        "height_offset": height_offset,
        "parent_url": parent_url,
        "seconds": round(time.perf_counter() - started, 3),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Quantized-Mesh Terrain Builder

**Fast, standalone Python builder for Cesium `quantized-mesh-1.0` terrain tilesets from GeoTIFF DEMs.**

Converts any projected municipal Digital Elevation Model (GeoTIFF) into a ready-to-serve CesiumJS / VC Map quantized-mesh-1.0 tileset (`layer.json` + gzipped `.terrain.gz` pyramid) with accurate WGS84 ellipsoidal heights, oct-encoded vertex normals, and Cesium-compliant horizon occlusion points.

Released under the **Apache License 2.0**.

## Features

- Consumes any projected GeoTIFF DEM (automatically reprojects to EPSG:4326 TMS grid).
- Generates `layer.json` with proper `availabilityRectangle` objects (`startX`, `startY`, `endX`, `endY`).
- Writes pre-compressed `<y>.terrain.gz` tiles ready for zero-overhead `nginx` `gzip_static` serving.
- Computes exact Cesium horizon occlusion points over in-bounds vertices (prevents coarse-tile horizon culling in CesiumJS).
- Optional Numba-accelerated meshing and configurable zoom levels / geometric error.

## Installation

```bash
conda env create -f environment.yml
conda activate quantized-terrain-mesh-builder
```

## Usage

```bash
python build_terrain.py \
    --input-dir /path/to/dem_folder \
    --output-dir /path/to/terrain_tileset \
    --input dem=dem_1m.tif \
    --params '{"max_zoom": 15, "min_zoom": 0}'
```

Inspect all supported parameters in [tool.json](tool.json) or via `python build_terrain.py --help`.

## Serving with nginx

Tiles are stored on disk as gzip-compressed `<z>/<x>/<y>.terrain.gz` while CesiumJS requests `<z>/<x>/<y>.terrain`. Enable `gzip_static` in nginx:

```nginx
location /terrain/ {
    alias /srv/data/terrain_tileset/;
    gzip_static always;
    gunzip on;
    default_type application/vnd.quantized-mesh;
    add_header Access-Control-Allow-Origin *;
}
```

## Loading in CesiumJS

```javascript
const terrainProvider = await Cesium.CesiumTerrainProvider.fromUrl(
  "https://example.org/terrain/",
  { requestVertexNormals: true }
);
viewer.terrainProvider = terrainProvider;
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

"""Load NYC TLC taxi zones into Neon (geo.dim_taxi_zone) and, optionally, the lake.

Sources: the zone lookup CSV (265 ids incl. 264 'Unknown' and 265 'Outside of NYC') and the
zone shapefile (263 polygons in EPSG:2263, a few ids split over several rows).

    python -m data_ingestion.taxi_zone_loader            # Neon only
    python -m data_ingestion.taxi_zone_loader --lake     # also write silver/taxi_zones to the lake
"""
from __future__ import annotations

import argparse
import pathlib
import zipfile

import geopandas as gpd
import pandas as pd

from common import neon
from common.config import ROOT, load_config
from data_ingestion.http import download

NYC_STATE_PLANE = "EPSG:2263"  # TLC shapefile CRS (feet); centroids are computed here, not in lat/lon
WGS84 = "EPSG:4326"


def ensure_files() -> tuple[pathlib.Path, pathlib.Path]:
    cfg = load_config("data_sources")["taxi_zones"]
    local = ROOT / cfg["local_dir"]
    csv = download(cfg["lookup_url"], local / "taxi_zone_lookup.csv")
    shapes = download(cfg["shapes_url"], local / "taxi_zones.zip")
    return csv, shapes


def _shapefile_in_zip(zip_path: pathlib.Path) -> str:
    """GDAL path to the .shp inside the archive (the TLC zip nests it in a folder)."""
    with zipfile.ZipFile(zip_path) as z:
        shp = next(n for n in z.namelist() if n.lower().endswith(".shp"))
    return f"/vsizip/{zip_path.resolve().as_posix()}/{shp}"


def build_zones(csv_path: pathlib.Path, shapes_path: pathlib.Path) -> gpd.GeoDataFrame:
    airports = set(load_config("data_sources")["taxi_zones"]["airport_zone_ids"])
    lookup = pd.read_csv(csv_path).rename(
        columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone_name", "service_zone": "service_zone"}
    )
    lookup["is_airport"] = lookup["zone_id"].isin(airports)

    shapes = gpd.read_file(_shapefile_in_zip(shapes_path))
    if shapes.crs is None:
        shapes = shapes.set_crs(NYC_STATE_PLANE)
    # Some LocationIDs span several polygons/rows (e.g. islands): merge them into one MultiPolygon.
    shapes = shapes.rename(columns={"LocationID": "zone_id"})[["zone_id", "geometry"]]
    shapes = shapes.dissolve(by="zone_id", as_index=False)

    centroids = shapes.geometry.centroid.to_crs(WGS84)
    shapes = shapes.to_crs(WGS84)
    shapes["centroid_lat"] = centroids.y.round(6)
    shapes["centroid_lon"] = centroids.x.round(6)

    zones = lookup.merge(shapes, on="zone_id", how="left")
    zones = gpd.GeoDataFrame(zones, geometry="geometry", crs=WGS84)
    if zones["zone_id"].duplicated().any():
        raise ValueError("duplicate zone_id after merge")
    return zones.sort_values("zone_id").reset_index(drop=True)


def load_neon(zones: gpd.GeoDataFrame) -> None:
    rows = [
        (
            int(z.zone_id), z.borough, z.zone_name, z.service_zone, bool(z.is_airport),
            None if pd.isna(z.centroid_lat) else float(z.centroid_lat),
            None if pd.isna(z.centroid_lon) else float(z.centroid_lon),
            None if z.geometry is None else z.geometry.wkt,
        )
        for z in zones.itertuples()
    ]
    with neon.connect() as conn, conn.cursor() as cur:  # one transaction: readers never see a half-loaded table
        cur.execute("DELETE FROM geo.dim_taxi_zone")
        cur.executemany(
            """INSERT INTO geo.dim_taxi_zone
               (zone_id, borough, zone_name, service_zone, is_airport, centroid_lat, centroid_lon, geom)
               VALUES (%s, %s, %s, %s, %s, %s, %s, ST_Multi(ST_GeomFromText(%s, 4326)))""",
            rows,
        )
    print(f"neon      loaded {len(rows)} zones into geo.dim_taxi_zone "
          f"({int(zones.geometry.notna().sum())} with geometry)")


def write_lake(zones: gpd.GeoDataFrame, csv_path: pathlib.Path, shapes_path: pathlib.Path) -> None:
    from common import lake

    lake.upload_file(csv_path, "bronze/taxi_zones/taxi_zone_lookup.csv")
    lake.upload_file(shapes_path, "bronze/taxi_zones/taxi_zones.zip")
    table = pd.DataFrame(zones.drop(columns="geometry"))
    table["geometry_wkt"] = zones.geometry.apply(lambda g: None if g is None else g.wkt)
    lake.put_parquet(table, "silver/taxi_zones/taxi_zones.parquet")
    print(f"lake      wrote silver/taxi_zones/taxi_zones.parquet ({len(table)} rows)")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m data_ingestion.taxi_zone_loader")
    p.add_argument("--lake", action="store_true", help="also write Bronze/Silver copies to the lake")
    args = p.parse_args()
    csv_path, shapes_path = ensure_files()
    zones = build_zones(csv_path, shapes_path)
    load_neon(zones)
    if args.lake:
        write_lake(zones, csv_path, shapes_path)


if __name__ == "__main__":
    main()

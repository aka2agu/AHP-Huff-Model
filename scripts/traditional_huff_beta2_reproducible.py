#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproducible conventional Huff model, EPSG:2451, Tokyo metro 2020 500m meshes.

Inputs:
  mesh_500m_huff_2451.gpkg (meshes, KEY_CODE, joined 2020 population)
  facilities_3points_huff_2451_v2.gpkg (points, facility names)

Outputs in --output-dir:
  traditional_huff_beta2_mesh.gpkg: QGIS-ready mesh and per-facility results
  traditional_huff_beta2_mesh.csv: mesh results (UTF-8 BOM)
  traditional_huff_beta2_summary.csv: facility summary
  traditional_huff_beta2_validation.json: QA facts and definitions

Install requirements (in a Python environment): pip install geopandas numpy pyogrio shapely
Usage:
  python traditional_huff_beta2_reproducible.py \
    --mesh mesh_500m_huff_2451.gpkg \
    --facilities facilities_3points_huff_2451_v2.gpkg \
    --output-dir . --beta 2.0
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np

POP_COL = 'population_2020_500m_1to3ken_qgis_POPULATION_2020'
FACILITY_ORDER = [
    ('ららぽーと横浜', 93000, 'yokohama'),
    ('東京ミッドタウン', 21200, 'midtown'),
    ('イクスピアリ', 28000, 'ikspiari'),
]
TARGET_CRS = 'EPSG:2451'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(args):
    in_mesh = Path(args.mesh).expanduser().resolve()
    in_fac = Path(args.facilities).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.beta <= 0:
        raise ValueError('Distance exponent beta must be positive.')
    for src in (in_mesh, in_fac):
        if not src.is_file():
            raise FileNotFoundError(src)

    mesh = gpd.read_file(in_mesh)
    fac = gpd.read_file(in_fac)
    if str(mesh.crs).upper() != TARGET_CRS or str(fac.crs).upper() != TARGET_CRS:
        raise ValueError('Expected both inputs in EPSG:2451. Reproject before computing distances.')
    if POP_COL not in mesh.columns or 'KEY_CODE' not in mesh.columns:
        raise ValueError('Missing mesh KEY_CODE or 2020 population column.')
    if '施設名' not in fac.columns:
        raise ValueError('Missing 施設名 in facility layer.')
    if len(mesh) == 0 or len(fac) != 3:
        raise ValueError('Expected non-empty mesh and exactly 3 facility points.')
    if (mesh.geometry.isna().any() or mesh.geometry.is_empty.any() or
        not mesh.geometry.is_valid.all()):
        raise ValueError('Missing/empty/invalid mesh polygons.')
    if (fac.geometry.isna().any() or fac.geometry.is_empty.any() or
        not fac.geometry.is_valid.all()):
        raise ValueError('Missing/empty/invalid facility points.')
    if not fac.geometry.geom_type.eq('Point').all():
        raise ValueError('Facility geoms must be points.')
    if not mesh.geometry.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise ValueError('Mesh geoms must be polygons.')
    keys = mesh['KEY_CODE'].astype(str)
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError('Missing or duplicate mesh keys.')
    pop_series = mesh[POP_COL]
    if pop_series.isna().any():
        raise ValueError('Missing population data; resolve NULLs separately from true zero.')
    population = pop_series.to_numpy(dtype=np.float64)
    if not np.isfinite(population).all() or (population < 0).any():
        raise ValueError('Population must be finite non-negative numbers.')

    # Protect against unknown or duplicate facility names and ambiguous ordering.
    names = list(fac['施設名'].astype(str))
    expected_names = [name for name, _area, _short in FACILITY_ORDER]
    if len(set(names)) != 3 or set(names) != set(expected_names):
        raise ValueError(f'Unexpected facility names {names!r}. Expected {expected_names!r}.')
    fac = fac.set_index('施設名').loc[expected_names].reset_index()
    area = np.array([area for _name, area, _short in FACILITY_ORDER], dtype=np.float64)

    # Distance in metres from projected polygon centroid to point; divide by 1000 for km.
    centres = mesh.geometry.centroid
    mesh_xy = np.column_stack((centres.x.to_numpy(), centres.y.to_numpy()))
    fac_xy = np.column_stack((fac.geometry.x.to_numpy(), fac.geometry.y.to_numpy()))
    distance_km = np.linalg.norm(mesh_xy[:, None, :] - fac_xy[None, :, :], axis=2) / 1000.0
    if not np.isfinite(distance_km).all():
        raise ValueError('Non-finite distance found.')
    if (distance_km <= 0).any():
        raise ValueError('A distance is 0: decide and document distance floor before continuing.')

    utility = area[None, :] / np.power(distance_km, args.beta)
    denom = utility.sum(axis=1, keepdims=True)
    probability = utility / denom
    potential = population[:, None] * probability
    if not np.isfinite(probability).all():
        raise AssertionError('Probability not finite.')
    max_prob_error = float(np.max(np.abs(probability.sum(axis=1) - 1)))
    assert max_prob_error < 1e-12, max_prob_error
    mass_error = float(abs(np.sum(potential) - np.sum(population)))
    assert mass_error < 1e-6, mass_error
    dominant = np.argmax(probability, axis=1)
    n = len(mesh)

    result = mesh[['KEY_CODE', POP_COL, 'geometry']].copy()
    result.rename(columns={POP_COL: 'pop2020'}, inplace=True)
    result['centroid_x_m'] = mesh_xy[:, 0]
    result['centroid_y_m'] = mesh_xy[:, 1]
    result['dominant'] = [expected_names[i] for i in dominant]
    result['dominant_code'] = dominant + 1
    result['beta'] = float(args.beta)
    for j, (_name, _area, short) in enumerate(FACILITY_ORDER):
        result[f'd_{short}_km'] = distance_km[:, j]
        result[f'p_{short}'] = probability[:, j]
        result[f'pot_{short}'] = potential[:, j]

    suffix = ('%g' % args.beta).replace('.', 'p')  # beta=2.0 -> '2'
    gpkg_path = out_dir / f'traditional_huff_beta{suffix}_mesh.gpkg'
    csv_path = out_dir / f'traditional_huff_beta{suffix}_mesh.csv'
    summary_path = out_dir / f'traditional_huff_beta{suffix}_summary.csv'
    validation_path = out_dir / f'traditional_huff_beta{suffix}_validation.json'
    if gpkg_path.exists():
        gpkg_path.unlink()
    result.to_file(gpkg_path, driver='GPKG', layer='traditional_huff_beta2_mesh', engine='pyogrio', index=False)
    # Include all columns except geometry; preserve raw double precision in CSV.
    result.drop(columns='geometry').to_csv(csv_path, index=False, encoding='utf-8-sig', float_format='%.12g')

    summary = []
    for j, (name, area_val, short) in enumerate(FACILITY_ORDER):
        total_potential = float(potential[:, j].sum())
        summary.append({
            'facility': name,
            'facility_code': short,
            'store_area_m2': int(area_val),
            'beta': args.beta,
            'potential_population': total_potential,
            'potential_share': total_potential / float(population.sum()),
            'dominant_mesh_count': int((dominant == j).sum()),
            'dominant_mesh_population': int(population[dominant == j].sum()),
            'min_distance_km': float(distance_km[:, j].min()),
            'max_distance_km': float(distance_km[:, j].max()),
        })
    with open(summary_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    first = {
        'KEY_CODE': str(result['KEY_CODE'].iloc[0]),
        'population_2020': int(population[0]),
        'distances_km': dict(zip([s for _n, _a, s in FACILITY_ORDER], map(float, distance_km[0]))),
        'utility': dict(zip([s for _n, _a, s in FACILITY_ORDER], map(float, utility[0]))),
        'probabilities': dict(zip([s for _n, _a, s in FACILITY_ORDER], map(float, probability[0]))),
        'potential': dict(zip([s for _n, _a, s in FACILITY_ORDER], map(float, potential[0]))),
    }
    geographic_points = fac.to_crs('EPSG:4612')
    info = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': 'Huff, 3 alternative conditional choice, area elasticity=1',
        'beta': args.beta,
        'distance': 'Euclidean in EPSG:2451, mesh polygon centroid to facility point, kilometres',
        'distance_floor_km': None,
        'scope': 'Population-bearing 500m mesh polygons supplied by user; no additional competitors',
        'inputs': {
            'mesh_file': in_mesh.name, 'mesh_sha256': sha256(in_mesh),
            'facilities_file': in_fac.name, 'facilities_sha256': sha256(in_fac),
            'crs': TARGET_CRS,
        },
        'validation': {
            'mesh_count': n,
            'facility_count': len(fac),
            'population_sum': int(population.sum()),
            'null_population_count': int(pop_series.isna().sum()),
            'zero_population_count': int((population == 0).sum()),
            'duplicate_mesh_key_count': int(keys.duplicated().sum()),
            'invalid_mesh_geometry_count': int((~mesh.geometry.is_valid).sum()),
            'min_distance_all_km': float(distance_km.min()),
            'min_mesh_probability_sum': float(probability.sum(axis=1).min()),
            'max_mesh_probability_sum': float(probability.sum(axis=1).max()),
            'max_mesh_probability_sum_abs_error': max_prob_error,
            'mass_balance_abs_error_people': mass_error,
            'dominant_mesh_count_sum': int(sum(row['dominant_mesh_count'] for row in summary)),
        },
        'facilities': [
            {'name': name, 'area_m2': a,
             'point_easting_m': float(fac.geometry.iloc[j].x),
             'point_northing_m': float(fac.geometry.iloc[j].y),
             'point_lat_jgd2000': float(geographic_points.geometry.iloc[j].y),
             'point_lon_jgd2000': float(geographic_points.geometry.iloc[j].x)}
            for j, (name, a, _code) in enumerate(FACILITY_ORDER)
        ],
        'summary': summary,
        'first_input_mesh_example': first,
        'outputs': [gpkg_path.name, csv_path.name, summary_path.name, validation_path.name],
    }
    with open(validation_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps({'validation':info['validation'], 'summary':summary,'first':first}, ensure_ascii=False, indent=2))
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', default='mesh_500m_huff_2451.gpkg')
    parser.add_argument('--facilities', default='facilities_3points_huff_2451_v2.gpkg')
    parser.add_argument('--output-dir', default='.')
    parser.add_argument('--beta', type=float, default=2.0)
    build(parser.parse_args())

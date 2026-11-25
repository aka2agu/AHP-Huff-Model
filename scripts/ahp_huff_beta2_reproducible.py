#!/usr/bin/env python3
"""Reproduce AHP-Huff and compare with the existing traditional Huff result.

Example:
 python ahp_huff_beta2_reproducible.py \
  --mesh mesh_500m_huff_2451.gpkg \
  --facilities facilities_3points_huff_2451_v2.gpkg \
  --traditional traditional_huff_beta2_mesh.gpkg --out .

Geometry: EPSG:2451 / straight-line distance (km), polygons' geometric centroids.
Distance exponent beta=2.0 in BOTH models, no distance floor.
Facilities: shopping area, Shannon diversity, and surrounding attraction scores.
AHP eigenvector weights from 3x3 pairwise comparison (author judgments).
"""
import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

FACILITIES = ['ららぽーと横浜', '東京ミッドタウン', 'イクスピアリ']
SHORT = ['yokohama', 'midtown', 'ikspiari']
AREAS = np.array([93000.0, 21200.0, 28000.0])
SHANNON = np.array([0.8264433795062615, 0.830954153080074, 0.8363380126956492])
SURROUNDING = np.array([1/6, 4/6, 6/6], dtype=float)
PAIRWISE = np.array([[1.0, 1/3, 1/3], [3, 1, 1/2], [3, 2, 1.0]], dtype=float)
POP_COL = 'population_2020_500m_1to3ken_qgis_POPULATION_2020'
BETA = 2.0
CRS = 'EPSG:2451'


def hash_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main(args):
    mesh_src = Path(args.mesh).resolve()
    points_src = Path(args.facilities).resolve()
    original_src = Path(args.traditional).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh = gpd.read_file(mesh_src)
    points = gpd.read_file(points_src)
    traditional = gpd.read_file(original_src)
    for layer, tag in [(mesh,'mesh'), (points,'facilities'), (traditional,'traditional')]:
        assert str(layer.crs).upper() == CRS, (tag, layer.crs)
        assert layer.geometry.notna().all() and not layer.geometry.is_empty.any(), tag
    assert len(mesh) == len(traditional) == 36593
    assert len(points) == 3
    assert mesh.geometry.is_valid.all()
    assert mesh['KEY_CODE'].is_unique and traditional['KEY_CODE'].is_unique
    assert POP_COL in mesh.columns
    assert mesh[POP_COL].notna().all()
    assert '施設名' in points.columns
    assert set(points['施設名']) == set(FACILITIES)
    assert np.isfinite(mesh[POP_COL]).all() and (mesh[POP_COL] >= 0).all()
    assert points.geometry.geom_type.eq('Point').all()

    # Reorder by named facilities, never by an incidental file row order.
    points = points.set_index('施設名').loc[FACILITIES].reset_index()
    xy = np.column_stack([mesh.geometry.centroid.x, mesh.geometry.centroid.y])
    xy_fac = np.column_stack([points.geometry.x, points.geometry.y])
    d_km = np.linalg.norm(xy[:,None,:] - xy_fac[None,:,:], axis=2)/1000
    assert (d_km > 0).all() and np.isfinite(d_km).all()
    pop = mesh[POP_COL].to_numpy(dtype=float)

    eigvals, eigvecs = np.linalg.eig(PAIRWISE)
    ix = np.argmax(eigvals.real)
    eigmax = float(eigvals[ix].real)
    w = eigvecs[:,ix].real
    if w.sum() < 0:
        w = -w
    w /= w.sum()
    ci = (eigmax-3)/(3-1)
    cr = ci/0.58
    assert cr < .1
    norm_area = AREAS / AREAS.max()
    z = np.column_stack([norm_area, SHANNON, SURROUNDING])
    score = z @ w
    assert (score > 0).all()

    # Both models use exactly the same distances, beta, and population.
    utility_new = score[None,:] / (d_km**BETA)
    p_new = utility_new / utility_new.sum(axis=1,keepdims=True)
    e_new = pop[:,None] * p_new
    utility_old = AREAS[None,:] / (d_km**BETA)
    p_old = utility_old / utility_old.sum(axis=1,keepdims=True)
    e_old = pop[:,None] * p_old
    dominant_old = np.argmax(p_old, axis=1)
    dominant_new = np.argmax(p_new, axis=1)
    changed = dominant_old != dominant_new
    # Source output matching check: alignment by KEY_CODE (not row order).
    old = traditional.set_index('KEY_CODE').loc[mesh['KEY_CODE'].to_numpy()].reset_index()
    assert np.array_equal(old['KEY_CODE'].to_numpy(), mesh['KEY_CODE'].to_numpy())
    assert np.array_equal(old['pop2020'].to_numpy(), pop)
    assert np.max(np.abs(np.column_stack([old[f'd_{s}_km'] for s in SHORT]) - d_km)) < 1e-8
    assert np.max(np.abs(np.column_stack([old[f'p_{s}'] for s in SHORT]) - p_old)) < 1e-12
    assert np.array_equal(old['dominant_code'].to_numpy(), dominant_old+1)
    assert np.max(np.abs(p_new.sum(axis=1) - 1)) < 1e-12
    assert abs(e_new.sum() - pop.sum()) < 1e-6
    assert abs(e_old.sum() - pop.sum()) < 1e-6
    assert int(changed.sum()) + int((~changed).sum()) == len(pop)

    result = mesh[['KEY_CODE','geometry']].copy()
    result['pop2020'] = pop.astype('int64')
    result['centroid_x_m'] = xy[:,0]
    result['centroid_y_m'] = xy[:,1]
    result['beta'] = BETA
    result['dominant'] = np.array(FACILITIES)[dominant_new]
    result['dominant_code'] = dominant_new+1
    result['dominant_traditional'] = np.array(FACILITIES)[dominant_old]
    result['dominant_trad_code'] = dominant_old+1
    result['dominant_changed'] = changed.astype('int64')
    for j, sh in enumerate(SHORT):
        result[f'd_{sh}_km'] = d_km[:,j]
        result[f'p_{sh}'] = p_new[:,j]
        result[f'pot_{sh}'] = e_new[:,j]
        result[f'p_old_{sh}'] = p_old[:,j]
        result[f'delta_p_{sh}'] = p_new[:,j] - p_old[:,j]
        result[f'delta_pp_{sh}'] = 100*(p_new[:,j]-p_old[:,j])
    gpkg = out/'ahp_huff_beta2_mesh.gpkg'
    csv = out/'ahp_huff_beta2_mesh.csv'
    if gpkg.exists():
        gpkg.unlink()
    result.to_file(gpkg,driver='GPKG',layer='ahp_huff_beta2_mesh',index=False,engine='pyogrio')
    result.drop(columns='geometry').to_csv(csv,index=False,encoding='utf-8-sig',float_format='%.12g')

    total = float(pop.sum())
    comparison = []
    for j,(name,sh) in enumerate(zip(FACILITIES,SHORT)):
        old_e, new_e = float(e_old[:,j].sum()), float(e_new[:,j].sum())
        comparison.append(dict(
            facility=name, short=sh, area_m2=int(AREAS[j]),
            size_norm=float(norm_area[j]), shannon=float(SHANNON[j]), surrounding=float(SURROUNDING[j]),
            ahp_score=float(score[j]),
            traditional_potential=old_e, ahp_potential=new_e,
            change_people=new_e-old_e,
            traditional_share=old_e/total, ahp_share=new_e/total,
            change_share_pp=100*(new_e-old_e)/total,
            traditional_dominant_meshes=int(np.sum(dominant_old==j)),
            ahp_dominant_meshes=int(np.sum(dominant_new==j)),
            change_dominant_meshes=int(np.sum(dominant_new==j)-np.sum(dominant_old==j)),
            traditional_dominant_mesh_population=int(pop[dominant_old==j].sum()),
            ahp_dominant_mesh_population=int(pop[dominant_new==j].sum()),
        ))
    pd.DataFrame(comparison).to_csv(out/'ahp_huff_beta2_comparison.csv',index=False,encoding='utf-8-sig')
    transitions = []
    for j in range(3):
        for k in range(3):
            sel = (dominant_old==j)&(dominant_new==k)
            transitions.append(dict(traditional=FACILITIES[j],ahp=FACILITIES[k],mesh_count=int(sel.sum()),population=int(pop[sel].sum())))
    pd.DataFrame(transitions).to_csv(out/'ahp_huff_beta2_transitions.csv',index=False,encoding='utf-8-sig')

    check_gpkg = gpd.read_file(gpkg)
    assert len(check_gpkg) == len(mesh)
    assert np.array_equal(check_gpkg['KEY_CODE'].to_numpy(),mesh['KEY_CODE'].to_numpy())
    assert np.allclose(check_gpkg['p_yokohama'].to_numpy(), p_new[:,0],rtol=0,atol=1e-14)
    report = {
        'input_sources': [dict(filename=p.name,sha256=hash_file(p)) for p in [mesh_src, points_src,original_src]],
        'pairwise_matrix': PAIRWISE.tolist(),
        'weights': {key:float(val) for key,val in zip(['w1_size','w2_diversity','w4_surrounding'],w)},
        'ahp_lambda_max': eigmax,'ahp_CI':ci,'ahp_RI':.58,'ahp_CR':cr,
        'ahp_inputs_by_facility':dict(zip(FACILITIES,z.tolist())),
        'ahp_scores':dict(zip(FACILITIES,score.tolist())),
        'distance_exponent':BETA,
        'distance_floor':None,
        'coordinate_system':CRS,
        'mesh_count':len(mesh),'population_total':int(pop.sum()),
        'changed_meshes':int(changed.sum()),
        'unchanged_meshes':int((~changed).sum()),
        'changed_mesh_population':int(pop[changed].sum()),
        'max_sum_prob_error':float(np.max(np.abs(p_new.sum(axis=1)-1))),
        'population_reconciliation_error':float(e_new.sum()-pop.sum()),
        'min_distance_km':float(d_km.min()),
        'max_traditional_recalculation_error':float(np.max(np.abs(np.column_stack([old[f'p_{s}'] for s in SHORT])-p_old))),
        'sample_mesh':dict(key_code=int(mesh['KEY_CODE'].iloc[0]),pop=int(pop[0]),
            distances_km={s:float(d_km[0,j]) for j,s in enumerate(SHORT)},
            unnormalized_utility={s:float(utility_new[0,j]) for j,s in enumerate(SHORT)},
            p_old={s:float(p_old[0,j]) for j,s in enumerate(SHORT)},
            p_ahp={s:float(p_new[0,j]) for j,s in enumerate(SHORT)},
            e_ahp={s:float(e_new[0,j]) for j,s in enumerate(SHORT)}),
        'comparison':comparison,'transitions':transitions,
        'notes': [
            'Model compares conditional choices among only three facilities, not actual visitation or market shares.',
            'AHP weights are researcher-set judgments; facilities surrounding attraction scores are assumed pending independent validation.',
            'No participant survey, observed market share, calibration, or external verification. Sensitivity analysis is a followup.',
            'Only the facility attractiveness variable changes between models; distance, beta, and population are identical.',
        ],
    }
    (out/'ahp_huff_beta2_validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'ahp_scores':report['ahp_scores'],'weights':report['weights'], 'changed_meshes':report['changed_meshes'],'changed_population':report['changed_mesh_population'],'summary':comparison,'sample_mesh':report['sample_mesh'],'max_prob_error':report['max_sum_prob_error']},indent=2,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mesh',default='mesh_500m_huff_2451.gpkg')
    p.add_argument('--facilities',default='facilities_3points_huff_2451_v2.gpkg')
    p.add_argument('--traditional',default='traditional_huff_beta2_mesh.gpkg')
    p.add_argument('--out',default='.')
    main(p.parse_args())

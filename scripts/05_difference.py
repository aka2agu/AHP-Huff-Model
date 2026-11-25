"""10/28差分集計の再構成版。10/18原本が出力するGPKGから集計する。"""
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from ahp_huff_beta2_reproducible import FACILITIES, SHORT


def main():
    out = Path(__file__).resolve().parents[1] / 'results'
    df = gpd.read_file(out/'ahp_huff_beta2_mesh.gpkg')
    pop = df.pop2020.to_numpy()
    p_old = df[[f'p_old_{s}' for s in SHORT]].to_numpy()
    p_new = df[[f'p_{s}' for s in SHORT]].to_numpy()
    old, new = p_old.argmax(1), p_new.argmax(1)
    changed = old != new
    delta = 100 * (p_new-p_old)
    rows = []
    for j, name in enumerate(FACILITIES):
        d = delta[:,j]
        rows.append(dict(facility=name, decrease=int((d<0).sum()), increase=int((d>0).sum()),
                         unchanged=int((d==0).sum()), min_pp=d.min(), q1_pp=np.quantile(d,.25),
                         median_pp=np.median(d), q3_pp=np.quantile(d,.75), max_pp=d.max(),
                         share_old_pct=100*(pop*p_old[:,j]).sum()/pop.sum(),
                         share_ahp_pct=100*(pop*p_new[:,j]).sum()/pop.sum(),
                         change_share_pp=100*(pop*(p_new[:,j]-p_old[:,j])).sum()/pop.sum(),
                         dominant_old=int((old==j).sum()), dominant_ahp=int((new==j).sum())))
    pd.DataFrame(rows).to_csv(out/'05_probability_difference.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([dict(traditional=FACILITIES[j], ahp=FACILITIES[k],
                       meshes=int(((old==j)&(new==k)).sum()),
                       population=int(pop[(old==j)&(new==k)].sum()))
                  for j in range(3) for k in range(3)]).to_csv(out/'05_transitions.csv', index=False, encoding='utf-8-sig')
    dmin = df[[f'd_{s}_km' for s in SHORT]].min(axis=1).to_numpy()
    bands = [0,5,10,20,40,80,160,float('inf')]
    band_rows=[]
    for lo,hi in zip(bands,bands[1:]):
        sel=(dmin>=lo)&(dmin<hi)
        n=int(sel.sum()); p=int(pop[sel].sum())
        band_rows.append(dict(lower_km=lo, upper_km=hi, meshes=n, changed_meshes=int((sel&changed).sum()),
                              changed_pct=100*(sel&changed).sum()/n if n else None,
                              population=p, changed_population=int(pop[sel&changed].sum()),
                              changed_population_pct=100*pop[sel&changed].sum()/p if p else None))
    pd.DataFrame(band_rows).to_csv(out/'05_distance_bands.csv', index=False, encoding='utf-8-sig')
    print(f'changed={changed.sum()} / {len(df)}, population={pop[changed].sum()} / {pop.sum()}')

if __name__ == '__main__':
    main()

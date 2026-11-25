"""β=2固定の重み感度分析。10/28等重みシナリオを記録から再構成。"""
from pathlib import Path
from importlib import import_module
import geopandas as gpd
import numpy as np
import pandas as pd
from ahp_huff_beta2_reproducible import FACILITIES, SHORT, AREAS, BETA


def huff(score, distance):
    u = score[None,:] / distance**BETA
    p = u / u.sum(axis=1, keepdims=True)
    assert np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    return p


def main():
    out = Path(__file__).resolve().parents[1] / 'results'
    df = gpd.read_file(out/'ahp_huff_beta2_mesh.gpkg')
    assert BETA == 2.0 and (df.beta == BETA).all()
    d = df[[f'd_{s}_km' for s in SHORT]].to_numpy()
    pop = df.pop2020.to_numpy()
    z, w, score = import_module('02_attractiveness').calculate_attractiveness()
    # 10/28の記録はShannon指数のみ小数6桁の値を使用。
    z_eq = z.copy(); z_eq[:,1] = np.round(z_eq[:,1], 6)
    eq = z_eq @ np.full(3, 1/3)
    eq_full = z @ np.full(3, 1/3)
    p_old, p_ahp = huff(AREAS,d), huff(score,d)
    assert np.allclose(p_ahp,df[[f'p_{s}' for s in SHORT]].to_numpy(),rtol=0,atol=1e-12)
    old, ahp = p_old.argmax(1), p_ahp.argmax(1)
    rows=[]; comparisons=[]
    for name, sc, p in [('traditional',AREAS,p_old), ('ahp',score,p_ahp),
                        ('equal_weight_20261028',eq,huff(eq,d)),
                        ('equal_weight_full_precision',eq_full,huff(eq_full,d))]:
        dom=p.argmax(1); shares=(pop[:,None]*p).sum(0)/pop.sum(); shares_old=(pop[:,None]*p_old).sum(0)/pop.sum()
        for j, facility in enumerate(FACILITIES):
            rows.append(dict(scenario=name,beta=BETA,facility=facility,attractiveness=sc[j],
                             potential_share_pct=100*shares[j], difference_vs_traditional_pp=100*(shares[j]-shares_old[j]),
                             dominant_meshes=int((dom==j).sum())))
        comparisons.append(dict(scenario=name,beta=BETA,changed_vs_traditional=int((dom!=old).sum()),
                                changed_vs_traditional_pct=100*(dom!=old).mean(),changed_vs_ahp=int((dom!=ahp).sum())))
    pd.DataFrame(rows).to_csv(out/'06_sensitivity_beta2.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(comparisons).to_csv(out/'06_sensitivity_changes.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__':
    main()

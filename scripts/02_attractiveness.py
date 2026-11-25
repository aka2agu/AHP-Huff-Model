"""総合魅力度。原本の定数・主固有ベクトル法に従い独立計算する再構成版。"""
from pathlib import Path
from importlib import import_module
import numpy as np
import pandas as pd
from ahp_huff_beta2_reproducible import FACILITIES, AREAS, SHANNON, SURROUNDING


def calculate_attractiveness():
    w, *_ = import_module('01_ahp').calculate_ahp()
    z = np.column_stack([AREAS / AREAS.max(), SHANNON, SURROUNDING])
    return z, w, z @ w


if __name__ == '__main__':
    z, w, score = calculate_attractiveness()
    df = pd.DataFrame(dict(facility=FACILITIES, area_m2=AREAS, size_norm=z[:,0],
                           shannon=z[:,1], surrounding=z[:,2],
                           w1_contribution=z[:,0]*w[0], w2_contribution=z[:,1]*w[1],
                           w4_contribution=z[:,2]*w[2], ahp_score=score))
    out = Path(__file__).resolve().parents[1] / 'results'
    out.mkdir(exist_ok=True)
    df.to_csv(out/'02_attractiveness.csv', index=False, encoding='utf-8-sig')
    print(df.to_string(index=False))

"""AHPの重み・整合性。10/18の原本の計算を独立実行できるよう再構成。"""
from pathlib import Path
import json
import numpy as np
from ahp_huff_beta2_reproducible import PAIRWISE


def calculate_ahp():
    values, vectors = np.linalg.eig(PAIRWISE)
    ix = np.argmax(values.real)
    lam = float(values[ix].real)
    w = vectors[:, ix].real
    if w.sum() < 0:
        w = -w
    w /= w.sum()
    ci = (lam - 3) / 2
    ri = 0.58
    cr = ci / ri
    assert cr < 0.1
    return w, lam, ci, ri, cr


if __name__ == '__main__':
    w, lam, ci, ri, cr = calculate_ahp()
    result = dict(criteria=['商業規模', 'テナント多様性', '周辺集客ポテンシャル'],
                  pairwise=PAIRWISE.tolist(), weights=w.tolist(), lambda_max=lam,
                  CI=ci, RI=ri, CR=cr)
    out = Path(__file__).resolve().parents[1] / 'results'
    out.mkdir(exist_ok=True)
    (out / '01_ahp.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

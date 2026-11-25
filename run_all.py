"""Run six analysis stages in order from any working directory."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
scripts = root/'scripts'
data = root/'data'
out = root/'results'
out.mkdir(exist_ok=True)
mesh, fac = data/'mesh_500m_huff_2451.gpkg', data/'facilities_3points_huff_2451_v2.gpkg'
for path in [mesh,fac]:
    if not path.is_file():
        raise FileNotFoundError(f'入力データをdataに配置してください: {path}')
for script, args in [
    ('01_ahp.py', []), ('02_attractiveness.py', []),
    ('traditional_huff_beta2_reproducible.py', ['--mesh',mesh,'--facilities',fac,'--output-dir',out,'--beta','2.0']),
    ('ahp_huff_beta2_reproducible.py', ['--mesh',mesh,'--facilities',fac,'--traditional',out/'traditional_huff_beta2_mesh.gpkg','--out',out]),
    ('05_difference.py', []), ('06_sensitivity_beta2.py', [])]:
    subprocess.run([sys.executable,str(scripts/script),*map(str,args)],check=True,cwd=root)

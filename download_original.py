"""Download upstream source. Does NOT assert that trained weights are provided."""
import argparse
import subprocess
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--repo', choices=['gregreen','tingyuansen'], default='gregreen')
p.add_argument('--ref', help='Optional commit or tag; record resolved SHA for reproduction')
a = p.parse_args()
path = Path('upstream')/a.repo
if path.exists(): raise SystemExit(f'{path} exists; refusing to overwrite')
path.parent.mkdir(exist_ok=True)
subprocess.run(['git','clone',f'https://github.com/{a.repo}/deep-potential.git',str(path)],check=True)
if a.ref: subprocess.run(['git','-C',str(path),'checkout',a.ref],check=True)
sha = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
(path.parent/f'{a.repo}_commit.txt').write_text(sha+'\n')
print(f'Downloaded source at {sha}. Inspect upstream notebooks, license and checkpoint availability before running.')

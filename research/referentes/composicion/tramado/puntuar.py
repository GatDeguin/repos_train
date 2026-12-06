"""Verify the previously fitted templates before giving either condition to lector.py."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
EXPECTED='ade025bad91d0c3d8166c60d66dcee0acd0b280e2eaf0513e0e0b702e02dfecf'
def main():
    p=argparse.ArgumentParser()
    for k in ('bank_a','bank_b','work','destination'):p.add_argument(k,type=Path)
    a=p.parse_args();sys.path.insert(0,str(HERE.parent))
    from lector import CLASSES,train
    banks=[{k:dict(np.load(folder/f'{k}.npz',allow_pickle=False)) for k in CLASSES} for folder in (a.bank_a,a.bank_b)]
    prototypes=train(banks)
    if hashlib.sha256(b''.join(prototypes[k].tobytes() for k in CLASSES)).hexdigest()!=EXPECTED:raise ValueError('Template digest mismatch')
    a.destination.mkdir(exist_ok=True,parents=True)
    for mode in ('nativo','mediana_lanczos'):
        dest=a.destination/f'{mode}.json'
        subprocess.run([sys.executable,str(HERE.parent/'lector.py'),str(a.bank_a),str(a.bank_b),str(a.work/mode),str(dest),'--contexts','horas'],check=True)
        assert json.loads(dest.read_text())['fitted_templates_sha256']==EXPECTED
if __name__=='__main__':main()

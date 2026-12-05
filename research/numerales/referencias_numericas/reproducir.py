"""Replay the published study, keeping video and per-clip files under WORK."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import json

HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--models',type=Path,help='Local cache for checksum-pinned public models')
    p.add_argument('--node',default='node')
    args=p.parse_args()
    work=args.work.resolve()
    work.mkdir(exist_ok=True,parents=True)
    models=(args.models or work/'models').resolve()
    areas=HERE.parent/'procedencia'/'abiertos.json'
    elapsed={}
    def execute(label,command):
        start=time.perf_counter()
        subprocess.run([str(x) for x in command],check=True)
        elapsed[label]=time.perf_counter()-start
    command=[sys.executable,HERE/'adquirir.py',work,'--lex']
    if args.archive:command+=['--archive',args.archive.resolve()]
    execute('acquire_public_clips',command)
    execute('verify_or_fetch_public_models',[sys.executable,HERE/'acquire_signal.py',models])
    for split in ('fit','val'):
        execute('extract_'+split,[sys.executable,HERE/'extract_signal.py',work/split,models,work/(split+'_inputs')])
        execute('score_'+split,[args.node,HERE/'score_signal.mjs',work/(split+'_inputs'),models/'MateoRo2003-motor.js',models/'MateoRo2003-numeros.json',work/(split+'_private.json')])
    execute('extract_ood',[sys.executable,HERE/'extract_ood.py',work/'lex',models,work/'ood_inputs',HERE/'extract_signal.py',areas])
    execute('score_ood',[args.node,HERE/'score_ood.mjs',work/'ood_inputs',models/'MateoRo2003-motor.js',models/'MateoRo2003-numeros.json',areas,work/'ood_private.json'])
    execute('aggregate',[sys.executable,HERE/'resumen.py',work/'fit_private.json',work/'val_private.json',work/'ood_private.json',work/'resumen.json'])
    (work/'process_seconds.json').write_text(json.dumps(elapsed,indent=2))
    print('Aggregate:',work/'resumen.json')
if __name__=='__main__': main()

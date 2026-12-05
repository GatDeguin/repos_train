"""Extract only named, authorized split media, serially or with limited worker processes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from extract import extract

def job(pair):
    src,dest=pair
    if not dest.exists():
        extract(src,dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('manifest','source','output'):p.add_argument(arg,type=Path)
    p.add_argument('--splits',nargs='+',choices=('alignment','development','reserved'),required=True)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    jobs=[]
    for row in json.loads(a.manifest.read_text()):
        if row['split'] not in a.splits: continue
        for side,extension in [('A','.avi'),('B','.mp4')]:
            folder=Path(row['split'])/side
            (a.output/folder).mkdir(parents=True,exist_ok=True)
            jobs.append((a.source/folder/(row['id']+extension),a.output/folder/(row['id']+'.npz')))
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(job,jobs))

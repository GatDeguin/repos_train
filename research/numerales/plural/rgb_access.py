import csv,concurrent.futures,sys
from pathlib import Path
sys.path.insert(0,sys.argv[2])
import train_data as c
root=Path(__file__).resolve().parent
with open(sys.argv[1]) as f:
 rows=[r for r in csv.DictReader(f) if r['split']=='train' and r['video_ref']=='noticias-en-lengua-de-senas-argentina-resumen-semanal-28032021' and r['id'].rsplit('_',1)[-1] in ('3','5','125','159')]
def fetch(r):
 p=root/('cn_'+r['id'].rsplit('_',1)[-1]+'.mp4')
 if not p.exists(): p.write_bytes(c.get(c.url_t(r['video_file'],'video'),36_000_000))
 print(p,p.stat().st_size,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,rows))

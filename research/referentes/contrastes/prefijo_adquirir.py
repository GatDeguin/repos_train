import argparse,concurrent.futures,json
from pathlib import Path
import adquirir
PANEL={'Cuaderno': ['Buenos días','Buenas tardes','Buenas noches','¡Salud! (De cuando alguien estornuda)','Salud (Bienestar)'], 'HandUp':['Buenos días','Buenas tardes','Buenas noches','Chau','De nada','Hola']}
def main():
 p=argparse.ArgumentParser();p.add_argument('work',type=Path);a=p.parse_args();a.work.mkdir(exist_ok=True,parents=True)
 for src,labels in PANEL.items():
    adquirir.LABELS[src]=labels
    dest=a.work/src;dest.mkdir(exist_ok=True)
    rows=adquirir.source_table(src,a.work)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        rec=list(pool.map(lambda row:adquirir.acquire(row,dest),rows))
    (dest/'source.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()

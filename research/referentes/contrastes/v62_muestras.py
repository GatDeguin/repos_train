"""Feed the 13 already open development clips to V6.2's shipped video reader and extractor."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser()
    for k in ('root','v62','dest'):p.add_argument(k,type=Path)
    a=p.parse_args();sys.path.insert(0,str(a.v62.resolve()))
    import cv2,mediapipe,camera
    cv2.setNumThreads(1);a.dest.mkdir(parents=True,exist_ok=True);report=[]
    def capture(_,frames):
        if len(frames)<12:return None
        return camera.extract(frames)
    camera.predict_frames=capture
    groups={'franja':[('media','Cuaderno',i) for i in range(3)],'saludo':[('prefijo_media','HandUp',i) for i in range(6)],'polaridad':[('neg_media',s,i) for s,i in [('UNCuyo',0),('HandUp',0),('HandUp',1),('UNCuyo',1)]]}
    for group,items in groups.items():
        rows=[]
        for collection,source,index in items:
            root=a.root/collection/source
            row=json.loads((root/'source.json').read_text())[index]
            f=next(z for z in root.glob(str(index)+'.*') if z.suffix in ('.gif','.mp4'))
            ident=f'{group}_{source}_{index}';l=row.get('source_label',row['label'])
            rows.append(dict(id=ident,label=l.lower().removesuffix('.gif').replace('- ',' '),split='development'))
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            assert digest==row['sha256']
            t=time.perf_counter();out=camera.video(None,f)
            if out is not None:
                x,m=out;np.savez_compressed(a.dest/(ident+'.npz'),xy=x,mask=m)
            report.append(dict(id=ident,sha256=digest,seconds=time.perf_counter()-t,frames=0 if out is None else len(x)))
        (a.dest/(group+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    (a.dest/'extract.json').write_text(json.dumps(dict(rows=report,mediapipe=mediapipe.__version__,opencv=cv2.__version__),indent=2)+'\n')
if __name__=='__main__':main()

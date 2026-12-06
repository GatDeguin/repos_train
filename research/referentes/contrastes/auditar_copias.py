"""Check exact file duplication and transformed-frame near matches in the opened development inputs."""
import argparse,hashlib,itertools,json
from pathlib import Path
import cv2,numpy as np
from extraer import frames

def digest_frame(frame):
    # Ignore outer border; scale to a 32px grayscale DCT and discard DC coefficient.
    h,w=frame.shape[:2]
    crop=frame[h//10:h-h//10,w//10:w-w//10]
    thumb=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),(32,32),interpolation=cv2.INTER_AREA).astype('float32')
    coeff=cv2.dct(thumb)[:8,:8].reshape(-1)[1:]
    return coeff>np.median(coeff)

def get(path):
    sample=list(frames(path));inds=np.rint(np.linspace(0,len(sample)-1,12)).astype(int)
    return np.stack([digest_frame(sample[i][1]) for i in inds]),np.stack([digest_frame(sample[i][1][:,::-1]) for i in inds])

def main():
    p=argparse.ArgumentParser()
    for k in ['root','out']:p.add_argument(k,type=Path)
    a=p.parse_args();seen={};records={}
    for group in ['media','prefijo_media','neg_media']:
        for f in sorted((a.root/group).glob('*/*')):
            if f.suffix not in ('.gif','.mp4'):continue
            sha=hashlib.sha256(f.read_bytes()).hexdigest();name=str(f.relative_to(a.root))
            if sha not in seen:seen[sha]=get(f)
            records[name]=sha
    collisions=[list(k) for k in itertools.combinations(records,2) if records[k[0]]==records[k[1]]]
    nearest=[]
    for l,r in itertools.combinations(records,2):
        if records[l]==records[r]:continue
        a0,_=seen[records[l]];b0,b1=seen[records[r]]
        frac=float(min(np.mean(a0!=x) for x in (b0,b1,b0[::-1],b1[::-1])))
        nearest.append((frac,l,r))
    nearest.sort()
    out={'file_entries':len(records),'distinct_sha256':len(seen),'byte_identical':collisions,'nearest_nonidentical_sequence_hashes':nearest[:12],'distance':'Mean fraction of differing bits over twelve relative times; minimum after optional mirror or reverse. Visual resemblance including shared backgrounds can lower this distance. This check cannot certify independent signers or sessions.'}
    a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

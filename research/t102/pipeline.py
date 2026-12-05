"""Measure publicly accessible development sources. Emit aggregate counts only."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import traceback
import tempfile
import time
import unicodedata
import urllib.request

VIDEO = ('https://drive.usercontent.google.com/download?id=1L8_mrZ6C46dFsH9mnzpo5Y50dsZ2CLcO&export=download&confirm=t',
         'df72ca84f16b34278d057aed271bd90cb19545236b260144bc2b59e4312e0501', 132929148)
AUDIO = ('https://www.argentina.gob.ar/sites/default/files/apn_audioguia_esp_pnlg_0_bienvenida.mp3',
         '19a16849df8c599fe6d71124ce9ae58a4c4d783c7f1d6feebd1c4f3b16cc190e', 4625408)
STOP = set('a al algo ante con como cuando de del desde donde durante e el ella ellas ellos en entre era eran es esa ese eso esta estas este esto estos fue ha hacia han la las le les lo los mas muy o para pero por que quien se si sin sobre son su sus te tiene tu un una unas uno unos y ya'.split())

def emit(name, data):
    print('T102RESULT '+json.dumps({'stage':name,'data':data},sort_keys=True,ensure_ascii=True), flush=True)

def fetch(url, target, expected, size):
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (SLT research source audit)'})
    for attempt in range(3):
        try:
            digest=hashlib.sha256()
            total=0
            with urllib.request.urlopen(req,timeout=60) as stream, target.open('wb') as out:
                for block in iter(lambda: stream.read(1<<20),b''):
                    total+=len(block)
                    if total>size:
                        raise ValueError('unexpected number of bytes')
                    digest.update(block)
                    out.write(block)
            if total!=size or digest.hexdigest()!=expected:
                raise ValueError('T101 fingerprint differs')
            return {'bytes':total,'sha256':digest.hexdigest()}
        except OSError:
            if attempt==2:
                raise
            time.sleep(2**attempt)

def tokens(text):
    clean=''.join(c for c in unicodedata.normalize('NFKD',text.casefold()) if not unicodedata.combining(c))
    return set(re.findall(r'[a-z0-9]+',clean))-STOP

def compare(ocr_events, words, video_duration, audio_duration):
    n=math.ceil(video_duration/8)
    bounds=[min(i*8,video_duration) for i in range(n+1)]
    ocr=[set() for i in range(n)]
    sound=[set() for i in range(n)]
    for event in ocr_events:
        i=int(event['t_seconds']/8)
        if i<n:
            ocr[i]|=tokens(event['text'])
    for when,word in words:
        i=min(n-1,int(when*video_duration/audio_duration/8))
        sound[i]|=tokens(word)
    ans={'windows':n,'bounds_seconds':bounds,'ocr_windows_ge2':sum(len(s)>=2 for s in ocr),
         'asr_windows_nonempty':sum(bool(s) for s in sound),
         'statistic':'Mean content-token set Jaccard across all windows; two empty sets score 0. Each control permutes audio windows; static repeats middle audio window.'}
    if ans['ocr_windows_ge2']<3 or ans['asr_windows_nonempty']<3:
        ans['scored']=False
        return ans
    def score(seq):
        return round(sum(len(x & y)/len(x | y) if (x | y) else 0.0 for x,y in zip(ocr,seq))/n,6)
    perm=sound[:]
    random.Random(102).shuffle(perm)
    circ=[score(sound[i:]+sound[:i]) for i in range(1,n)]
    ans.update(scored=True,observed=score(sound),circular_shifts=circ,reverse=score(sound[::-1]),
               shuffle=score(perm),static=score([sound[n//2]]*n),empty=score([set()]*n))
    return ans

def spanish_asr(audio):
    from huggingface_hub import HfApi, snapshot_download
    from faster_whisper import WhisperModel
    from importlib.metadata import version
    repo='Systran/faster-whisper-tiny'
    revision=HfApi().model_info(repo).sha
    path=snapshot_download(repo_id=repo,revision=revision,allow_patterns=['model.bin','tokenizer.json','config.json','vocabulary.*','preprocessor_config.json'])
    model_hash=hashlib.sha256((Path(path)/'model.bin').read_bytes()).hexdigest()
    model=WhisperModel(path,device='cpu',compute_type='int8',cpu_threads=2)
    started=time.monotonic()
    segments,meta=model.transcribe(str(audio),language='es',beam_size=1,word_timestamps=True,condition_on_previous_text=False)
    words=[]
    segments_used=0
    for segment in segments:
        segments_used+=1
        words.extend(((w.start+w.end)/2,w.word) for w in segment.words or [])
    return words,{'model':repo,'revision':revision,'weights_sha256':model_hash,'duration_seconds':meta.duration,
                  'segments':segments_used,'timed_words':len(words),'speech_inference_seconds':round(time.monotonic()-started,3),
                  'faster_whisper_version':version('faster-whisper')}

def fallback_asr(audio, folder):
    """Use the same tiny multilingual family; never emit its private transcript."""
    from huggingface_hub import HfApi, hf_hub_download
    revision=HfApi().model_info('ggerganov/whisper.cpp').sha
    model=hf_hub_download('ggerganov/whisper.cpp','ggml-tiny.bin',revision=revision)
    cpp_revision='a8d002cfd879315632a579e73f0148d06959de36'
    code=folder/'whisper-src'
    code.mkdir()
    subprocess.run(['curl','-fLsS','--retry','2','-o',str(folder/'src.tgz'),
                    'https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/'+cpp_revision],check=True)
    subprocess.run(['tar','-xzf',str(folder/'src.tgz'),'-C',str(code),'--strip-components=1'],check=True)
    build=code/'build'
    subprocess.run(['cmake','-S',str(code),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
                    '-DWHISPER_BUILD_TESTS=OFF','-DGGML_NATIVE=OFF'],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['cmake','--build',str(build),'--target','whisper-cli','-j','3'],check=True,stdout=subprocess.DEVNULL)
    wav=folder/'narration.wav'
    subprocess.run(['ffmpeg','-loglevel','error','-i',str(audio),'-ar','16000','-ac','1','-c:a','pcm_s16le',str(wav)],check=True)
    prefix=folder/'private_asr'
    start=time.monotonic()
    subprocess.run([str(build/'bin'/'whisper-cli'),'-m',model,'-f',str(wav),'-l','es','-t','2','-bs','1','-bo','1',
                    '-ml','1','-sow','-ojf','-of',str(prefix)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    trans=json.loads(prefix.with_suffix('.json').read_text())['transcription']
    words=[]
    for seg in trans:
        off=seg['offsets']
        if seg['text'].strip():
            words.append(((off['from']+off['to'])/2000,seg['text']))
    if not words:
        raise ValueError('empty alternate ASR')
    return words,{'model':'ggerganov/whisper.cpp/ggml-tiny.bin','repository_revision':revision,'whisper_cpp_commit':cpp_revision,
                  'weights_sha256':hashlib.sha256(Path(model).read_bytes()).hexdigest(),'timed_items':len(words),
                  'timing':'whisper.cpp segments split on word, max length 1; segment midpoints',
                  'duration_seconds':115.635200,'speech_inference_seconds':round(time.monotonic()-start,3)}

def diagnosis(error):
    # Only static function locations. No hypotheses, real references or decoder prompts.
    return {'error_type':type(error).__name__, 'frames': [[Path(f.filename).name,f.name,f.lineno] for f in traceback.extract_tb(error.__traceback__)]}

def main():
    # The temporary OCR file and media never leave the ephemeral runner.
    base=os.environ.get('RUNNER_TEMP') or tempfile.gettempdir()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        d=Path(tmp)
        media=d/'welcome.mp4'
        audio=d/'welcome.mp3'
        emit('video',fetch(VIDEO[0],media,*VIDEO[1:]))
        vision=Path(__file__).with_name('t102_vision.py')
        out=d/'vision.json'
        events=d/'ocr.jsonl'
        subprocess.run([sys.executable,str(vision),str(media),'--output',str(out),'--ocr-temp-jsonl',str(events)],check=True)
        emit('vision',json.loads(out.read_text()))
        subprocess.run([sys.executable,str(Path(__file__).with_name('t102_redact.py')),str(media)],check=True)
        emit('audio',fetch(AUDIO[0],audio,*AUDIO[1:]))
        try:
            words,summary=spanish_asr(audio)
        except Exception as error:
            emit('asr_primary_error',diagnosis(error))
            try:
                words,summary=fallback_asr(audio,d)
            except Exception as second_error:
                emit('asr_fallback_error',diagnosis(second_error))
                raise RuntimeError('ASR did not complete') from None
        emit('asr',summary)
        ocr=[json.loads(x) for x in events.read_text().splitlines()] if events.exists() else []
        emit('crossmodal',compare(ocr,words,106.24,summary['duration_seconds']))
if __name__=='__main__':
    main()

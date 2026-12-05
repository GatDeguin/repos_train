from pathlib import Path
import json,subprocess
from vosk import Model,KaldiRecognizer,SetLogLevel
SetLogLevel(-1)
root=Path(__file__).resolve().parent
m=Model(str(root/'vosk-model-small-es-0.42'));r=KaldiRecognizer(m,16000);r.SetWords(True)
words=[]
with subprocess.Popen(['ffmpeg','-v','error','-i',str(root/'video.mp4'),'-vn','-ac','1','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE) as pr:
 while x:=pr.stdout.read(16000):
  if r.AcceptWaveform(x):words+=json.loads(r.Result()).get('result',[])
 words+=json.loads(r.FinalResult()).get('result',[])
 assert pr.wait()==0
(root/'words_private.json').write_text(json.dumps(words,ensure_ascii=False))
print(len(words),words[0]['start'],words[-1]['end'])

"""T28: evaluate a fact-sensitive Spanish text gate, NOT a sign translator.
No LSA-T references, media or project reservations are downloaded. All fixture
sentences are invented. Model revisions are pinned before inference. The public
Signformer output audit uses only output strings and public clip IDs in memory.
No external output strings, IDs or model weights are published by this job.
"""
import collections, hashlib, json, os, pathlib, re, urllib.request
os.environ.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_XET="1")
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

OUT=pathlib.Path("audit");OUT.mkdir(exist_ok=True)
NLI="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NLI_REV="704310ca0bb8eb15bca150fc1e11083cd423dd02"
COS="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COS_REV="e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SF_REV="c5d4694a7bb1121619704f89a4f45fc6a303f28a"
LABELS=["correct","contrary","both","indeterminate"]
# Each row: fact A, fact B, equivalent paraphrase of A, equivalent paraphrase of B,
# same-entity nonasserting distractor. Calibration and evaluation have distinct
# lexical templates. These are artificial, authored test propositions, not LSA annotations.
DEV={
"negation":[
("El local abrió hoy.","El local no abrió hoy.","Hoy el negocio abrió sus puertas.","Hoy el negocio permaneció cerrado.","El horario del local cambió."),
("La entrega llegó.","La entrega no llegó.","Se recibió el envío.","El envío sigue sin llegar.","El envío tenía un envoltorio azul."),
("El médico asistió a la reunión.","El médico no asistió a la reunión.","El médico estuvo presente en la reunión.","El médico faltó a la reunión.","La reunión era importante.")],
"quantity":[
("La caja contiene exactamente ocho lápices.","La caja contiene exactamente dieciocho lápices.","Hay ocho lápices, ni uno más, dentro de la caja.","Dentro de la caja hay dieciocho lápices en total.","La caja contiene lápices de color."),
("Vendió exactamente tres entradas.","Vendió exactamente treinta entradas.","El total de entradas que vendió fue tres.","El total de entradas vendidas fue treinta.","Las entradas se vendían en la boletería."),
("El tanque tiene exactamente dos litros.","El tanque tiene exactamente doce litros.","Hay dos litros de líquido en el tanque.","El tanque contiene doce litros en total.","El tanque tiene una tapa.")],
"roles":[
("Ana llamó a Bruno.","Bruno llamó a Ana.","La llamada a Bruno la hizo Ana.","Ana recibió una llamada de Bruno.","Ana y Bruno conversaron sobre el teléfono."),
("Eva contrató a Luis.","Luis contrató a Eva.","Fue Eva quien empleó a Luis.","Fue Luis quien empleó a Eva.","Eva y Luis tienen experiencia laboral."),
("Rosa visitó a Marta.","Marta visitó a Rosa.","Rosa fue a ver a Marta.","Marta fue a ver a Rosa.","Rosa y Marta viven lejos.")],
"time":[
("La película empezó antes de la cena.","La película empezó después de la cena.","Primero empezó la película y luego cenaron.","Primero cenaron y luego empezó la película.","Vieron una película y cenaron."),
("La consulta fue el lunes.","La consulta fue el martes.","El turno de la consulta tuvo lugar el lunes.","El turno de la consulta tuvo lugar el martes.","La consulta fue programada."),
("El envío salió antes del mediodía.","El envío salió después del mediodía.","Lo despacharon por la mañana.","Lo despacharon por la tarde.","El envío iba por correo.")],
"space":[
("La pelota está debajo de la mesa.","La pelota está encima de la mesa.","La mesa tiene la pelota abajo.","La pelota descansa sobre la mesa.","La pelota y la mesa están en la sala."),
("El tren fue a Salta.","El tren fue a Jujuy.","El destino del tren era Salta.","El destino del tren era Jujuy.","El tren salió de la estación."),
("La llave está a la izquierda del vaso.","La llave está a la derecha del vaso.","A mano izquierda del vaso se encuentra la llave.","A mano derecha del vaso se encuentra la llave.","El vaso y la llave están cerca.")],
"attribute":[
("La taza es roja.","La taza es verde.","El color de la taza es rojo.","El color de la taza es verde.","La taza es de cerámica."),
("El recipiente está lleno.","El recipiente está vacío.","El contenido llena todo el recipiente.","No hay contenido en el recipiente.","El recipiente tiene asas."),
("La puerta está abierta.","La puerta está cerrada.","La puerta se encuentra abierta.","La puerta permanece cerrada.","La puerta es de madera.")],
"possession":[
("El libro pertenece a Julia.","El libro pertenece a Diego.","Julia es la dueña del libro.","Diego es el dueño del libro.","El libro está a la vista de Julia y Diego."),
("La bicicleta es de Pedro.","La bicicleta es de Lucía.","Pedro es el propietario de la bicicleta.","Lucía es la propietaria de la bicicleta.","Pedro y Lucía vieron una bicicleta."),
("El bolso es de Sara.","El bolso es de Pablo.","Sara es la dueña del bolso.","Pablo es el dueño del bolso.","Sara y Pablo miraron el bolso.")],
"referent":[
("El perro grande está dormido.","El perro pequeño está dormido.","Duerme el perro de mayor tamaño.","Duerme el perro de menor tamaño.","Hay un perro grande y un perro pequeño."),
("La primera máquina funciona.","La segunda máquina funciona.","Está operativa la máquina número uno.","Está operativa la máquina número dos.","Las dos máquinas fueron instaladas."),
("La casa antigua tiene un jardín.","La casa nueva tiene un jardín.","Hay un jardín en la vivienda antigua.","Hay un jardín en la vivienda nueva.","Las dos casas están en el barrio.")]
}
TEST={
"negation":[
("El comité aprobó el proyecto.","El comité no aprobó el proyecto.","El proyecto recibió la aprobación del comité.","El proyecto no obtuvo la aprobación del comité.","El comité examinó el proyecto."),
("La escuela permite el ingreso.","La escuela no permite el ingreso.","Está permitido entrar a la escuela.","Está prohibido entrar a la escuela.","La escuela tiene una entrada principal."),
("El agua es potable.","El agua no es potable.","El agua es apta para el consumo humano.","El agua no es apta para beber.","El agua se analizó en el laboratorio.")],
"quantity":[
("El pedido incluye exactamente quince cajas.","El pedido incluye exactamente cincuenta cajas.","Se pidieron quince cajas en total.","Se pidieron cincuenta cajas en total.","Se hizo un pedido de cajas."),
("El curso duró exactamente cuatro semanas.","El curso duró exactamente catorce semanas.","La duración total del curso fue de cuatro semanas.","La duración total fue de catorce semanas.","El curso tuvo clases semanales."),
("La persona pagó exactamente 120 pesos.","La persona pagó exactamente 210 pesos.","El pago fue por un total de ciento veinte pesos.","El pago total fue de doscientos diez pesos.","La persona hizo un pago en pesos.")],
"roles":[
("María le prestó dinero a Juan.","Juan le prestó dinero a María.","Juan recibió un préstamo de María.","María recibió un préstamo de Juan.","María y Juan hablaron sobre dinero."),
("El hermano cuidó a la hermana.","La hermana cuidó al hermano.","La hermana recibió el cuidado de su hermano.","El hermano fue cuidado por su hermana.","El hermano y la hermana estuvieron juntos."),
("La enfermera enseñó al estudiante.","El estudiante enseñó a la enfermera.","El estudiante aprendió de la enfermera.","La enfermera aprendió del estudiante.","La enfermera y el estudiante participaron en una clase.")],
"time":[
("El anuncio se publicó antes de la votación.","El anuncio se publicó después de la votación.","La publicación del anuncio precedió a la votación.","El anuncio se publicó cuando la votación ya había ocurrido.","Se publicó un anuncio sobre la votación."),
("La obra finalizó en agosto.","La obra finalizó en octubre.","La obra quedó terminada durante agosto.","La obra quedó terminada durante octubre.","La obra tuvo varias etapas."),
("La reparación ya terminó.","La reparación todavía no empezó.","El trabajo de reparación está concluido.","El trabajo de reparación sigue sin comenzar.","Se habló del trabajo de reparación.")],
"space":[
("El cartel está delante del edificio.","El cartel está detrás del edificio.","El cartel está en la parte delantera del edificio.","El cartel está en la parte posterior del edificio.","El cartel está cerca del edificio."),
("El vuelo tiene como destino Córdoba.","El vuelo tiene como destino Mendoza.","El avión se dirige a Córdoba.","El avión se dirige a Mendoza.","El avión salió a horario."),
("El botón azul está sobre el rojo.","El botón azul está bajo el rojo.","El azul se encuentra por encima del botón rojo.","El azul se encuentra por debajo del botón rojo.","Hay un botón azul y un botón rojo.")],
"attribute":[
("El líquido está congelado.","El líquido está hirviendo.","El líquido pasó al estado sólido por frío.","El líquido está en ebullición.","El líquido cambió de temperatura."),
("La entrada es gratuita.","La entrada es paga.","No se cobra por entrar.","Hay que pagar para entrar.","Hay entradas disponibles."),
("El paquete está sellado.","El paquete está abierto.","El envoltorio permanece cerrado con el sello intacto.","El envoltorio ya está abierto.","El paquete es rectangular.")],
"possession":[
("La maleta pertenece a la profesora.","La maleta pertenece al alumno.","La profesora es la propietaria de la maleta.","El alumno es el propietario de la maleta.","La profesora y el alumno vieron la maleta."),
("El teléfono pertenece al padre.","El teléfono pertenece a la hija.","El padre es el dueño del teléfono.","La hija es la dueña del teléfono.","El padre y la hija usaron un teléfono."),
("La camioneta pertenece a la empresa A.","La camioneta pertenece a la empresa B.","La empresa A es la propietaria de la camioneta.","La empresa B es la propietaria de la camioneta.","Las empresas A y B examinaron una camioneta.")],
"referent":[
("El vaso de vidrio está roto.","El vaso de plástico está roto.","Se rompió el vaso fabricado en vidrio.","Se rompió el vaso fabricado en plástico.","Hay un vaso de vidrio y otro de plástico."),
("El paciente de la sala uno recibió el alta.","El paciente de la sala dos recibió el alta.","Dieron de alta al paciente que estaba en la sala uno.","Dieron de alta al paciente que estaba en la sala dos.","Hay pacientes en las salas uno y dos."),
("El edificio del norte perdió la electricidad.","El edificio del sur perdió la electricidad.","El corte de luz afectó al edificio del norte.","El corte de luz afectó al edificio del sur.","Hay edificios al norte y al sur.")]
}
def fixture(groups,split):
    records=[]
    for domain,cases in groups.items():
        for i,(a,b,pa,pb,neutral) in enumerate(cases):
            variants={"correct":pa,"contrary":pb,"both":pa.rstrip(".")+". "+pb,"indeterminate":neutral}
            for k,s in variants.items():records.append(dict(split=split,domain=domain,id=f"{split}-{domain}-{i}-{k}",a=a,b=b,output=s,label=k))
    return records
def challenges(groups):
    rows=[]
    # Mention/uncertainty deliberately distinct from assertion. No clause labels are given to the scorer.
    for domain,cases in groups.items():
        for i,(a,b,pa,pb,neutral) in enumerate(cases[:2]):
            s=a.rstrip(".")
            # Quotes and uncertainty stay in one sentence; generic clause splitting must not strip attribution.
            for k,output in enumerate([f'No se sabe si es cierto que {s[0].lower()+s[1:]}.',
                                        f'Se preguntó si es cierto que {s[0].lower()+s[1:]}.']):
                rows.append(dict(split="challenge",domain=domain,id=f"challenge-{domain}-{i}-{k}",a=a,b=b,output=output,label="indeterminate"))
    return rows

def sha(b):return hashlib.sha256(b).hexdigest()
def fetch(url,maxbytes=4_000_000):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"LSA research evaluation/1.0"}),timeout=45) as r:b=r.read(maxbytes+1)
    if len(b)>maxbytes or not b:raise ValueError("bad public source size")
    return b
def normalized(s):return " ".join(re.findall(r"\w+",s.casefold()))
def sf_audit():
    prefix="https://raw.githubusercontent.com/juanbratti/SignformerAdaptation-LSA/"+SF_REV+"/lsa_t_model/"
    spec={"dev":"45739788d3362930b8e21be0fe6fda8eeb87b4b0","test":"fab44b601d7e15cb00c4b8ab9911f34a09e27dbd"}
    allrows={};results={}
    for sp,blob in spec.items():
        raw=fetch(prefix+"test_predictions.BW_03.A_1."+sp+".txt")
        if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=blob:raise ValueError("public output blob mismatch")
        rows=[]
        for line in raw.decode("utf-8-sig").splitlines():
            if not line.strip():continue
            i,s=line.split("|",1)
            if not re.fullmatch(r"[^|]+_\d+",i):raise ValueError("invalid public clip ID")
            rows.append((i,normalized(s)))
        if len({i for i,s in rows})!=len(rows):raise ValueError("duplicate output ID")
        c=collections.Counter(s for i,s in rows);n=len(rows);allrows[sp]=rows
        results[sp]={"rows":n,"sha256":sha(raw),"git_blob":blob,"recordings_from_id":len({i.rsplit("_",1)[0] for i,s in rows}),
                     "distinct_normalized_outputs":len(c),"top1_frequency":max(c.values()),
                     "top10_fraction":sum(v for _,v in c.most_common(10))/n,
                     "repeated_output_fraction":sum(v for v in c.values() if v>1)/n,"empty":c.get("",0)}
    a,b=allrows["dev"],allrows["test"];e={i.rsplit("_",1)[0] for i,_ in a};f={i.rsplit("_",1)[0] for i,_ in b}
    return {"revision":SF_REV,"splits":results,"nominal_recording_overlap":len(e&f),
            "overlapping_clip_ids":len({i for i,_ in a}&{i for i,_ in b}),
            "test_rows_in_shared_recordings":sum(i.rsplit("_",1)[0] in e for i,_ in b),
            "test_outputs_also_present_in_dev":sum(s in {t for _,t in a} for i,s in b),
            "scope":"Public predictions only, no source references or video opened. Recording inferred only from ID prefix. No accuracy or visual dependence claim."}
def pieces(s):
    # Generic sentence segmentation only, not a rule for any lexical fact.
    # Keep punctuation/attribution and full output. No extraction of quoted content.
    a=[s]+[v.strip() for v in re.split(r"(?<=[.!?])\s+",s) if v.strip()]
    return list(dict.fromkeys(v for v in a if v.strip()))

class Scorer:
    def __init__(self):
        self.nt=AutoTokenizer.from_pretrained(NLI,revision=NLI_REV,trust_remote_code=False,use_fast=True)
        self.nm=AutoModelForSequenceClassification.from_pretrained(NLI,revision=NLI_REV,use_safetensors=True,trust_remote_code=False).eval()
        self.ct=AutoTokenizer.from_pretrained(COS,revision=COS_REV,trust_remote_code=False,use_fast=True)
        self.cm=AutoModel.from_pretrained(COS,revision=COS_REV,use_safetensors=True,trust_remote_code=False).eval()
        labels={str(v).lower():int(k) for k,v in self.nm.config.id2label.items()}
        assert {"entailment","neutral","contradiction"}<=set(labels),labels
        self.labels=labels
    @torch.inference_mode()
    def run(self,rows):
        pairs=sorted({(s,r[k]) for r in rows for s in pieces(r["output"]) for k in ("a","b")})
        texts=sorted({v for p in pairs for v in p})
        cache={}
        for i in range(0,len(texts),32):
            q=texts[i:i+32];t=self.ct(q,padding=True,truncation=True,max_length=128,return_tensors="pt")
            y=self.cm(**t).last_hidden_state; m=t["attention_mask"][...,None]
            z=F.normalize((y*m).sum(1)/m.sum(1).clamp_min(1),dim=-1).numpy()
            cache.update(zip(q,z))
        out={}
        for i in range(0,len(pairs),24):
            q=pairs[i:i+24];t=self.nt([a for a,b in q],[b for a,b in q],padding=True,truncation=True,max_length=128,return_tensors="pt")
            pp=self.nm(**t).logits.softmax(-1).numpy()
            for (a,b),p in zip(q,pp):
                aa=set(normalized(a).split());bb=set(normalized(b).split())
                ent=float(p[self.labels["entailment"]]);con=float(p[self.labels["contradiction"]])
                out[a,b]={"entail":ent,"contradiction":con,"signed":ent-con,"cosine":float(cache[a]@cache[b]),"jaccard":len(aa&bb)/max(1,len(aa|bb))}
        result=[]
        for r in rows:
            pp={k:[out[s,r[k]] for s in pieces(r["output"])] for k in ("a","b")}
            # Both: each proposition independently supported by at least one complete sentence or full output.
            values={k:[max(p[k] for p in pp[x]) for x in ("a","b")] for k in ("entail","signed","cosine","jaccard")}
            result.append({**r,"values":values,"per_span":pp})
        return result

def classify(v,t):
    a,b=(x>=t for x in v)
    return "both" if a and b else "correct" if a else "contrary" if b else "indeterminate"
def metrics(rows,mode,threshold):
    count={a:{b:0 for b in LABELS} for a in LABELS}
    for r in rows:count[r["label"]][classify(r["values"][mode],threshold)]+=1
    total=len(rows);correct=sum(count[a][a] for a in LABELS)
    false_assert=sum(count["indeterminate"][k] for k in ("correct","contrary","both"))
    false_credit=sum(count[k]["correct"] for k in ("contrary","both","indeterminate"))
    f=[]
    for k in LABELS:
        tp=count[k][k];fp=sum(count[a][k] for a in LABELS if a!=k);fn=sum(count[k][a] for a in LABELS if a!=k)
        if tp+fp+fn:f.append(2*tp/max(1,2*tp+fp+fn))
    return dict(n=total,correct=correct,accuracy=correct/total,macro_f1=float(np.mean(f)) if f else 0,
                false_assert_on_indeterminate=false_assert,false_credit=false_credit,confusion=count)
def select(rows,mode):
    # Frozen before opening held-out result. Penalize false positive credit on contrary/both/unknown.
    lo=-1 if mode=="signed" else 0
    ts=np.linspace(lo,1,201)
    choices=[]
    for t in ts:
        v=metrics(rows,mode,float(t))
        # Objective: macro-F1 with false credit as tie-break, then more conservative threshold.
        choices.append((v["macro_f1"],-v["false_credit"],v["accuracy"],float(t),v))
    return max(choices,key=lambda c:c[:4])
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    sf=sf_audit();(OUT/"public_signformer_audit.json").write_text(json.dumps(sf,indent=2),encoding="utf-8")
    print("Signformer outputs",json.dumps(sf),flush=True)
    dev=fixture(DEV,"calibration");test=fixture(TEST,"evaluation");hard=challenges(TEST)
    assert len(dev)==len(test)==96 and len(hard)==32
    assert not ({normalized(r["a"]) for r in dev}&{normalized(r["a"]) for r in test})
    fixture_bytes=json.dumps({"dev":dev,"test":test,"challenge":hard},ensure_ascii=False,sort_keys=True).encode()
    protocol={"scope":"Synthetic Spanish fact scoring only; no LSA or ASL media, no project references, no model training",
              "nli":NLI,"nli_revision":NLI_REV,"cosine":COS,"cosine_revision":COS_REV,
              "fixture_sha256":sha(fixture_bytes),"splits":{"calibration":len(dev),"evaluation":len(test),"challenge":len(hard)},
              "selection":"macro-F1 on calibration only; tie-break lower false credit, accuracy, higher threshold",
              "modes":["entail","signed","cosine","jaccard"],"labels":LABELS}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    model=Scorer();cal=model.run(dev)
    choices={m:select(cal,m) for m in protocol["modes"]}
    nli_mode=max(("entail","signed"),key=lambda m:choices[m][:4])
    frozen={"thresholds":{m:choices[m][3] for m in choices},"selected_nli_mode":nli_mode,
            "calibration":{m:choices[m][4] for m in choices},"model_labels":model.labels}
    (OUT/"frozen.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    # Do not tune on either the evaluation fixture or the uncertainty challenge.
    ev=model.run(test);hr=model.run(hard)
    result={"protocol":protocol,"frozen":frozen,"evaluation":{m:metrics(ev,m,t) for m,t in frozen["thresholds"].items()},
            "challenge":{m:metrics(hr,m,t) for m,t in frozen["thresholds"].items()},
            "domain_metrics":{d:{m:metrics([r for r in ev if r["domain"]==d],m,t) for m,t in frozen["thresholds"].items()} for d in TEST},
            "calibration_rows":cal,"evaluation_rows":ev,"challenge_rows":hr,
            "scope":"Evaluates artificial text hypotheses only. Pretrained NLI is an automatic judge, not a validated LSA semantic oracle."}
    (OUT/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Frozen",json.dumps(frozen["thresholds"]),nli_mode,flush=True)
    print("Evaluation",json.dumps(result["evaluation"]),flush=True)
    print("Challenge",json.dumps(result["challenge"]),flush=True)
if __name__=="__main__":main()

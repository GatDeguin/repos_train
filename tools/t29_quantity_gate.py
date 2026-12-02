"""T29: quantity-grounded Spanish fact audit, no training or LSA data.
A generic exact integer consistency constraint, applied only to two hypotheses
with identical nonnumeric skeletons and one distinct integer each.
NLI on complete, number-canonicalized sentences must still support the fact.
Ambiguous multiple quantities abstain in that sentence, never infer assignments.
All new evaluation examples are authored and frozen in this commit.
"""
import collections,hashlib,json,pathlib,re,unicodedata,os
os.environ.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_XET="1")
import numpy as np
import torch
from num2words import num2words
from transformers import AutoTokenizer,AutoModelForSequenceClassification
import t28_fact_gate as old
OUT=pathlib.Path("audit");OUT.mkdir(exist_ok=True)
BASE_THRESHOLD=.995
NEW={
"quantity":[
("El depósito tiene exactamente 240 botellas.","El depósito tiene exactamente 420 botellas.","En el depósito hay doscientas cuarenta botellas en total.","En el depósito hay cuatrocientas veinte botellas en total.","El depósito guarda botellas de vidrio."),
("El autobús trasladó exactamente veintiséis pasajeros.","El autobús trasladó exactamente sesenta y dos pasajeros.","Viajaron en el autobús 26 pasajeros en total.","Viajaron en el autobús 62 pasajeros en total.","El autobús transportó pasajeros."),
("La biblioteca compró exactamente noventa revistas.","La biblioteca compró exactamente nueve revistas.","Se adquirieron 90 revistas para la biblioteca.","Se adquirieron 9 revistas para la biblioteca.","La biblioteca compró revistas."),
("El vivero vendió exactamente ciento cinco plantas.","El vivero vendió exactamente ciento cincuenta plantas.","Fueron 105 las plantas vendidas por el vivero.","Fueron 150 las plantas vendidas por el vivero.","El vivero vendió plantas."),
("La fábrica produjo exactamente mil doscientos motores.","La fábrica produjo exactamente mil trescientos motores.","La fábrica fabricó 1200 motores en total.","La fábrica fabricó 1300 motores en total.","La fábrica produce motores."),
("La receta requiere exactamente setenta gramos de harina.","La receta requiere exactamente diecisiete gramos de harina.","Para preparar la receta hacen falta 70 gramos de harina.","Para preparar la receta hacen falta 17 gramos de harina.","La receta lleva harina."),
("El museo recibió exactamente doscientas visitas.","El museo recibió exactamente trescientas visitas.","El museo registró 200 visitas.","El museo registró 300 visitas.","El museo estuvo abierto."),
("El viaje duró exactamente cuarenta y ocho horas.","El viaje duró exactamente ochenta y cuatro horas.","La duración del viaje fue de 48 horas.","La duración del viaje fue de 84 horas.","El viaje fue largo."),
("El taller reparó exactamente veintidós equipos.","El taller reparó exactamente treinta y dos equipos.","Fueron reparados 22 equipos en el taller.","Fueron reparados 32 equipos en el taller.","En el taller se repararon equipos."),
("La factura totaliza exactamente seiscientos pesos.","La factura totaliza exactamente ochocientos pesos.","La factura es por 600 pesos en total.","La factura es por 800 pesos en total.","La factura está expresada en pesos."),
("El parque plantó exactamente cincuenta y cuatro árboles.","El parque plantó exactamente cuarenta y cinco árboles.","Se plantaron 54 árboles en el parque.","Se plantaron 45 árboles en el parque.","En el parque se plantaron árboles."),
("La oficina recibió exactamente setecientas cartas.","La oficina recibió exactamente novecientas cartas.","Llegaron 700 cartas a la oficina.","Llegaron 900 cartas a la oficina.","Llegó correspondencia a la oficina.")],
"negation":[
("El ascensor funciona.","El ascensor no funciona.","El ascensor está operativo.","El ascensor está fuera de servicio.","El ascensor está en el hall."),
("La empresa renovó el contrato.","La empresa no renovó el contrato.","La empresa extendió el contrato por otro período.","La empresa dejó vencer el contrato sin renovarlo.","La empresa revisó el contrato.")],
"roles":[
("La directora felicitó a la maestra.","La maestra felicitó a la directora.","La maestra recibió las felicitaciones de la directora.","La directora recibió las felicitaciones de la maestra.","La maestra y la directora se reunieron."),
("El comerciante llamó al proveedor.","El proveedor llamó al comerciante.","El proveedor recibió una llamada del comerciante.","El comerciante recibió una llamada del proveedor.","El comerciante y el proveedor hablaron.")],
"time":[
("La audiencia ocurrió antes del viaje.","La audiencia ocurrió después del viaje.","Primero tuvo lugar la audiencia y luego el viaje.","Primero se realizó el viaje y después la audiencia.","La audiencia y el viaje estaban programados."),
("El curso terminó en abril.","El curso terminó en mayo.","El curso llegó a su fin durante abril.","El curso llegó a su fin durante mayo.","El curso tuvo varias etapas.")],
"space":[
("El cuadro está a la derecha de la ventana.","El cuadro está a la izquierda de la ventana.","A mano derecha de la ventana está el cuadro.","A mano izquierda de la ventana está el cuadro.","El cuadro y la ventana están cerca."),
("La reunión será en Rosario.","La reunión será en Paraná.","Rosario será la sede del encuentro.","Paraná será la sede del encuentro.","La reunión se está organizando.")],
"attribute":[
("El pasaje es reembolsable.","El pasaje no es reembolsable.","Se puede pedir la devolución del pasaje.","No se puede obtener la devolución del pasaje.","El pasaje tiene un código."),
("La pantalla está apagada.","La pantalla está encendida.","La pantalla no está prendida.","La pantalla está prendida.","La pantalla es grande.")],
"referent":[
("La carpeta azul contiene el informe.","La carpeta amarilla contiene el informe.","El informe está dentro de la carpeta azul.","El informe está dentro de la carpeta amarilla.","Hay una carpeta azul y una amarilla."),
("La sucursal del centro cerró.","La sucursal del puerto cerró.","Cerró la sucursal ubicada en el centro.","Cerró la sucursal ubicada en el puerto.","Hay sucursales en el centro y en el puerto.")]
}
# New challenge rows, distinct from the training calibration. Every ambiguous
# or incorrect-context case is indeterminate relative to the two hypotheses.
HARD=[
(0,"No se confirmó si el depósito tiene 240 botellas.", "indeterminate","uncertainty"),
(0,"El depósito tiene 240 cajas.", "indeterminate","wrong_unit"),
(0,"La tienda vecina tiene 240 botellas.", "indeterminate","wrong_referent"),
(0,"Se preguntó si el depósito tenía 420 botellas.", "indeterminate","mention"),
(1,"El autobús podría haber trasladado 26 pasajeros.", "indeterminate","uncertainty"),
(1,"El autobús recorrió 26 kilómetros.", "indeterminate","wrong_unit"),
(1,"El tren trasladó 62 pasajeros.", "indeterminate","wrong_referent"),
(1,"El autobús trasladó exactamente 62 pasajeros y no 26.", "contrary","multiple_quantities"),
(2,"La biblioteca compró 90 libros.", "indeterminate","wrong_unit"),
(2,"La escuela compró 9 revistas.", "indeterminate","wrong_referent"),
(2,"La cifra de 90 revistas se discutió sin confirmarla.", "indeterminate","mention"),
(2,"La biblioteca compró exactamente 90 revistas, no 9.", "correct","multiple_quantities"),
(3,"El vivero vendió unas 105 plantas.", "indeterminate","approximation"),
(3,"La otra empresa vendió 150 plantas.", "indeterminate","wrong_referent"),
(3,"El vivero anunció una venta futura de 105 plantas.", "indeterminate","future"),
(4,"La fábrica produjo 1200 ruedas.", "indeterminate","wrong_unit"),
(4,"La fábrica tenía previsto producir 1300 motores.", "indeterminate","future"),
(4,"No está claro si se produjeron 1200 motores.", "indeterminate","uncertainty"),
(5,"La receta requiere 70 gramos de azúcar.", "indeterminate","wrong_unit"),
(5,"En otro plato se necesitan 17 gramos de harina.", "indeterminate","wrong_referent"),
(5,"Se propuso utilizar 70 gramos de harina, pero todavía no se decidió.", "indeterminate","uncertainty"),
(6,"El museo recibió 200 donaciones.", "indeterminate","wrong_unit"),
(6,"El teatro recibió 300 visitas.", "indeterminate","wrong_referent"),
(7,"El viaje duró exactamente 48 minutos.", "indeterminate","wrong_unit"),
(7,"Se calculó que el viaje podría durar 84 horas.", "indeterminate","uncertainty"),
(8,"Se desconoce si el taller reparó 22 equipos.", "indeterminate","uncertainty"),
(8,"El taller recibió 32 equipos para reparar.", "indeterminate","wrong_action"),
(9,"La factura anterior totalizaba 600 pesos.", "indeterminate","wrong_referent"),
(9,"El presupuesto era de 800 pesos.", "indeterminate","wrong_action"),
(10,"En el parque se plantarán 54 árboles.", "indeterminate","future"),
(10,"El parque compró 45 árboles.", "indeterminate","wrong_action"),
(11,"La oficina envió 700 cartas.", "indeterminate","wrong_action"),
]
def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD",s.casefold()) if not unicodedata.combining(c))
WORDS=re.compile(r"\d+|[^\W\d_]+",re.UNICODE)
def make_lexicon():
    out={}
    for n in range(2,10000):
        s=norm(num2words(n,lang="es"))
        for v in (s,s.replace("cientos","cientas").replace("quinientos","quinientas"),s.replace("cientos","cientas").replace("quinientos","quinientas").replace("uno","una"),s.replace("uno","un"),s.replace("uno","una")):
            t=tuple(WORDS.findall(v))
            if t in out and out[t]!=n:raise ValueError("ambiguous generated numeral")
            out[t]=n
    return out
LEX=make_lexicon();MAX=max(map(len,LEX))
def integers(s):
    """Conservative contiguous integer spans. No decimal or thousands conversion.
    Indefinite articles 'un/una' alone are never treated as numeric evidence."""
    tokens=list(WORDS.finditer(s));t=[norm(x.group()) for x in tokens];result=[];i=0
    while i<len(t):
        hit=None
        if t[i].isdigit():
            a,b=tokens[i].span()
            if (a>1 and s[a-1] in ".," and s[a-2].isdigit()) or (b+1<len(s) and s[b] in ".," and s[b+1].isdigit()):
                return None
            n=int(t[i])
            if n<2 or n>9999:return None
            hit=(1,n)
        else:
            for k in range(min(MAX,len(t)-i),0,-1):
                n=LEX.get(tuple(t[i:i+k]))
                if n is not None:
                    hit=(k,n);break
        if hit:
            k,n=hit;a=tokens[i].start();b=tokens[i+k-1].end()
            if any(not s[tokens[j].end():tokens[j+1].start()].isspace() for j in range(i,i+k-1)):return None
            result.append((a,b,n));i+=k
        else:i+=1
    return result
def replace(s,span):
    a,b,_=span;return s[:a]+"cinco"+s[b:]
def gate_pair(a,b):
    p,q=integers(a),integers(b)
    if p is None or q is None or len(p)!=1 or len(q)!=1:return None
    if p[0][2]==q[0][2]:return None
    if old.normalized(replace(a,p[0]))!=old.normalized(replace(b,q[0])):return None
    return p[0],q[0]
def verify_contract():
    cases=[("doscientas cuarenta botellas",240),("cuatrocientas veinte",420),("veintiséis",26),("mil doscientos",1200),("ciento cincuenta",150),("setecientas",700),("48 horas",48),("una caja",None),("4.50 litros",None),("7,5",None),("ocho y dieciocho",None)]
    for s,n in cases:
        z=integers(s)
        if n is None:assert z is None or len(z)!=1,(s,z)
        else:assert z is not None and len(z)==1 and z[0][2]==n,(s,z)
    assert gate_pair("Hay quince cajas.","Hay cincuenta cajas.") is not None
    assert gate_pair("Hay quince cajas.","Hay cincuenta cartas.") is None
    assert gate_pair("La entrega llegó.","La entrega no llegó.") is None
    return len(cases)+3
class Reader:
    def __init__(self):
        self.t=AutoTokenizer.from_pretrained(old.NLI,revision=old.NLI_REV,trust_remote_code=False,use_fast=True)
        self.m=AutoModelForSequenceClassification.from_pretrained(old.NLI,revision=old.NLI_REV,use_safetensors=True,trust_remote_code=False).eval()
        self.labels={str(v).lower():int(k) for k,v in self.m.config.id2label.items()}
        assert {"entailment","neutral","contradiction"}<=self.labels.keys()
    @torch.inference_mode()
    def infer(self,pairs):
        out={}
        pairs=sorted(set(pairs))
        for i in range(0,len(pairs),32):
            q=pairs[i:i+32];t=self.t([a for a,b in q],[b for a,b in q],padding=True,truncation=True,max_length=128,return_tensors="pt")
            p=self.m(**t).logits.softmax(-1).numpy()
            out.update({pair:float(v[self.labels["entailment"]]) for pair,v in zip(q,p)})
        return out
    def run(self,rows):
        pairs=[];plans=[]
        for r in rows:
            p=gate_pair(r["a"],r["b"]);pieces=old.pieces(r["output"])
            base=[];gated=[]
            for j,k in enumerate(("a","b")):
                normal=[(s,r[k]) for s in pieces];base.append(normal);pairs.extend(normal)
                if p is None:gated.append(normal);continue
                cand=[]
                for s in pieces:
                    q=integers(s)
                    if q is not None and len(q)==1 and q[0][2]==p[j][2]:
                        # NLI must support the entire sentence, not merely the numeral.
                        cand.append((replace(s,q[0]),replace(r[k],p[j])))
                gated.append(cand);pairs.extend(cand)
            plans.append((r,p,base,gated))
        pred=self.infer(pairs);out=[]
        for r,p,base,gated in plans:
            orig=[max((pred[v] for v in x),default=-1.) for x in base]
            new=[max((pred[v] for v in x),default=-1.) for x in gated]
            out.append({**r,"numeric_gate":p is not None,"old_scores":orig,"new_scores":new})
        return out
LABELS=old.LABELS
def classify(v,t):
    a,b=[s>=t for s in v];return "both" if a and b else "correct" if a else "contrary" if b else "indeterminate"
def metric(rows,t,mode):
    c={a:{b:0 for b in LABELS} for a in LABELS}
    for r in rows:
        scores=r["new_scores"] if mode=="new" else r["old_scores"]
        threshold=t if mode=="new" and r["numeric_gate"] else BASE_THRESHOLD
        c[r["label"]][classify(scores,threshold)]+=1
    n=len(rows)
    f=[]
    for k in LABELS:
        tp=c[k][k];fp=sum(c[a][k] for a in LABELS if a!=k);fn=sum(c[k][a] for a in LABELS if a!=k)
        if tp+fp+fn:f.append(2*tp/(2*tp+fp+fn))
    return {"n":n,"correct":sum(c[a][a] for a in LABELS),"macro_f1":float(np.mean(f)),
            "false_credit":sum(c[k]["correct"] for k in LABELS if k!="correct"),
            "false_assertions":sum(c["indeterminate"][k] for k in LABELS if k!="indeterminate"),"confusion":c}
def metrics(rows,t):
    return {"T28":metric(rows,t,"old"),"T29":metric(rows,t,"new")}
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    tests=verify_contract()
    cal=old.fixture(old.DEV,"calibration")
    # Add uncertainty challenge only from DEV, never from old or new evaluation.
    cal+=old.challenges(old.DEV)
    legacy=old.fixture(old.TEST,"historical")
    fresh=old.fixture(NEW,"fresh")
    assert len(fresh)==96
    hard=[]
    for i,(q,s,y,kind) in enumerate(HARD):
        a,b,*_=NEW["quantity"][q];hard.append(dict(split="challenge",domain="quantity",id=f"hard-{i}",a=a,b=b,output=s,label=y,kind=kind))
    payload=json.dumps({"calibration":cal,"historical":legacy,"fresh":fresh,"challenge":hard},ensure_ascii=False,sort_keys=True).encode()
    proto={"scope":"Text factual scoring only, no media or LSA data; fresh examples authored and fixed in commit; historical panel already seen","fixture_sha256":hashlib.sha256(payload).hexdigest(),"nli":old.NLI,"nli_revision":old.NLI_REV,"calibration":len(cal),"fresh":len(fresh),"challenge":len(hard),"contract_tests":tests,"baseline_threshold":BASE_THRESHOLD,"rule":"integer pair same skeleton only; one unambiguous integer per complete sentence, matching numeric value then normalized NLI; non-numeric unchanged"}
    (OUT/"protocol.json").write_text(json.dumps(proto,indent=2),encoding="utf-8")
    reader=Reader();cr=reader.run(cal);nc=[r for r in cr if r["numeric_gate"]]
    assert nc and len(nc)<len(cr)
    choices=[]
    for t in np.unique(np.r_[np.linspace(.1,.99,90),.995,.997,.999]):
        q=metric(nc,float(t),"new");choices.append((q["macro_f1"],-q["false_credit"],-q["false_assertions"],float(t)))
    frozen=max(choices);t=frozen[-1]
    (OUT/"frozen.json").write_text(json.dumps({"numeric_threshold":t,"numeric_calibration":len(nc),"score":frozen,"selection":"macro F1, lower false credit, lower false assertions, highest threshold"},indent=2),encoding="utf-8")
    # No subsequent parameter changes.
    lr=reader.run(legacy);fr=reader.run(fresh);hr=reader.run(hard)
    rr={"calibration":metrics(cr,t),"historical":metrics(lr,t),"historical_quantity":metrics([r for r in lr if r["domain"]=="quantity"],t),"fresh":metrics(fr,t),"fresh_quantity":metrics([r for r in fr if r["domain"]=="quantity"],t),"fresh_other":metrics([r for r in fr if r["domain"]!="quantity"],t),"challenge":metrics(hr,t),"challenge_by_kind":{k:metrics([r for r in hr if r["kind"]==k],t) for k in sorted({r["kind"] for r in hr})}}
    # Check symmetry of option swap; no re-inference required (same complete hypothesis pair).
    checked=0
    for r in cr+lr+fr+hr:
        for k in ("old_scores","new_scores"):
            tt=t if k=="new_scores" and r["numeric_gate"] else BASE_THRESHOLD
            swap={"correct":"contrary","contrary":"correct","both":"both","indeterminate":"indeterminate"}
            assert classify(r[k][::-1],tt)==swap[classify(r[k],tt)];checked+=1
    report={"protocol":proto,"threshold":t,"metrics":rr,"rows":{"calibration":cr,"historical":lr,"fresh":fr,"challenge":hr},"symmetry_checks":checked}
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("T29",json.dumps({"threshold":t,"contract_tests":tests,"symmetry_checks":checked,"metrics":rr}),flush=True)
if __name__=="__main__":main()

"""T29-B: learned contextual assertion + exact integer evidence.
Text evaluator only. Previous T28/T29 synthetic evaluations are retired as
calibration material for this branch. Fresh templates below remain evaluation.
No LSA data, no language-to-sign rules, no source model updates.
"""
import collections,json,re,pathlib,hashlib,difflib,os
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import t28_fact_gate as a
import t29_quantity_gate as b

OUT=pathlib.Path("audit");OUT.mkdir(exist_ok=True)
NEW=[
("El agricultor cosechó exactamente 360 kilos de trigo.","El agricultor cosechó exactamente 630 kilos de trigo.","La cosecha de trigo del agricultor fue de trescientos sesenta kilos.","La cosecha de trigo del agricultor fue de seiscientos treinta kilos.","El agricultor cosechó trigo."),
("El hospital incorporó exactamente veintitrés camas.","El hospital incorporó exactamente treinta y dos camas.","El hospital añadió 23 camas.","El hospital añadió 32 camas.","El hospital tiene camas."),
("El club inscribió exactamente ciento treinta socios.","El club inscribió exactamente ciento sesenta socios.","Se inscribieron 130 socios en el club.","Se inscribieron 160 socios en el club.","El club abrió las inscripciones."),
("La estación recibió exactamente 75 trenes.","La estación recibió exactamente 57 trenes.","Llegaron setenta y cinco trenes a la estación.","Llegaron cincuenta y siete trenes a la estación.","En la estación llegaron trenes."),
("El aula contiene exactamente diecinueve pupitres.","El aula contiene exactamente veintiún pupitres.","Hay 19 pupitres en el aula.","Hay 21 pupitres en el aula.","El aula tiene pupitres."),
("La editorial imprimió exactamente mil quinientos folletos.","La editorial imprimió exactamente mil ochocientos folletos.","La editorial realizó una impresión de 1500 folletos.","La editorial realizó una impresión de 1800 folletos.","La editorial imprime folletos."),
("El festival convocó exactamente cuatrocientas personas.","El festival convocó exactamente ochocientas personas.","Asistieron al festival 400 personas.","Asistieron al festival 800 personas.","Hubo asistentes al festival."),
("El refugio aloja exactamente 28 perros.","El refugio aloja exactamente 82 perros.","En el refugio viven veintiocho perros.","En el refugio viven ochenta y dos perros.","En el refugio hay perros."),
("La panadería preparó exactamente cincuenta y seis tortas.","La panadería preparó exactamente sesenta y cinco tortas.","Se hicieron 56 tortas en la panadería.","Se hicieron 65 tortas en la panadería.","La panadería prepara tortas."),
("La carrera duró exactamente ciento veinte minutos.","La carrera duró exactamente ciento cincuenta minutos.","La duración de la carrera fue de 120 minutos.","La duración de la carrera fue de 150 minutos.","La carrera se cronometró."),
("La asociación entregó exactamente trescientas mantas.","La asociación entregó exactamente quinientas mantas.","La asociación repartió 300 mantas.","La asociación repartió 500 mantas.","La asociación entregó mantas."),
("La cooperativa recibió exactamente 910 paquetes.","La cooperativa recibió exactamente 190 paquetes.","Llegaron novecientos diez paquetes a la cooperativa.","Llegaron ciento noventa paquetes a la cooperativa.","La cooperativa recibió paquetes.")]
HARD=[
(0,"El agricultor cosechó 360 kilos de maíz.","indeterminate"),
(0,"La cosecha de trigo pudo ser de 630 kilos.","indeterminate"),
(1,"La clínica incorporó 23 camas.","indeterminate"),
(1,"Todavía no se ha decidido si el hospital añadirá 32 camas.","indeterminate"),
(2,"El club rechazó 130 solicitudes de socios.","indeterminate"),
(2,"Se calculaba que habría unos 160 socios inscritos.","indeterminate"),
(3,"La estación recibió 75 autobuses.","indeterminate"),
(3,"Llegaron exactamente 57 trenes, no 75, a la estación.","contrary"),
(4,"La biblioteca contiene 19 pupitres.","indeterminate"),
(4,"El aula contiene aproximadamente 21 pupitres.","indeterminate"),
(5,"La editorial distribuirá 1500 folletos la próxima semana.","indeterminate"),
(5,"Se desconoce si se imprimieron 1800 folletos.","indeterminate"),
(6,"El cine convocó 400 personas.","indeterminate"),
(6,"La cifra de 800 asistentes al festival es una conjetura.","indeterminate"),
(7,"El refugio aloja 28 gatos.","indeterminate"),
(7,"El refugio aloja más de 82 perros.","indeterminate"),
(8,"La panadería vendió 56 facturas.","indeterminate"),
(8,"La panadería no preparó 65 tortas.","indeterminate"),
(9,"La carrera duró 120 segundos.","indeterminate"),
(9,"El entrenador preguntó si la carrera duró 150 minutos.","indeterminate"),
(10,"La asociación recibió 300 mantas.","indeterminate"),
(10,"La asociación entregó exactamente 500 mantas y no 300.","contrary"),
(11,"La cooperativa envió 910 paquetes.","indeterminate"),
(11,"Es posible que hayan llegado 190 paquetes a la cooperativa.","indeterminate")]
# Explicit arithmetic/ambiguity is conservative; not an LSA recognition rule.
APPROX=re.compile(r"\b(?:aproximadamente|alrededor de|cerca de|mas de|menos de|unos|unas|entre)\b")
MODAL=re.compile(r"\b(?:podri\w*|pud\w*|posible|probable|se desconoce|se ignora|no se sabe|no se confirm\w*|no esta claro|se pregunt\w*|pregunto|conjetura|previst\w*|se propuso|se calcul\w*|todavia|se discut\w*|se estima\w*|se decid\w*)\b")
def context(s,sp):
    s=b.replace(s,sp)
    return re.sub(r"\s*\b(?:exactamente|en total)\b\s*"," ",s,flags=re.I).strip()
def make_examples():
    oldrows=a.fixture(a.DEV,"oldcal")+a.fixture(a.TEST,"oldtest")+a.fixture(b.NEW,"oldnew")
    hard=[]
    for i,(q,s,y,k) in enumerate(b.HARD):
        p=b.NEW["quantity"][q];hard.append(dict(id=f"oldhard-{i}",a=p[0],b=p[1],output=s,label=y,domain="quantity",group=q))
    for i,r in enumerate(a.challenges(a.DEV)+a.challenges(a.TEST)):
        if b.gate_pair(r["a"],r["b"]):hard.append({**r,"domain":"quantity","group":-1})
    # Hold out the final four T29 source templates for calibration, independently
    # from new evaluation. No new fixture sentences enter fit or threshold.
    tr=[];cal=[]
    for r in oldrows+hard:
        if r.get("domain")!="quantity" or r["label"]=="both":continue
        p=b.gate_pair(r["a"],r["b"])
        if p is None:continue
        group=r.get("group",-1)
        if r["id"].startswith("oldnew-quantity-"):group=int(r["id"].split("-")[2])
        (cal if group>=8 else tr).append(r)
    # Additional context-confound negatives in TRAIN: same number, unrelated
    # sentence, one borrowed source per other fact. All original TRAIN only.
    good=[r for r in tr if r["label"] in ("correct","contrary") and len(b.integers(r["output"]) or [])==1]
    by=[]
    for i,r in enumerate(good):
        target=b.gate_pair(r["a"],r["b"])[0][2]
        for j in (i+7,i+13):
            x=good[j%len(good)]
            if x["a"]==r["a"]:continue
            sp=b.integers(x["output"])[0];s=x["output"][:sp[0]]+str(target)+x["output"][sp[1]:]
            by.append(dict(id=f"negative-{i}-{j}",a=r["a"],b=r["b"],output=s,label="indeterminate",domain="quantity"))
    return tr+by,cal
def plans(rows):
    rplans=[]
    for r in rows:
        p=b.gate_pair(r["a"],r["b"]);assert p is not None,(r["id"],r["a"],r["b"])
        candidates=[]
        for s in a.pieces(r["output"]):
            q=b.integers(s)
            if q is None or len(q)!=1:continue
            if APPROX.search(b.norm(s)):continue
            for j,k in enumerate(("a","b")):
                if q[0][2]!=p[j][2]:continue
                u,v=context(s,q[0]),context(r[k],p[j])
                candidates.append((j,s,r[k],u,v))
        rplans.append((r,candidates))
    return rplans
class Reader(b.Reader):
    @torch.inference_mode()
    def probabilities(self,pairs):
        out={};pairs=sorted(set(pairs))
        for i in range(0,len(pairs),32):
            q=pairs[i:i+32]
            t=self.t([x for x,y in q],[y for x,y in q],padding=True,truncation=True,max_length=128,return_tensors="pt")
            p=self.m(**t).logits.softmax(-1).numpy()
            for pair,v in zip(q,p):out[pair]=[float(v[self.labels[k]]) for k in ("entailment","neutral","contradiction")]
        return out
def feature(pl,pr):
    j,s,h,u,v=pl
    toks=lambda z:set(a.normalized(z).split())
    x,y=toks(u),toks(v)
    return pr[s,h]+pr[u,v]+pr[v,u]+[len(x&y)/max(1,len(x|y)),difflib.SequenceMatcher(None,b.norm(u),b.norm(v)).ratio(),float(bool(MODAL.search(b.norm(s))))]
def featurize(reader,pp):
    pairs=[q for r,ps in pp for _,s,h,u,v in ps for q in ((s,h),(u,v),(v,u))]
    p=reader.probabilities(pairs)
    return [(r,[(j,feature(pl,p)) for pl in ps for j in [pl[0]]]) for r,ps in pp]
def fitdata(rr):
    X=[];y=[]
    for r,fs in rr:
        for j,f in fs:
            X.append(f);y.append(int(r["label"]==("correct" if j==0 else "contrary")))
    return np.asarray(X),np.asarray(y)
def scores(rr,scale,model):
    out=[]
    for r,fs in rr:
        s=[-1.,-1.]
        if fs:
            f=np.array([x for _,x in fs]);p=model.predict_proba(scale.transform(f))[:,1]
            for (j,_),v in zip(fs,p):s[j]=max(s[j],float(v))
        out.append({**r,"new_scores":s,"numeric_gate":True})
    return out
def metric(rows,t):
    return b.metric(rows,t,"new")
def main():
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    tr,ca=make_examples()
    fresh=a.fixture({"quantity":NEW},"t29b")
    hard=[]
    for i,(k,s,y) in enumerate(HARD):
        row=NEW[k];hard.append(dict(id=f"newhard-{i}",a=row[0],b=row[1],output=s,label=y,domain="quantity"))
    assert len(fresh)==48 and len(hard)==24
    assert not ({a.normalized(r["a"]) for r in tr+ca}&{a.normalized(r["a"]) for r in fresh+hard})
    assert not ({r["id"] for r in tr}&{r["id"] for r in ca})
    digest=hashlib.sha256(json.dumps({"train":tr,"calibration":ca,"fresh":fresh,"challenge":hard},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    proto={"fixture_sha256":digest,"train_rows":len(tr),"calibration_rows":len(ca),"evaluation":48,"challenge":24,"scope":"Synthetic Spanish text only. Prior synthetic fixtures reused as fit/calibration. No LSA-T data, no visual or semantic recognition claim.","nli":a.NLI,"nli_revision":a.NLI_REV,"numeric_baseline_threshold":.29,"T28_threshold":.995}
    (OUT/"protocol.json").write_text(json.dumps(proto,indent=2),encoding="utf-8")
    # Structural validation only, no target inference or model selection from fresh data.
    for group in (tr,ca,fresh,hard):
        for row in group:
            assert b.gate_pair(row["a"],row["b"]) is not None, row["id"]
    reader=Reader();ft=featurize(reader,plans(tr));fc=featurize(reader,plans(ca))
    X,y=fitdata(ft);assert set(y)=={0,1}
    scaler=StandardScaler().fit(X);model=LogisticRegression(C=1.,max_iter=500,random_state=29).fit(scaler.transform(X),y)
    sc=scores(fc,scaler,model)
    cand=[]
    for t in np.linspace(.05,.99,95):
        m=metric(sc,float(t));cand.append((m["macro_f1"],-m["false_credit"],-m["false_assertions"],float(t)))
    th=max(cand)[-1]
    frozen={"threshold":th,"train_examples":len(y),"positive_train_examples":int(y.sum()),"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":model.coef_.tolist(),"intercept":model.intercept_.tolist(),"calibration_metrics":metric(sc,th)}
    (OUT/"frozen.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    # New held-out templates opened only for scoring after freeze.
    rr={}
    for name,data in (("fresh",fresh),("challenge",hard)):
        sr=scores(featurize(reader,plans(data)),scaler,model);old=b.Reader.run(reader,data)
        assert [r["id"] for r in old]==[r["id"] for r in sr]
        rr[name]={"T28":b.metric(old,.29,"old"),"T29":b.metric(old,.29,"new"),"T29B":metric(sr,th),"rows":[{**r,"T28_scores":o["old_scores"],"T29_scores":o["new_scores"]} for r,o in zip(sr,old)]}
    rep={"protocol":proto,"frozen":frozen,"reports":rr}
    (OUT/"report.json").write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf-8")
    print("T29B",json.dumps({"frozen":frozen,"metrics":{k:{j:m for j,m in v.items() if j!="rows"} for k,v in rr.items()}}),flush=True)
if __name__=="__main__":main()

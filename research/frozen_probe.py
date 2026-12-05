"""A frozen T116 readout: individual video preferences and external text contrast capacity."""
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import time

import numpy as np
import t116_causal_relational as model
import t122_pair_first_transfer as reserve
from t116_target_audit import exact_audit

native, original, catalog = model.n, model.prev, model.b.cat
ROOT = pathlib.Path(__file__).resolve().parent
EPS = 1e-8


def emit(stage, **fields):
    print("FIDELITY " + json.dumps(dict(stage=stage, **fields), sort_keys=True, allow_nan=False), flush=True)


def signature(rows):
    return model.b.H("\n".join(row["id"] for row in rows))


def load_annotations():
    # The publisher distributes one CSV. Discard test rows before reading their text or resolving assets.
    import csv
    import io
    data = catalog.get(catalog.SOURCE["lsat"]["annotations"], 24*1024*1024)
    sha = hashlib.sha256(data).hexdigest()
    assert sha == json.loads((catalog.CAT/"audit.json").read_text())["lsat"]["annotations_sha256"]
    rows = []
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        if row["split"] not in ("train", "dev"):
            continue
        row["id"] = catalog.safe_id(row["id"])
        row["pose_url"] = catalog.url_t(row["pose_file"], "pose")
        rows.append(row)
    return rows, sha


def external_capability(vocab):
    probes = [
        ("15", "day", "¿Es el diecisiete de febrero o el veinticuatro de febrero?", "¿Es el dieciocho de febrero o el veinticuatro de febrero?"),
        ("15", "month", "¿Es el diecisiete de febrero o el veinticuatro de febrero?", "¿Es el diecisiete de marzo o el veinticuatro de marzo?"),
        ("15", "illocution", "¿Es el diecisiete de febrero o el veinticuatro de febrero?", "Es el diecisiete de febrero o el veinticuatro de febrero."),
        ("16", "owner", "¿Tu tarjeta está deteriorada o caducada?", "¿Mi tarjeta está deteriorada o caducada?"),
        ("16", "condition", "¿Tu tarjeta está deteriorada o caducada?", "¿Tu tarjeta está deteriorada o bloqueada?"),
        ("16", "illocution", "¿Tu tarjeta está deteriorada o caducada?", "Tu tarjeta está deteriorada o caducada."),
        ("17", "negative", "¿Te identificás o no te representa?", "¿Te identificás o te representa?"),
        ("17", "argument", "¿Te identificás o no te representa?", "¿Me identifico o no me representa?"),
        ("17", "illocution", "¿Te identificás o no te representa?", "Te identificás o no te representa."),
    ]
    for example, kind, faithful, foil in probes:
        a, b = original.targets([{"text": faithful}, {"text": foil}], vocab)
        emit("external_text", example=example, contrast=kind, changed_factors=int(np.count_nonzero(a != b)),
             faithful_factors=int(a.sum()), external_video_scored=False)


def recover(row):
    result = native.acquire(row)
    if result[0] is None:
        result = native.acquire(row)
    return result


def acquire(rows):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as workers:
        results = dict(zip([r["id"] for r in rows], workers.map(recover, rows)))
    receipt = model.b.H("\n".join(k + ":" + str(v[2]) for k,v in sorted(results.items())))
    emit("download", selected=len(rows), read=sum(v[0] is not None for v in results.values()),
         admitted=sum(model.old.valid(native.fixed(v)) for v in results.values()), bytes=sum(v[3] for v in results.values()),
         sha256=receipt, errors=dict(collections.Counter(v[4] for v in results.values() if v[4])))
    return results


def fit(train, bank, vocab):
    seq = [native.local(*native.transformed(bank[row["id"]], "original", row["id"])) for row in train]
    projection = native.init_projection(seq)
    encoded = [native.encode_local(q, projection) for q in seq]
    P, C, bias = model.p.fit(*native.pad(encoded), original.targets(train, vocab))
    sha = model.old.digest(np.concatenate([q.ravel() for q in (P,C,bias)]))
    return projection, (P,C,bias), sha


def logits(rows, sources, mode, bank, projection, params):
    start = time.perf_counter()
    seq = []
    for row, source in zip(rows, sources):
        x, m, fps = native.transformed(bank[source["id"]], mode, row["id"])
        seq.append(native.encode_local(native.local(x,m,fps), projection))
    P, C, bias = params
    result = native.forward(*native.pad(seq), P, C)[0] + bias
    return result, 1000*(time.perf_counter()-start)


def summarize(margins):
    z=np.asarray(margins, dtype=float).reshape(-1,2)
    w = z > EPS
    ties = np.abs(z) <= EPS
    joint = z.sum(1)
    return dict(pairs=len(z), joint=int((joint>EPS).sum()), joint_ties=int((np.abs(joint)<=EPS).sum()),
                clips=z.size, correct=int(w.sum()), reciprocal=int(w.all(1).sum()),
                both_wrong=int((z < -EPS).all(1).sum()), ties=int(ties.sum()),
                conditional=float(w.sum()/(~ties).sum()) if (~ties).any() else None,
                coverage=float((~ties).mean()) if ties.size else None)


def evaluate(panel, bank, vocab, projection, params):
    groups = collections.defaultdict(list)
    for group, pairs in panel:
        groups[group] = [(a,b) for a,b in pairs if all(model.old.valid(native.fixed(bank[r["id"]])) for r in (a,b))]
    rows = [r for pairs in groups.values() for pair in pairs for r in pair]
    if not rows:
        return emit("no_admitted_pairs")
    truth = original.targets(rows, vocab)
    delta = truth[::2] - truth[1::2]
    codes = [model.b.H(g)[:16] for g,pp in groups.items() for _ in pp]
    swaps = [q for pp in groups.values() for i in range(len(pp)) for q in pp[(i+1)%len(pp)]]
    emit("admission", reserved=sum(len(pp) for _,pp in panel), admitted=len(delta),
         distinct=int(np.any(delta!=0, axis=1).sum()), clips_with_factors=int(truth.any(1).sum()),
         groups={model.b.H(g)[:16]:len(p) for g,p in groups.items()})
    for mode in native.MODES:
        swapped = mode=="wrong_video"
        sources = swaps if swapped else rows
        o, ms = logits(rows, sources, mode, bank, projection, params)
        marg = np.column_stack(((o[::2]*delta).sum(1), -(o[1::2]*delta).sum(1)))
        if swapped:
            # A single-pair recording cannot supply a wrong pair.
            for i in range(len(marg)):
                if rows[2*i]["id"]==sources[2*i]["id"]:
                    marg[i] = 0
        groups_out = {g:summarize(marg[np.asarray(codes)==g]) for g in sorted(set(codes))}
        # Threshold >=0 is historical; raw blank can still return a learned bias.
        pred=o>=0
        y=truth>0
        order=np.argsort(-o,axis=1,kind="stable")
        tp=(pred&y).sum(0); fp=(pred&~y).sum(0); fn=(~pred&y).sum(0)
        valid=y.any(0)
        f1=float(np.mean(2*tp[valid]/np.maximum(1,(2*tp+fp+fn)[valid]))) if valid.any() else None
        hit=[int(np.take_along_axis(y,order[:,:k],axis=1).any(1).sum()) for k in (1,3,5)]
        emit("evaluation",mode=mode,**summarize(marg),groups=groups_out, factor_hits=hit,
             factor_f1=f1, factor_counts=[[int(a),int(b),int(c)] for a,b,c in zip(tp,fp,fn)] if mode=="original" else None,
             pair_counts_in_reserved_bank=sum(len(pp) for _,pp in panel), batch_feature_and_model_ms=ms,
             outcomes=[list(map(int,row)) for row in np.sign(np.where(np.abs(marg)<=EPS,0,marg))])
    emit("decision", promotion=False, independent_video_annotations_scored=0, translation_metrics_applicable=False)


def main():
    start=time.perf_counter()
    rows, annotation_hash = load_annotations()
    train, _, historical, _ = model.select([r for r in rows if r["split"]=="train"])
    old_validation=[r for _,pairs in historical for pair in pairs for r in pair]
    evidence=json.loads((ROOT/"T117_T116_MEASURED.json").read_text())["records"]
    by_stage=lambda stage: next(r for r in evidence if r["stage"]==stage)
    assert signature(train+old_validation)==by_stage("selection")["selection_sha256"]
    # Rebuild T122 reservation, using metadata only. T122's four-group gate remains in force for confirmation.
    reserve.choose(rows)
    panel=list(reserve.RESERVED)
    val=[r for _,pp in panel for pair in pp for r in pair]
    pair_hash=model.b.H("\n".join(a["id"]+"|"+b["id"] for _,pp in panel for a,b in pp))
    prereg=json.loads((ROOT/"T123_T122_BLOCKED_PREREG.json").read_text())["protocol"]
    assert pair_hash==prereg["pair_hash"]
    assert not {r["video_ref"] for r in train}&{r["video_ref"] for r in val}
    emit("reservation", train=len(train),historical_validation_fetched=0,dev_pairs=len(val)//2,
         recordings=len(panel),pair_hash=pair_hash,annotation_hash=annotation_hash,official_test=0)
    train_bank=acquire(train)
    train=[r for r in train if model.old.valid(native.fixed(train_bank[r["id"]]))]
    vocab=original.vocab(train)
    vocab_hash=model.b.H(json.dumps(vocab,ensure_ascii=False))
    emit("vocabulary",train_clips=len(train),n=len(vocab),sha256=vocab_hash)
    if vocab_hash!=by_stage("targets")["vocab_sha256"] or len(train)!=by_stage("acquisition")["train_clips"]:
        raise RuntimeError("Frozen training data/target mismatch before evaluation")
    emit("text_target_train", **exact_audit(train,vocab,original.targets))
    external_capability(vocab)
    projection,params,sha=fit(train,train_bank,vocab)
    reference=next(r["weights_sha256"] for r in evidence if r.get("kind")=="scratch" and "weights_sha256" in r)
    emit("fit",sha256=sha,reference_sha256=reference,byte_identical=sha==reference)
    if sha!=reference:
        # BLAS microarchitecture can change bytes: label the replica and measure its original behavior separately.
        hist_bank=acquire(old_validation)
        hist=[(g,pp) for g,pp in historical if sum(all(model.old.valid(native.fixed(hist_bank[r["id"]])) for r in pair) for pair in pp)>=2]
        hist_rows=[q for _,pp in hist for pair in pp if all(model.old.valid(native.fixed(hist_bank[r["id"]])) for r in pair) for q in pair]
        h,_=logits(hist_rows,hist_rows,"original",hist_bank,projection,params)
        d=original.targets(hist_rows,vocab)
        wins=int((np.sum((h[::2]-h[1::2])*(d[::2]-d[1::2]),1)>EPS).sum())
        emit("historical_parity",pairs=len(h)//2,wins=wins,byte_identical=False)
        if (len(h)//2,wins)!=(47,34):
            raise RuntimeError("Historical comparator did not reproduce; development panel kept closed")
    bank=acquire(val)
    evaluate(panel,bank,vocab,projection,params)
    emit("done",seconds=time.perf_counter()-start,peak_rss_kib=model.b.resource.getrusage(model.b.resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    main()

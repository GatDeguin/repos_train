"""T52: matched CE versus CE plus common-mask source contrast, historical CAL.

No DEV/TEST acquisition receipt, geometry or prediction is loaded. The complete
public annotation file is downloaded and parsed, but only whitelisted FIT/CAL
targets are used in fitting, selection, prediction or evaluation. This is not
a claim that the bytes of other annotation rows were never read.
No promotion is possible from this run. Private text/weights leave encrypted.
"""
import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
import collections
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import pathlib
import platform
import resource
import sys
import tempfile
import time
import zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
import sentencepiece as spm
import sacrebleu
import t50_fit_probe as base
import t51_features as visual
import t51_direct_translation as prior
import t52_pairs as pairing
import t52_private_envelope as envelope
import t42_reference as reference

source, old, data = base.source, base.old, base.data
OUT = pathlib.Path("audit_t52")
P41, P42 = pathlib.Path("t41_frozen"), pathlib.Path("t42_frozen")
SEEDS, MODES = (511203, 511204), ("relation", "raw", "nuisance")
ARMS = ("ce", "contrast")
RANK_TOLERANCE = 1e-6
CONTRAST_WEIGHT = 1.0
PRIOR_SOURCE_SHA = "9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f"
PRIOR_FEATURES_SHA = "2787be1a790ad6708b0a2b9f7959120fd201af330feaa093b36940fe273790d7"
PRIOR_SELECTION_SHA = "0f343b60014e4530c1cd0a82c30ef47f4954e6b11ef8c7821a9f3f7d2f6ba66d"
PRIOR_SCHEDULE_SHA = "0246b41f316102ed15cd91ff8478c77ccc96269cc61ac32d450e9966f6bc6a87"
PRIOR_TOKENIZER_SHA = "26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af"
EPOCHS, BATCH = 12, 32
CONDITIONS = ("original", "zero", "static", "shuffle", "mask_shuffle", "reverse", "wrong_source", "blank")
PAD, BOS, EOS = 0, 1, 2
BASE_SOURCE_SHA = "6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35"
PIN41 = {
    "SHA256SUMS.json": "9da26b0c215d3e9c4c3f5fac4e5254364cdfe2f40b5dee84f46cd9911d40202d",
    "protocol.json": "c60d3460165384e653a0f3bb4f0babab2e9c965db5f712f5ca5d4dc7dbdfbdd9",
    "frozen.json": "2c20970275ef52e489f2bea46563dd90abb4348e99691ee7be03ae8656b5ccf7",
    "fit_acquisition.json": "1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd",
}
PIN42 = {
    "SHA256SUMS.json": "f2a60582db3f2125bab7326aa093cf006097924338a337f6d9b75849e78bb6d8",
    "protocol.json": "5b4b4b75bbeb904b46550f53763711989d6e9c113f4d7fb489f615168adb3094",
    "frozen.json": "fb794d28c8b06a6526cc4c69ed9140291a09d773aae444ef2b491518e7d63621",
    "cal_acquisition.json": "e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24",
    "text.model": "3e32161916a925fa12852355d779b072041ab8e4821f318438518ea114eb17a8",
    "visual.safetensors": "6d7e6459ef65a094753a779d6746ec09de002073da5627b6eb6f91dcd79339ba",
    "language.safetensors": "680f517f57c48cb70fdfa7a6e224da371051ee1b5dbb1ab072bf0b9a182ace4a",
}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def dump(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def emit(tag, value):
    print(tag, json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def failure_record(exc, phase):
    # Exception messages can contain corpus text or transport URLs. Never emit them.
    return {"phase":phase,"exception_class":type(exc).__name__,
            "exception_repr_sha256":sha(repr(exc).encode("utf-8")),
            "promoted":False,"test_opened":False,"dev_opened":False}


def export_private(status):
    # OUT contains receipts/reports/models only. The coordinate cache is a separate
    # directory and is never added, recursively traversed, or exported here.
    OUT.mkdir(exist_ok=True)
    dump("export_status.json",{"status":status,"cache_exported":False,
         "scope":"private encrypted evidence; partial failures are not completed experiments"})
    dump("SHA256SUMS.json",{p.name:sha(p.read_bytes()) for p in OUT.iterdir()
                            if p.is_file() and p.name!="SHA256SUMS.json"})
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file():z.writestr(path.name,path.read_bytes())
    public=pathlib.Path("requests/t50_recipient_public.pem").read_bytes()
    meta,chunks=envelope.pack(archive.getvalue(),public)
    envelope.emit_envelope(meta,chunks)
    emit("T52_TRANSFER",{"status":status,"artifact_sha256":meta["plaintext_sha256"],
                        "artifact_bytes":meta["plaintext_bytes"],"cache_exported":False})
    return meta


def entrypoint():
    try:
        result=main()
    except Exception as exc:
        failure=failure_record(exc,"experiment")
        emit("T52_FAILURE",failure)
        try:
            OUT.mkdir(exist_ok=True);dump("failure.json",failure)
            export_private("partial_failure")
        except Exception as transfer_exc:
            emit("T52_FAILURE",failure_record(transfer_exc,"partial_export"))
        return 1
    try:
        meta=export_private("complete")
    except Exception as exc:
        # A failed/oversized envelope gets no second emission or plaintext fallback.
        emit("T52_FAILURE",failure_record(exc,"complete_export"))
        return 1
    emit("T52_COMPLETE",{**result,"artifact_sha256":meta["plaintext_sha256"],
                         "artifact_bytes":meta["plaintext_bytes"]})
    return 0


def verify_parent(directory, pins):
    # Deliberate allowlist: never open the parent DEV acquisition receipts.
    for name, digest in pins.items():
        assert sha((directory/name).read_bytes()) == digest, "parent hash mismatch: "+name
    manifest = read(directory/"SHA256SUMS.json")
    for name, digest in pins.items():
        if name != "SHA256SUMS.json":
            assert manifest[name] == digest
    assert read(directory/"frozen.json")["protocol_sha256"] == pins["protocol.json"]


def train_tokenizer(texts, vocab=1024, hard_limit=True):
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(texts), model_writer=buffer,
        model_type="bpe", vocab_size=vocab, hard_vocab_limit=hard_limit,
        pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=3,
        character_coverage=1.0, byte_fallback=True, normalization_rule_name="identity",
        split_digits=True, shuffle_input_sentence=False, num_threads=1,
        max_sentence_length=65536, minloglevel=2)
    binary = buffer.getvalue()
    sp = spm.SentencePieceProcessor(model_proto=binary)
    assert (sp.pad_id(),sp.bos_id(),sp.eos_id(),sp.unk_id()) == (PAD,BOS,EOS,3)
    return sp, binary


def roundtrip(sp, refs, ids, stage):
    lengths = []
    for cid, text in zip(ids, refs):
        encoded = sp.encode(text, out_type=int)
        assert sp.decode(encoded) == text, "tokenizer roundtrip failed at "+stage+" ID "+cid
        assert sp.unk_id() not in encoded, "tokenizer UNK at "+stage+" ID "+cid
        lengths.append(len(encoded)+1)  # Target tokens, including EOS, excluding BOS.
    return {"clips": len(ids), "exact": len(ids), "unk_tokens": 0,
            "target_tokens_including_eos": sum(lengths), "maximum_target_tokens": max(lengths)}


def sample_sources(receipts):
    native, ledger = {}, {}
    for cid, rec in receipts.items():
        path = source.CACHE/(rec["sha256"]+".npz")
        assert sha(path.read_bytes()) == rec["cache_sha256"]
        with np.load(path, allow_pickle=False) as z:
            native[cid], ledger[cid] = visual.sampled_arrays(z["x"], z["mask"], float(z["fps"]), float(z["duration"]))
    return native, ledger


def target_batch(sequences, indices):
    # Pad only to this batch's longest complete BOS + target + EOS. No truncation.
    return nn.utils.rnn.pad_sequence([sequences[i] for i in indices], batch_first=True, padding_value=PAD)


@torch.inference_mode()
def token_stats(net, x, targets, detailed=False):
    net.eval()
    count = loss = 0
    hits = np.zeros(3, dtype=np.int64)
    tp = np.zeros(net.out.out_features, dtype=np.int64)
    actual = np.zeros_like(tp); predicted = np.zeros_like(tp)
    for start in range(0, len(x), BATCH):
        indices = list(range(start, min(len(x), start+BATCH)))
        y = target_batch(targets, indices)
        logits = net(x[indices], y[:, :-1]); gold = y[:, 1:]
        valid = gold != PAD
        top = logits.topk(5, -1).indices
        for j,k in enumerate((1,3,5)):
            hits[j] += int(((top[..., :k] == gold[..., None]).any(-1) & valid).sum())
        count += int(valid.sum())
        loss += float(F.cross_entropy(logits.flatten(0,1), gold.flatten(), ignore_index=PAD, reduction="sum"))
        if detailed:
            g = gold[valid].numpy(); pred = top[..., 0][valid].numpy()
            actual += np.bincount(g, minlength=len(tp)); predicted += np.bincount(pred, minlength=len(tp))
            tp += np.bincount(g[g == pred], minlength=len(tp))
    result = {"tokens_including_eos": count, "nll": loss/count,
              "top1": int(hits[0]), "top3": int(hits[1]), "top5": int(hits[2]),
              "top1_rate":float(hits[0]/count),"top3_rate":float(hits[1]/count),"top5_rate":float(hits[2]/count),
              "scope": "Teacher-forced subword prediction; not sign/translation Top-k. Not comparable across tokenizer vocabularies."}
    if detailed:
        denom = actual+predicted; active = denom > 0
        f1 = np.divide(2*tp, denom, out=np.zeros_like(tp,dtype=float), where=active)
        result["macro_f1_active_tokens"] = float(f1[active].mean())
        result["by_token_id"] = {str(i): {"support": int(actual[i]),"predicted": int(predicted[i]),"tp": int(tp[i]),"f1":float(f1[i])} for i in np.where(active)[0]}
    return result


def original_ce(logits, gold):
    """Exact T51 CE normalization: summed non-PAD NLL / all real tokens."""
    nt = int((gold != PAD).sum())
    if nt < 1:
        raise ValueError("empty complete target batch")
    summed = F.cross_entropy(logits.flatten(0, 1), gold.flatten(), ignore_index=PAD, reduction="sum")
    return summed / nt, summed, nt


def mean_target_nll(logits, gold):
    """One NLL per anchor, including EOS and excluding all trailing PADs."""
    valid = gold != PAD
    counts = valid.sum(1)
    if not bool((counts > 0).all()):
        raise ValueError("contrast target without an EOS/real token")
    losses = F.cross_entropy(logits.transpose(1, 2), gold, ignore_index=PAD, reduction="none")
    return losses.sum(1) / counts


def source_contrast(net, positive, negative, y):
    # Both forwards see the complete same teacher-forced target/prefix and EOS.
    # Net has no dropout/BatchNorm: identical nuisance features yield the same
    # logits and cancelling contrast gradients without special-case handling.
    n = len(positive)
    paired = torch.cat((positive, negative), 0)
    inputs = torch.cat((y[:, :-1], y[:, :-1]), 0)
    logits = net(paired, inputs)
    pos = mean_target_nll(logits[:n], y[:, 1:])
    neg = mean_target_nll(logits[n:], y[:, 1:])
    return F.softplus(pos-neg).mean(), pos, neg


def train_model(seed, arm, mode, fit_x, cal_x, fit_y, cal_y, agenda, vocab,
                pair_positive=None, pair_negative=None):
    if arm not in ARMS or ((arm == "contrast") != (pair_positive is not None and pair_negative is not None)):
        raise ValueError("arm/pair inputs do not match the predeclared objective")
    torch.manual_seed(seed)
    net = base.Net(vocab)
    initial = sha(b"".join(v.detach().numpy().tobytes() for v in net.state_dict().values()))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.004)
    best, history = None, []
    started = time.perf_counter()
    for epoch, batches in enumerate(agenda, 1):
        net.train(); total_loss = 0.; total_tokens = 0; pair_sum = 0.; pair_count = 0
        for indices in batches:
            y = target_batch(fit_y, indices)
            logits = net(fit_x[indices], y[:, :-1]); gold = y[:, 1:]
            ce, summed, nt = original_ce(logits, gold)
            loss = ce
            if arm == "contrast":
                extra, _pos, _neg = source_contrast(net, pair_positive[indices], pair_negative[indices], y)
                loss = ce + CONTRAST_WEIGHT*extra
                pair_sum += float(extra.detach())*len(indices); pair_count += len(indices)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); optimizer.step()
            total_loss += float(summed.detach()); total_tokens += nt
        cal = token_stats(net, cal_x, cal_y)
        row = {"epoch": epoch, "fit_online_token_nll": total_loss/total_tokens,
               "fit_tokens": total_tokens, "cal_token_nll": cal["nll"],
               "cal_target_tokens": cal["tokens_including_eos"],
               "fit_online_contrast_mean": pair_sum/pair_count if pair_count else None,
               "contrast_anchors": pair_count}
        assert pair_count == (len(fit_y) if arm == "contrast" else 0)
        history.append(row); emit("T52_EPOCH", {"seed":seed,"arm":arm,"mode":mode,**row})
        if best is None or cal["nll"] < best[0]:
            best = (cal["nll"], {k:v.detach().clone() for k,v in net.state_dict().items()}, epoch)
    net.load_state_dict(best[1],strict=True); net.eval()
    name = f"{seed}_{arm}_{mode}"; path = OUT/(name+".safetensors")
    save_file(net.state_dict(), str(path))
    reloaded = base.Net(vocab).eval(); reloaded.load_state_dict(load_file(str(path)),strict=True)
    y = target_batch(cal_y,list(range(4)))
    with torch.inference_mode():
        assert torch.equal(net(cal_x[:4],y[:,:-1]),reloaded(cal_x[:4],y[:,:-1]))
    return reloaded, {"seed":seed,"arm":arm,"mode":mode,"selected_epoch":best[2],"minimum_cal_nll":best[0],"history":history,
        "parameters":sum(p.numel() for p in net.parameters()),"initial_state_sha256":initial,
        "sha256":sha(path.read_bytes()),"fit_steps":sum(map(len,agenda)),"train_seconds":time.perf_counter()-started,
        "reload_exact":True,"selection":"minimum CAL token NLL; earliest exact tie; all epochs predeclared"}


def require_all_frozen(models, histories):
    expected = {f"{s}_{a}_{m}" for s in SEEDS for a in ARMS for m in MODES}
    if set(models) != expected or set(histories) != expected:
        raise AssertionError("evaluation cannot open before all 12 checkpoints are selected")
    frozen = read(OUT/"frozen.json")
    if set(frozen["models"]) != expected or frozen["cal_free_generation_opened"]:
        raise AssertionError("invalid pre-evaluation freeze receipt")
    assert frozen["protocol_sha256"] == sha((OUT/"protocol.json").read_bytes())
    for name in expected:
        assert sha((OUT/(name+".safetensors")).read_bytes()) == histories[name]["sha256"] == frozen["models"][name]["sha256"]


@torch.inference_mode()
def paired_cal(net, positive, negative, targets, plan):
    """Conditional source ranking, never a generation or semantic-accuracy claim."""
    net.eval(); rows = []
    for start in range(0, len(plan), BATCH):
        indices = list(range(start, min(start+BATCH, len(plan))))
        y = target_batch(targets, indices)
        _loss, pos, neg = source_contrast(net, positive[indices], negative[indices], y)
        for j, p, n in zip(indices, pos.tolist(), neg.tolist()):
            margin = n-p
            outcome = "win" if margin > RANK_TOLERANCE else "loss" if margin < -RANK_TOLERANCE else "tie"
            rows.append({"anchor": plan[j]["anchor"], "donor": plan[j]["donor"],
                         "recording": plan[j]["anchor_recording"],
                         "positive_mean_target_nll": p, "negative_mean_target_nll": n,
                         "margin_negative_minus_positive": margin, "outcome": outcome})
    def aggregate(values):
        counts = collections.Counter(r["outcome"] for r in values)
        return {"anchors": len(values), "wins": counts["win"], "ties": counts["tie"], "losses": counts["loss"],
                "ranking_half_credit_ties": (counts["win"]+.5*counts["tie"])/len(values),
                "positive_mean_nll_macro_anchor": float(np.mean([r["positive_mean_target_nll"] for r in values])),
                "negative_mean_nll_macro_anchor": float(np.mean([r["negative_mean_target_nll"] for r in values])),
                "mean_margin": float(np.mean([r["margin_negative_minus_positive"] for r in values]))}
    return {"summary": aggregate(rows), "by_recording": {ep: aggregate([r for r in rows if r["recording"] == ep])
             for ep in sorted({r["recording"] for r in rows})}, "by_anchor": rows,
            "tie_tolerance_nll": RANK_TOLERANCE,
            "scope": "Historical CAL, teacher-forced target discrimination under common masks; donors are not certified contradictions; no new bank"}


def generation_metrics(gens, refs, ids, episodes):
    result = base.metrics(gens,refs,ids,episodes)
    result["summary"]["scope"] = "Historical CAL free generation, original references; not a blind bank, TEST or new-signer claim."
    result["summary"]["macro_recording_wer"] = float(np.mean([v["word_edits"]/v["ref_words"] for v in result["by_episode"].values()]))
    result["summary"]["exact_precision_conditional"] = result["summary"]["exact"]/len(ids)
    return result


def donor_map(ids, refs, episodes, native):
    by_id = dict(zip(ids,refs)); donors = {}
    for cid in ids:
        candidates = [i for i in ids if i != cid and episodes[i] == episodes[cid] and by_id[i] != by_id[cid]]
        if not candidates:
            candidates = [i for i in ids if i != cid and by_id[i] != by_id[cid]]
        assert candidates, "frozen CAL has no different-reference donor"
        donors[cid] = min(candidates,key=lambda i:(abs(native[cid][3]-native[i][3]),sha(i.encode())))
    return donors


@torch.inference_mode()
def baseline_greedy(net, sources, ids, sp, limit):
    # Source-only generation. This function never receives reference texts/tokens.
    outputs = []
    for start in range(0,len(ids),12):
        ii = ids[start:start+12]
        q = [torch.zeros(1,reference.FD) for _ in ii] if net.mode == "language" else [sources[i] for i in ii]
        x = nn.utils.rnn.pad_sequence(q,batch_first=True)
        valid = torch.arange(x.shape[1])[None,:] < torch.tensor([len(v) for v in q])[:,None]
        memory = net.encode(x,valid);tokens = torch.full((len(ii),1),BOS,dtype=torch.long)
        done = torch.zeros(len(ii),dtype=torch.bool)
        for _ in range(limit):
            logits = net.decode(memory,valid,tokens)[:,-1].clone()
            logits[:,PAD] = -torch.inf;logits[:,BOS] = -torch.inf
            nxt = logits.argmax(-1);nxt = torch.where(done,torch.full_like(nxt,EOS),nxt)
            tokens = torch.cat([tokens,nxt[:,None]],1);done |= nxt == EOS
            if done.all():break
        for seq in tokens[:,1:].tolist():
            ended = EOS in seq;body = seq[:seq.index(EOS)] if ended else seq
            outputs.append((sp.decode(body),ended,body))
    return outputs


def inherited_smoke():
    assert visual.FD == base.FD == 873 and visual.EDGES == base.EDGES
    assert sha(pathlib.Path(base.__file__).read_bytes()) == BASE_SOURCE_SHA
    base.smoke()
    # Verify the production batch helper on different target lengths. Extending
    # trailing PADs must not affect any real target; future tokens must not either.
    torch.manual_seed(51)
    net=base.Net(40).eval();x=torch.randn(2,48,visual.FD)
    targets=[torch.tensor([BOS,4,5,EOS]),torch.tensor([BOS,6,7,8,9,EOS])]
    y=target_batch(targets,[0,1]);assert y.shape==(2,6)
    for row,seq in enumerate(targets):assert torch.equal(y[row,:len(seq)],seq)
    full=F.pad(y,(0,7),value=PAD)
    with torch.inference_mode():
        a=net(x,y[:,:-1]);b=net(x,full[:,:-1])[:,:y.shape[1]-1]
        valid=y[:,1:]!=PAD
        assert torch.allclose(a[valid],b[valid],atol=2e-6,rtol=1e-5)
        short_loss=F.cross_entropy(a.flatten(0,1),y[:,1:].flatten(),ignore_index=PAD,reduction="sum")
        long_loss=F.cross_entropy(net(x,full[:,:-1]).flatten(0,1),full[:,1:].flatten(),ignore_index=PAD,reduction="sum")
        assert torch.allclose(short_loss,long_loss,atol=2e-5,rtol=1e-5)
        changed=y[:,:-1].clone();changed[:,3:]=13
        assert torch.equal(a[:,:3],net(x,changed)[:,:3])
    texts = ["señas / dato 123 ¿sí?", "texto breve de prueba", "alfabeto limpio"]
    sp,_ = train_tokenizer(texts,384,False)
    for text in texts+["símbolo nuevo 🧩 / ñ"]:
        assert sp.decode(sp.encode(text,out_type=int)) == text
        assert sp.unk_id() not in sp.encode(text,out_type=int)
    short = visual.sampled_arrays(np.ones((31,104,2),np.float32),np.ones((31,104),bool),25.,1.24)[0]
    assert np.isfinite(visual.features(short,"relation")).all()
    emit("T52_INHERITED_SMOKE",{"exact_T50_Net_source":True,"byte_fallback_unseen_roundtrip_fixture":True,
                     "short_native_clock_safe":True,"batch_trim_preserves_EOS":True,
                     "padding_invariant_valid_logits_and_loss":True,"future_target_isolation":True,
                     "scope":"software contracts only, no LSA training or evaluation"})


def smoke():
    """Real CPU PyTorch contracts; synthetic data, no corpus/training claims."""
    global OUT
    assert sha(pathlib.Path(prior.__file__).read_bytes()) == PRIOR_SOURCE_SHA
    assert sha(pathlib.Path(visual.__file__).read_bytes()) == PRIOR_FEATURES_SHA
    inherited_smoke()
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(52)
    mask = np.ones((48, 104), dtype=bool)
    a = (rng.normal(size=(48, 104, 2)).astype(np.float32), mask.copy(), np.arange(48)/25., 1.92)
    d = (rng.normal(size=(48, 104, 2)).astype(np.float32), mask.copy(), np.arange(48)/17., 3.)
    positive, negative = pairing.common_inputs(a, d)
    assert np.array_equal(visual.features(positive, "relation"), visual.features(a, "relation"))
    pn = visual.features(positive, "nuisance"); nnuisance = visual.features(negative, "nuisance")
    assert pn.tobytes() == nnuisance.tobytes()
    targets = [torch.tensor([BOS, 4, 5, EOS]), torch.tensor([BOS, 6, 7, 8, 9, EOS]),
               torch.tensor([BOS, 10, EOS]), torch.tensor([BOS, 11, 12, 13, EOS])]
    y = target_batch(targets, list(range(4)))
    px = torch.from_numpy(np.stack([pn]*4)); nx = torch.from_numpy(np.stack([nnuisance]*4))
    torch.manual_seed(52); net = base.Net(40).train()
    extra, p, n = source_contrast(net, px, nx, y)
    assert torch.equal(p, n)
    assert abs(float(extra.detach())-math.log(2.)) < 1e-6
    extra.backward()
    maximum_gradient = max(float(v.grad.abs().max()) for v in net.parameters() if v.grad is not None)
    assert maximum_gradient < 1e-6
    # Geometric channels must still reach the objective. This checks software
    # sensitivity, not the learned semantic relation of any real LSA clip.
    pv = torch.from_numpy(np.stack([visual.features(positive, "relation")]*4))
    nv = torch.from_numpy(np.stack([visual.features(negative, "relation")]*4))
    net.zero_grad(); extra_visual, p, n = source_contrast(net, pv, nv, y)
    assert not torch.equal(p, n)
    extra_visual.backward()
    visual_gradient = max(float(v.grad.abs().max()) for v in net.parameters() if v.grad is not None)
    assert visual_gradient > 1e-8
    # Per-anchor mean loss must retain EOS, ignore padding, and preserve prefix
    # causality just like original CE. No comparison drops long targets.
    padded = F.pad(y, (0, 7), value=PAD)
    with torch.inference_mode():
        l1 = mean_target_nll(net(pv, y[:, :-1]), y[:, 1:])
        l2 = mean_target_nll(net(pv, padded[:, :-1]), padded[:, 1:])
        assert torch.allclose(l1, l2, atol=2e-6, rtol=1e-5)
    # Exercise both actual optimization/checkpoint paths on the same fully
    # visible fixture. Same agenda/initialization must yield byte-equal weights.
    fit_x = torch.cat([pv[:2], nv[2:]], 0)
    agenda = [[[0, 1], [2, 3]], [[3, 1], [0, 2]]]
    previous_out, prior_out = OUT, prior.OUT
    try:
        with tempfile.TemporaryDirectory(prefix="t52_smoke_") as temp:
            OUT = pathlib.Path(temp)/"new"; OUT.mkdir()
            prior.OUT = pathlib.Path(temp)/"prior"; prior.OUT.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                old_net, old_meta = prior.train_model(511203, "relation", fit_x, fit_x, targets, targets, agenda, 40)
                new_net, new_meta = train_model(511203, "ce", "relation", fit_x, fit_x, targets, targets, agenda, 40)
            assert old_meta["initial_state_sha256"] == new_meta["initial_state_sha256"]
            assert old_meta["selected_epoch"] == new_meta["selected_epoch"]
            assert old_meta["minimum_cal_nll"] == new_meta["minimum_cal_nll"]
            assert all(torch.equal(old_net.state_dict()[k], v) for k, v in new_net.state_dict().items())
    finally:
        OUT, prior.OUT = previous_out, prior_out
    emit("T52_SMOKE", {"baseline_actual_T51_optimizer_and_checkpoint_fixture_equal": True,
         "nuisance_features_byte_equal": True, "nuisance_nll_equal": True,
         "nuisance_contrast_gradient_max_abs": maximum_gradient,
         "visual_contrast_gradient_max_abs": visual_gradient, "contrast_padding_invariant": True,
         "complete_EOS_preserved": True, "future_target_isolation": True,
         "scope": "real PyTorch synthetic software contracts, no LSA training/evaluation or camera"})


def main():
    started = time.perf_counter()
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True);source.OUT = OUT;source.CACHE = pathlib.Path("_t52_private_cache");source.CACHE.mkdir(exist_ok=True)
    base.BS = BATCH
    smoke()
    verify_parent(P41,PIN41);verify_parent(P42,PIN42)
    p41,p42 = read(P41/"protocol.json"),read(P42/"protocol.json")
    assert p41["source_revision"] == p42["source_revision"] == old.REV
    assert p41["annotation_sha256"] == p42["annotation_sha256"] == old.ANNOT_SHA
    fit_expected = {r["id"]:r for r in read(P41/"fit_acquisition.json") if r["status"] == "admitted"}
    cal_expected = {r["id"]:r for r in read(P42/"cal_acquisition.json") if r["status"] == "admitted"}
    assert len(fit_expected)==4150 and len(cal_expected)==144
    fit_ids = sorted(fit_expected);cal_ids = p42["cal_ids"]
    assert set(cal_ids)==set(cal_expected) and len(cal_ids)==144 and not(set(fit_ids)&set(cal_ids))
    fit_ep = {r["episode"] for r in fit_expected.values()};cal_ep = {r["episode"] for r in cal_expected.values()}
    assert len(fit_ep)==43 and len(cal_ep)==6 and not(fit_ep&cal_ep)
    # IDs and parent hashes are frozen before fetching any pose geometry.
    dump("selection.json",{"fit_ids":fit_ids,"cal_ids":cal_ids,"fit_parent_sha256":PIN41["fit_acquisition.json"],
                           "cal_parent_sha256":PIN42["cal_acquisition.json"],"selection":"all frozen IDs; no score/length-based filtering"})
    assert sha((OUT/"selection.json").read_bytes()) == PRIOR_SELECTION_SHA
    raw = source.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"],24*1024*1024)
    assert sha(raw)==old.ANNOT_SHA
    wanted = set(fit_ids)|set(cal_ids)
    rows = {r["id"]:q for r in data.read_t(raw) if r["id"] in wanted and (q:=old.eligible(r)) is not None}
    assert set(rows)==wanted and all(r["split"]=="train" for r in rows.values())
    fit_refs = [base.clean(rows[i]["text"]) for i in fit_ids]
    cal_refs = [base.clean(rows[i]["text"]) for i in cal_ids]
    sp,model = train_tokenizer(fit_refs)
    assert sp.vocab_size()==1024
    (OUT/"text.model").write_bytes(model)
    fit_round = roundtrip(sp,fit_refs,fit_ids,"FIT")
    tokenizer_hash = sha(model)  # Frozen before the CAL roundtrip; no fitting on CAL.
    assert tokenizer_hash == PRIOR_TOKENIZER_SHA, "FIT tokenizer does not reproduce T51"
    cal_round = roundtrip(sp,cal_refs,cal_ids,"CAL")
    assert sha((OUT/"text.model").read_bytes()) == tokenizer_hash
    fit_y = [torch.tensor([BOS]+sp.encode(t,out_type=int)+[EOS]) for t in fit_refs]
    cal_y = [torch.tensor([BOS]+sp.encode(t,out_type=int)+[EOS]) for t in cal_refs]
    limit = max(90,fit_round["maximum_target_tokens"])
    assert limit == 123, "FIT-derived cap does not reproduce T51"
    baseline_limit=int(read(P42/"frozen.json")["max_generation_tokens"])
    assert baseline_limit==90
    schedules = {str(seed):visual.bucket_schedule([len(y) for y in fit_y],seed,EPOCHS,BATCH) for seed in SEEDS}
    dump("schedules.json",schedules)
    assert sha((OUT/"schedules.json").read_bytes()) == PRIOR_SCHEDULE_SHA
    parameters = sum(p.numel() for p in base.Net(sp.vocab_size()).parameters())
    assert parameters == 216144
    assert parameters*4*len(SEEDS)*len(ARMS)*len(MODES)*4/3+2_000_000 < envelope.MAX_LOG_BYTES
    protocol = {"stage":"T52","source_revision":old.REV,"annotation_sha256":old.ANNOT_SHA,
        "github_sha":os.environ.get("GITHUB_SHA"),
        "implementation_sha256":{pathlib.Path(m.__file__).name:sha(pathlib.Path(m.__file__).read_bytes())
                                 for m in (sys.modules[__name__],visual,envelope,pairing,prior)},
        "base_commit":"f6ac4f77c818da69fb68bcd699393ca5be1e84cb",
        "base_tree":"a3397f5af64dc05275e4ad7a2bc24dc697c6ce29",
        "prior_T51_producer_commit":"e5b82fc3a8f65728b4c029cc2554be23a82adb0a",
        "prior_T51_source_sha256":PRIOR_SOURCE_SHA,
        "parent_T41_run":47000420051,"parent_T41_artifact":15672840192,"parent_T41_files":PIN41,
        "parent_T42_run":47009060797,"parent_T42_artifact":15675570594,"parent_T42_files":PIN42,
        "fit_clips":4150,"cal_clips":144,"fit_recordings":43,"cal_recordings":6,
        "selection_sha256":sha((OUT/"selection.json").read_bytes()),"schedule_sha256":sha((OUT/"schedules.json").read_bytes()),
        "model":"exact T50/T51 Net class, random initialization; no pretrained LM in the twelve direct models",
        "base_source_sha256":BASE_SOURCE_SHA,"parameters_per_model":parameters,"input_dim":visual.FD,
        "tokenizer":{"vocab":sp.vocab_size(),"type":"BPE","fit_only":True,"character_coverage":1.0,"byte_fallback":True,
                     "normalization":"identity after NFC/casefold/whitespace clean","sha256":tokenizer_hash,"fit_roundtrip":fit_round,"cal_roundtrip_no_refit":cal_round},
        "seeds":SEEDS,"arms":ARMS,"modes":MODES,"epochs":EPOCHS,"batch":BATCH,"optimizer":"AdamW lr=.002 weight_decay=.004; grad clip1",
        "objective":{"ce":"unchanged T51 CE on ORIGINAL source, global non-PAD token mean including EOS, in both arms",
                     "contrast":"CE + 1.0*mean_anchor softplus(mean_token_NLL_positive_common - mean_token_NLL_negative_common)",
                     "contrast_weight":CONTRAST_WEIGHT,"same_complete_anchor_target_and_EOS":True,
                     "common_source":"anchor and donor masks AND; same anchor clock/duration; positive anchor geometry, negative donor geometry",
                     "nuisance":"positive/negative feature bytes identical; no dropout/BatchNorm in the original Net",
                     "grid_search":False,"all_FIT_kept_in_CE":True},
        "pair_selection":{"stage":"FIT only before any training; separate CAL plan only after all12 frozen",
                          "different_cleaned_reference":True,"same_recording_preferred":True,
                          "distance":"abs(log(duration_anchor/duration_donor))+abs(log(target_length_anchor/target_length_donor))",
                          "target_length":"complete anchor/donor target including EOS, excluding BOS",
                          "tie_break":"SHA256(anchor_ID + NUL + donor_ID)",
                          "certified_contradictions":False,"filter_by_score_geometry_or_common_support":False},
        "paired_CAL":{"after_all12_frozen":True,"tie_tolerance_nll":RANK_TOLERANCE,
                      "report":"win/tie/loss and (wins+0.5*ties)/N; complete target mean NLL per anchor; per recording"},
        "batching":"random FIT order then length-sorted buckets16*batches; trim padding per batch; preserve every complete target including EOS",
        "sampling":"fixed48 offline full clip, repeated native timestamps have derivative masks false and velocity zero; unchanged 873 T50 channels",
        "max_generation_tokens":limit,"generation_limit_selection":"max(90,longest FIT target includingEOS), frozen before CAL inference; no CAL-derived cap",
        "T42_generation_limit":baseline_limit,"T42_generation_limit_selection":"unaltered original T42 frozen FIT-derived ceiling; own tokenizer and greedy decoder",
        "checkpoint_selection":"minimum historical CAL ORIGINAL-source token NLL per seed/arm/mode, earliest exact tie; all12 frozen before paired CAL, free generation or controls",
        "controls":CONDITIONS,"test_acquired":False,"dev_acquired":False,"cal_historical":True,
        "annotation_access":{"complete_pinned_annotation_file_downloaded_and_parsed":True,
                             "non_FIT_CAL_targets_used":False,"DEV_TEST_geometry_or_acquisition_receipts_read":False},
        "comparison":"matched T51 CE retrained in this job on the same acquired bytes, cache, schedule and initialization; T42 visual/language reload on exact CAL with own tokenizer/source view; token NLL across vocabularies is not comparable",
        "not_recomputed":"V6.2 isolated classifier is a different task; T49 heads not rerun here",
        "promotion":False,"scope":"historical recording-held-out CAL only; no blind bank, new signer, TEST or real-camera claim",
        "envelope_log_budget_bytes":envelope.MAX_LOG_BYTES,"artifact_storage":False,
        "predeclared_interpretation":"A CAL change alone cannot justify promotion; assess both seeds against matched nuisance/raw and destructive controls, do not select by control outcomes or open TEST."}
    dump("protocol.json",protocol);emit("T52_PROTOCOL",protocol)
    fit_receipts = source.acquire("fit",rows,fit_expected,True)
    cal_receipts = source.acquire("cal",rows,cal_expected,True)
    assert set(fit_receipts)==set(fit_ids) and set(cal_receipts)==set(cal_ids)
    fit_native,fit_sampling = sample_sources(fit_receipts)
    cal_native,cal_sampling = sample_sources(cal_receipts)
    dump("sampling.json",{"fit":fit_sampling,"cal":cal_sampling})
    fit_episodes = {i:rows[i]["video_ref"] for i in fit_ids}
    fit_plan = pairing.make_plan(fit_ids,fit_refs,fit_episodes,
                 {i:fit_native[i][3] for i in fit_ids},{i:len(y)-1 for i,y in zip(fit_ids,fit_y)})
    dump("fit_pairs.json",fit_plan)
    fit_pair_receipts = pairing.equality_receipts(fit_plan,fit_native,fit_receipts)
    dump("fit_pair_equality.json",fit_pair_receipts)
    protocol.update(fit_pair_plan_sha256=sha((OUT/"fit_pairs.json").read_bytes()),
                    fit_pair_equality_sha256=sha((OUT/"fit_pair_equality.json").read_bytes()),
                    fit_pairs=len(fit_plan),fit_same_recording_pairs=sum(p["same_recording"] for p in fit_plan),
                    fit_zero_common_support_pairs=sum(r["common_visible_points"]==0 for r in fit_pair_receipts),
                    fit_zero_common_hand_support_pairs=sum(r["common_visible_hand_points"]==0 for r in fit_pair_receipts))
    dump("protocol.json",protocol);emit("T52_PAIR_PLAN_FROZEN",{
         "pairs":len(fit_plan),"all_nuisance_byte_identical":True,
         "same_recording_pairs":protocol["fit_same_recording_pairs"],
         "plan_sha256":protocol["fit_pair_plan_sha256"],"equality_sha256":protocol["fit_pair_equality_sha256"],
         "zero_common_support_pairs":protocol["fit_zero_common_support_pairs"],
         "zero_common_hand_support_pairs":protocol["fit_zero_common_hand_support_pairs"]})
    models, histories = {}, {}
    for mode in MODES:
        fit_x = torch.from_numpy(np.stack([visual.features(fit_native[i],mode) for i in fit_ids]))
        cal_x = torch.from_numpy(np.stack([visual.features(cal_native[i],mode) for i in cal_ids]))
        for seed in SEEDS:
            name = f"{seed}_ce_{mode}"
            models[name],histories[name] = train_model(seed,"ce",mode,fit_x,cal_x,fit_y,cal_y,schedules[str(seed)],sp.vocab_size())
            dump("checkpoint.json",histories)
        p,n = pairing.pair_tensors(fit_plan,fit_native,mode)
        pair_positive,pair_negative = torch.from_numpy(p),torch.from_numpy(n)
        del p,n
        for seed in SEEDS:
            name = f"{seed}_contrast_{mode}"
            models[name],histories[name] = train_model(seed,"contrast",mode,fit_x,cal_x,fit_y,cal_y,schedules[str(seed)],sp.vocab_size(),pair_positive,pair_negative)
            dump("checkpoint.json",histories)
        del fit_x,cal_x,pair_positive,pair_negative
    for seed in SEEDS:
        assert len({histories[f"{seed}_{a}_{m}"]["initial_state_sha256"] for a in ARMS for m in MODES})==1
    dump("frozen.json",{"protocol_sha256":sha((OUT/"protocol.json").read_bytes()),"models":histories,
                        "cal_used_for_nll_selection":True,"cal_paired_ranking_opened":False,
                        "cal_free_generation_opened":False,"dev_opened":False,"test_opened":False})
    emit("T52_FROZEN",{k:{j:v[j] for j in ("selected_epoch","minimum_cal_nll","sha256","parameters")} for k,v in histories.items()})
    require_all_frozen(models,histories)
    del fit_native
    episodes = {i:rows[i]["video_ref"] for i in cal_ids}
    cal_plan = pairing.make_plan(cal_ids,cal_refs,episodes,
                 {i:cal_native[i][3] for i in cal_ids},{i:len(y)-1 for i,y in zip(cal_ids,cal_y)})
    dump("cal_pairs.json",cal_plan)
    dump("cal_pair_equality.json",pairing.equality_receipts(cal_plan,cal_native,cal_receipts))
    ranking = {}
    for mode in MODES:
        p,n = pairing.pair_tensors(cal_plan,cal_native,mode)
        pair_positive,pair_negative = torch.from_numpy(p),torch.from_numpy(n)
        for seed in SEEDS:
            for arm in ARMS:
                name = f"{seed}_{arm}_{mode}"
                ranking[name] = paired_cal(models[name],pair_positive,pair_negative,cal_y,cal_plan)
                if mode == "nuisance":
                    assert ranking[name]["summary"]["ties"] == len(cal_ids)
                emit("T52_CAL_PAIRED",{"model":name,**ranking[name]["summary"]})
        del p,n,pair_positive,pair_negative
    dump("paired_cal.json",ranking)
    donors = donor_map(cal_ids,cal_refs,episodes,cal_native)
    dump("controls.json",{"donors":donors,"same_recording":sum(episodes[i]==episodes[j] for i,j in donors.items()),
         "all_different_reference":True,"scope":"donor coordinates with anchor masks/clock; not certified opposite meaning",
         "mask_shuffle":"permute coordinates only; retain original point mask/time, reapply mask",
         "blank_gate":"raw decoder output measured, then executed hand-geometry gate before any decoder dispatch"})
    results,private,interventions = {},{},{}
    for name,net in models.items():
        mode = name.rsplit("_",1)[1];results[name]={};private[name]={}
        for kind in CONDITIONS:
            inputs = [base.intervene(cal_native[i],kind,i,cal_native[donors[i]]) for i in cal_ids]
            z = torch.from_numpy(np.stack([visual.features(q,mode) for q in inputs]))
            t0 = time.perf_counter();gens = base.greedy(net,z,sp,limit=limit);elapsed=time.perf_counter()-t0
            result = generation_metrics(gens,cal_refs,cal_ids,episodes)
            result["generation_seconds"] = elapsed;result["generation_ms_per_clip_batch32"] = elapsed*1000/len(cal_ids)
            if kind=="original":result["teacher_forced_tokens"] = token_stats(net,z,cal_y,True)
            if kind in ("original","zero","blank"):
                gated,admission = base.gated_generate(net,z,inputs,sp,lambda n,x,s:base.greedy(n,x,s,limit=limit))
                correct = sum(g is not None and g[0]==ref for g,ref in zip(gated,cal_refs))
                admission.update(coverage=admission["emitted"]/len(cal_ids),correct_emitted=correct,
                                 exact_precision_conditional=correct/admission["emitted"] if admission["emitted"] else None)
                if kind in ("zero","blank"):assert admission["decoder_inputs"]==0
                result["executed_integrity_gate"] = admission
            results[name][kind] = result
            private[name][kind] = {cid:{"prediction":g[0],"reference":ref,"token_ids":g[2],"eos":g[1]} for cid,g,ref in zip(cal_ids,gens,cal_refs)}
            emit("T52_CAL",{"model":name,"condition":kind,**result["summary"]})
            if kind not in interventions:
                changed = sum(int(np.any(q[0]!=cal_native[i][0],axis=(1,2)).sum()) for i,q in zip(cal_ids,inputs))
                interventions[kind]={"frames":len(cal_ids)*48,"coordinate_frames_changed":changed,
                    "mask_identical":all(np.array_equal(q[1],cal_native[i][1]) for i,q in zip(cal_ids,inputs)),
                    "clock_identical":all(np.array_equal(q[2],cal_native[i][2]) and q[3]==cal_native[i][3] for i,q in zip(cal_ids,inputs))}
    original = reference.view(cal_receipts,"original")
    old_sp = spm.SentencePieceProcessor(model_file=str(P42/"text.model"))
    baselines = {}
    for mode in ("visual","language"):
        name = "t42_"+mode
        net = reference.Net(old_sp.vocab_size(),mode).eval()
        net.load_state_dict(load_file(str(P42/(mode+".safetensors"))),strict=True)
        t0=time.perf_counter();gens=baseline_greedy(net,original,cal_ids,old_sp,baseline_limit);elapsed=time.perf_counter()-t0
        result=generation_metrics(gens,cal_refs,cal_ids,episodes)
        result["generation_seconds"]=elapsed;result["source_view"]="T42 original physical16; one zero source token for language"
        result["max_generation_tokens"]=baseline_limit
        result["parameters"]=sum(p.numel() for p in net.parameters())
        result["tokenizer_roundtrip_exact"] = sum(old_sp.decode(old_sp.encode(t,out_type=int))==t for t in cal_refs)
        baselines[name]=result
        private[name]={"original":{cid:{"prediction":g[0],"reference":ref,"token_ids":g[2],"eos":g[1]} for cid,g,ref in zip(cal_ids,gens,cal_refs)}}
        emit("T52_BASELINE",{"model":name,**result["summary"]})
    dump("results.json",{"models":results,"baselines":baselines,"interventions":interventions})
    dump("private_predictions.json",private)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    dump("runtime.json",{"python":platform.python_version(),"platform":platform.platform(),"torch":torch.__version__,
        "github_sha":os.environ.get("GITHUB_SHA"),"implementation_sha256":protocol["implementation_sha256"],
        "packages":{name:importlib.metadata.version(name) for name in ("safetensors","sentencepiece","pose-format","cryptography","packaging")},
        "numpy":np.__version__,"sacrebleu":sacrebleu.__version__,"threads":torch.get_num_threads(),
        "wall_seconds":time.perf_counter()-started,"rss_max_kib_linux":usage.ru_maxrss,"user_cpu_seconds":usage.ru_utime,
        "system_cpu_seconds":usage.ru_stime,"camera_measured":False,"BERTScore_computed":False,"certified_factual_audit":False})
    return {"fit":len(fit_ids),"cal":len(cal_ids),"models":len(models),
        "dev_opened":False,"test_opened":False,"promoted":False,
        "scope":"historical CAL assessment only; no robust semantic claim without subsequent evidence"}


if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:sys.exit(entrypoint())

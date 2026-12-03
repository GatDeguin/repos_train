"""T50: FIT-only source-conditioned free-generation learnability probe.

No CAL/DEV/TEST acquisition or generalization claim. Small fixed natural LSA-T
subset, random initialized decoder, equal-capacity relation/raw/mask controls.
Source tensors and complete text are kept private. This is offline full-clip
replay: fixed48 sampling and pooled decoder state are not streaming inference.
"""
import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
import collections
import hashlib
import io
import json
import math
import pathlib
import platform
import resource
import time
import zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
import sentencepiece as spm
import sacrebleu
import t41_temporal_resolution as source
from t41_temporal_resolution import old, data
import t50_private_envelope as envelope

OUT = pathlib.Path("audit_t50")
OUT.mkdir(exist_ok=True)
PRE = pathlib.Path("t42_frozen")
source.OUT = OUT
source.CACHE = pathlib.Path("_t50_private_cache")
source.CACHE.mkdir(exist_ok=True)
N, STEPS, K, D, EMB, BS, EPOCHS = 64, 48, 104, 48, 32, 16, 160
SEEDS = (501203, 501204)
MODES = ("relation", "raw", "nuisance")
CONDITIONS = ("original", "zero", "static", "shuffle", "reverse", "mask_shuffle", "wrong_source", "blank")
PAD, BOS, EOS = 0, 1, 2
EDGES = []
for w in (33, 54):
    EDGES.extend((w+j, w+(j-1 if (j-1) % 4 else 0)) for j in range(1, 21))
    tips = [w+j for j in (4, 8, 12, 16, 20)]
    EDGES.extend((a, b) for i, a in enumerate(tips) for b in tips[i+1:])
    EDGES.extend((j, 0) for j in tips)
    EDGES.extend((w, j) for j in (0, 11, 12))
EDGES.extend([(33, 54)] + [(33+j, 54+j) for j in (4, 8, 12, 16, 20)])
EI, EJ = np.asarray(EDGES).T
FD = 6*K + 3*len(EDGES) + 3


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def dump(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def emit(tag, value):
    print(tag, json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def clean(text):
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", text.casefold()).split())


def select_ids(expected, rows, sp):
    """Caption length is a predeclared FIT-only tractability filter, not a score."""
    groups = collections.defaultdict(list)
    for cid in sorted(expected):
        row = rows[cid]
        tokens = sp.encode(clean(row["text"]), out_type=int)
        if 5 <= len(tokens) <= 32 and 1.3 <= row["duration"] <= 12 and int(row["n_frames"]) >= STEPS:
            groups[row["video_ref"]].append(cid)
    for ep in groups:
        groups[ep].sort(key=lambda i: sha(("t50-fit-only:"+i).encode()))
    episodes = sorted(groups, key=lambda ep: sha(("t50-episode:"+ep).encode()))
    ids = []
    for slot in range(max(map(len, groups.values()))):
        for ep in episodes:
            if slot < len(groups[ep]):
                ids.append(groups[ep][slot])
                if len(ids) == N:
                    return ids
    raise ValueError("fewer than 64 eligible predeclared FIT candidates")


def sampled(receipts):
    out = {}
    for cid, rec in receipts.items():
        path = source.CACHE/(rec["sha256"]+".npz")
        assert sha(path.read_bytes()) == rec["cache_sha256"]
        with np.load(path, allow_pickle=False) as z:
            ix = source.sample_indices(len(z["x"]), float(z["fps"]), "fixed48")
            assert len(ix) == STEPS and np.all(np.diff(ix) > 0)
            out[cid] = (z["x"][ix].copy(), z["mask"][ix].copy(), ix/float(z["fps"]), float(z["duration"]))
    return out


def intervene(q, kind, cid, donor=None):
    x, mask, times, duration = q
    x, mask = x.copy(), mask.copy()
    rng = np.random.default_rng(int(sha(cid.encode())[:12], 16)+501200)
    if kind == "zero":
        x[:] = 0
    elif kind == "blank":
        x[:] = 0
        mask[:] = False
    elif kind == "static":
        means = (x*mask[..., None]).sum(0)/mask.sum(0).clip(1)[:, None]
        x[:] = means
    elif kind == "reverse":
        x, mask = x[::-1].copy(), mask[::-1].copy()
    elif kind == "shuffle":
        ix = rng.permutation(len(x))
        x, mask = x[ix], mask[ix]
    elif kind == "mask_shuffle":
        x = x[rng.permutation(len(x))]
    elif kind == "wrong_source":
        assert donor is not None
        x = donor[0].copy()
    elif kind != "original":
        raise ValueError(kind)
    return np.where(mask[..., None], x, 0).astype(np.float32), mask, times, duration


def features(q, mode):
    x, m, times, duration = q
    assert x.shape == (STEPS, K, 2) and m.shape == (STEPS, K)
    assert np.isfinite(x).all() and np.all(np.diff(times) > 0)
    x = np.where(m[..., None], x, 0).astype(np.float32)
    if mode == "nuisance":
        x[:] = 0
    elif mode not in MODES:
        raise ValueError(mode)
    dm = np.zeros_like(m)
    dm[1:] = m[1:] & m[:-1]
    v = np.zeros_like(x)
    v[1:] = np.clip(np.diff(x, axis=0)/np.diff(times)[:, None, None], -20, 20)
    v = np.where(dm[..., None], v, 0)
    pm = m[:, EI] & m[:, EJ]
    relation = x[:, EI]-x[:, EJ] if mode == "relation" else x[:, EI]
    relation = np.where(pm[..., None], relation, 0)
    clock = np.stack([times-times[0], (times-times[0])/(times[-1]-times[0]), np.full(STEPS, math.log(duration))], -1)
    z = np.concatenate([x.reshape(STEPS, -1), m, v.reshape(STEPS, -1), dm,
                        relation.reshape(STEPS, -1), pm, clock], -1).astype(np.float32)
    assert z.shape == (STEPS, FD) and np.isfinite(z).all()
    return z


def has_hand_geometry(q):
    """Input-integrity check, not a confidence or semantic correctness score."""
    x, mask, _, _ = q
    for start in (33, 54):
        for points, present in zip(x[:, start:start+21], mask[:, start:start+21]):
            valid = present & np.isfinite(points).all(-1)
            visible = points[valid]
            if len(visible) >= 2 and np.max(np.ptp(visible, axis=0)) > 1e-6:
                return True
    return False


def gated_generate(net, x, inputs, sp, generator):
    """Execute the gate before invoking a decoder, counting actual dispatches."""
    accepted = [i for i, q in enumerate(inputs) if has_hand_geometry(q)]
    outputs = [None]*len(inputs)
    if accepted:
        predictions = generator(net, x[accepted], sp)
        for index, prediction in zip(accepted, predictions):
            outputs[index] = prediction
    return outputs, {"clips": len(inputs), "emitted": len(accepted), "abstentions": len(inputs)-len(accepted),
                     "decoder_inputs": len(accepted), "scope": "executed observed-hand geometry input gate; not calibrated semantic abstention"}


class Net(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.src = nn.Linear(FD, D)
        self.conv = nn.ModuleList([nn.Conv1d(D, D, 5), nn.Conv1d(D, D, 5, dilation=2)])
        self.norm = nn.ModuleList([nn.LayerNorm(D) for _ in self.conv])
        self.emb = nn.Embedding(vocab, EMB, padding_idx=PAD)
        self.initial = nn.Linear(D, D)
        self.decoder = nn.GRU(EMB, D, batch_first=True)
        self.query = nn.Linear(D, D, bias=False)
        self.key = nn.Linear(D, D, bias=False)
        self.out = nn.Linear(2*D, vocab)

    def encode(self, x):
        h = F.gelu(self.src(x))
        for conv, norm in zip(self.conv, self.norm):
            h = norm(h+F.gelu(conv(F.pad(h.transpose(1, 2), ((conv.kernel_size[0]-1)*conv.dilation[0], 0))).transpose(1, 2)))
        return h, torch.tanh(self.initial(h.mean(1)))[None]

    def decode(self, mem, initial, tokens):
        h, state = self.decoder(self.emb(tokens), initial)
        attention = (self.query(h) @ self.key(mem).transpose(1, 2)/math.sqrt(D)).softmax(-1)
        return self.out(torch.cat([h, attention @ mem], -1)), state

    def forward(self, x, tokens):
        mem, state = self.encode(x)
        return self.decode(mem, state, tokens)[0]


def smoke():
    torch.set_num_threads(3)
    torch.manual_seed(1)
    net = Net(40).eval()
    x = torch.randn(2, STEPS, FD)
    y = torch.tensor([[BOS, 4, 6, 7], [BOS, 5, 8, 9]])
    with torch.no_grad():
        a = net(x, y)
        yy = y.clone(); yy[:, -1] = 12
        assert torch.equal(a[:, :-1], net(x, yy)[:, :-1])
        mem, state = net.encode(x)
        pieces = []
        for i in range(y.shape[1]):
            z, state = net.decode(mem, state, y[:, i:i+1]); pieces.append(z)
        assert torch.allclose(a, torch.cat(pieces, 1), atol=2e-6, rtol=1e-5)
        xx = x.clone(); xx[:, 24:] += 10
        assert torch.equal(net.encode(x)[0][:, :24], net.encode(xx)[0][:, :24])
        assert not torch.equal(a, net(torch.zeros_like(x), y))
    net.train(); net(x, y).square().mean().backward()
    assert torch.isfinite(net.src.weight.grad).all()
    q = (np.ones((STEPS, K, 2), np.float32), np.ones((STEPS, K), bool), np.arange(STEPS)/16, 3.)
    for mode in MODES:
        assert features(q, mode).shape == (STEPS, FD)
    mask_only = features(q, "nuisance")
    assert np.array_equal(mask_only, features(intervene(q, "zero", "fixture"), "relation"))
    emit("T50_SMOKE", {"future_target_isolation": True, "incremental_matches_full_decoder": True,
         "encoder_prefix_isolation": True, "source_gradient": True, "mask_control_equal": True,
         "scope": "synthetic software contracts, not real-data performance"})


@torch.inference_mode()
def greedy(net, x, sp, limit=40):
    net.eval()
    result = []
    for start in range(0, len(x), BS):
        mem, state = net.encode(x[start:start+BS])
        tokens = torch.full((len(mem), 1), BOS, dtype=torch.long)
        done = torch.zeros(len(mem), dtype=torch.bool)
        seq = []
        for _ in range(limit):
            logits, state = net.decode(mem, state, tokens)
            logits = logits[:, 0].clone(); logits[:, PAD] = -torch.inf; logits[:, BOS] = -torch.inf
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
            seq.append(nxt); done |= nxt == EOS; tokens = nxt[:, None]
            if done.all():
                break
        for row in torch.stack(seq, 1).tolist():
            ended = EOS in row
            body = row[:row.index(EOS)] if ended else row
            result.append((sp.decode(body), ended, body))
    return result


def edit(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        curr = [i]+[0]*len(b)
        for j, y in enumerate(b, 1):
            curr[j] = min(curr[j-1]+1, prev[j]+1, prev[j-1]+(x != y))
        prev = curr
    return prev[-1]


def metrics(gens, refs, ids, episodes):
    hypotheses = [g[0] for g in gens]
    rows = []
    for cid, hyp, ref, generated in zip(ids, hypotheses, refs, gens):
        rows.append({"id": cid, "episode": episodes[cid], "prediction_sha256": sha(hyp.encode()),
                     "reference_sha256": sha(ref.encode()), "exact": hyp == ref,
                     "word_edits": edit(hyp.split(), ref.split()), "ref_words": len(ref.split()),
                     "character_edits": edit(hyp, ref), "ref_characters": len(ref),
                     "generated_words": len(hyp.split()), "eos": generated[1]})
    nword = sum(r["ref_words"] for r in rows); nchar = sum(r["ref_characters"] for r in rows)
    bleu = sacrebleu.corpus_bleu(hypotheses, [refs], lowercase=True)
    by_ep = {}
    for ep in sorted(set(episodes.values())):
        rr = [r for r in rows if r["episode"] == ep]
        by_ep[ep] = {"clips": len(rr), "exact": sum(r["exact"] for r in rr),
                     "word_edits": sum(r["word_edits"] for r in rr), "ref_words": sum(r["ref_words"] for r in rr)}
    summary = {"clips": len(ids), "exact": sum(r["exact"] for r in rows),
               "word_edits": sum(r["word_edits"] for r in rows), "ref_words": nword,
               "wer": sum(r["word_edits"] for r in rows)/nword,
               "character_edits": sum(r["character_edits"] for r in rows), "ref_characters": nchar,
               "cer": sum(r["character_edits"] for r in rows)/nchar,
               "chrfpp": sacrebleu.corpus_chrf(hypotheses, [refs], word_order=2).score,
               "bleu4": bleu.score, "bleu_counts": bleu.counts, "bleu_totals": bleu.totals,
               "distinct_predictions": len(set(hypotheses)), "eos": sum(r["eos"] for r in rows),
               "coverage": 1., "abstentions": 0,
               "scope": "free generation on the same 64 training clips; no generalization claim"}
    return {"summary": summary, "rows": rows, "by_episode": by_ep}


@torch.inference_mode()
def token_metrics(net, x, y):
    net.eval(); n = hits1 = hits3 = hits5 = 0; nll = 0.
    for start in range(0, len(x), BS):
        yy = y[start:start+BS, 1:]
        logits = net(x[start:start+BS], y[start:start+BS, :-1])
        valid = yy != PAD; top = logits.topk(5, -1).indices
        n += int(valid.sum()); hits1 += int(((top[..., 0] == yy) & valid).sum())
        hits3 += int(((top[..., :3] == yy[..., None]).any(-1) & valid).sum())
        hits5 += int(((top == yy[..., None]).any(-1) & valid).sum())
        nll += float(F.cross_entropy(logits.flatten(0, 1), yy.flatten(), ignore_index=PAD, reduction="sum"))
    return {"tokens": n, "top1": hits1, "top3": hits3, "top5": hits5, "nll": nll/n,
            "scope": "teacher-forced subword prediction including EOS; not sign or sentence Top-k"}


def train(seed, mode, x, y, agenda, vocab, refs, ids, episodes, sp):
    torch.manual_seed(seed)
    net = Net(vocab)
    initial = sha(b"".join(v.detach().numpy().tobytes() for v in net.state_dict().values()))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=0.)
    history = []; started = time.perf_counter()
    for epoch, groups in enumerate(agenda, 1):
        net.train(); losses = []
        for indices in groups:
            logits = net(x[indices], y[indices, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), y[indices, 1:].flatten(), ignore_index=PAD)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); optimizer.step()
            losses.append(float(loss.detach()))
        if epoch in (1, 10, 40, 80, 120, EPOCHS):
            gen = metrics(greedy(net, x, sp), refs, ids, episodes)["summary"]
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "tokens": token_metrics(net, x, y), "generation": gen}
            history.append(row)
            emit("T50_EPOCH", {"seed": seed, "mode": mode, **row})
    net.eval(); path = OUT/f"{seed}_{mode}.safetensors"
    save_file(net.state_dict(), str(path))
    reloaded = Net(vocab); reloaded.load_state_dict(load_file(str(path)), strict=True); reloaded.eval()
    with torch.inference_mode():
        assert torch.equal(net(x[:4], y[:4, :-1]), reloaded(x[:4], y[:4, :-1]))
    info = {"sha256": sha(path.read_bytes()), "initial_state_sha256": initial, "parameters": sum(p.numel() for p in net.parameters()),
            "epochs": EPOCHS, "fit_steps": EPOCHS*len(agenda[0]), "wall_seconds": time.perf_counter()-started,
            "history": history, "selection": "fixed final epoch; no score-based checkpoint choice", "reload_exact": True}
    return net, info


def main():
    started = time.perf_counter()
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True); smoke()
    manifest = read(PRE/"SHA256SUMS.json")
    for filename in ("fit_acquisition.json", "text.model", "protocol.json"):
        assert sha((PRE/filename).read_bytes()) == manifest[filename]
    sp = spm.SentencePieceProcessor(model_file=str(PRE/"text.model"))
    expected = {r["id"]: r for r in read(PRE/"fit_acquisition.json") if r["status"] == "admitted"}
    assert len(expected) == 1023
    raw = source.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"], 24*1024*1024)
    assert sha(raw) == old.ANNOT_SHA
    # The full public annotation file is read for lookup; only historical FIT
    # caption content is accessed by the selector and learner. No TEST poses.
    rows = {r["id"]: q for r in data.read_t(raw) if r["id"] in expected and (q := old.eligible(r)) is not None}
    assert all(r["split"] == "train" for r in rows.values())
    ids = select_ids(expected, rows, sp)
    episodes = {i: rows[i]["video_ref"] for i in ids}
    refs = [clean(rows[i]["text"]) for i in ids]
    protocol = {"stage": "T50", "objective": "test FIT-only free-generation learnability, random initialized conditional decoder",
                "ids": ids, "episodes": episodes, "clips": len(ids), "recordings": len(set(episodes.values())),
                "historical_parent_fit": 1023, "selection": "fixed64; FIT BPE length5..32, source duration1.3..12 and >=48 native frames; hash-ranked episode round-robin",
                "source_revision": old.REV, "annotation_sha256": old.ANNOT_SHA,
                "tokenizer_sha256": manifest["text.model"], "parent_fit_sha256": manifest["fit_acquisition.json"],
                "seeds": SEEDS, "modes": MODES, "epochs": EPOCHS, "batch": BS, "d": D, "embedding": EMB, "input_dim": FD,
                "feature_edges": EDGES, "sampling": "fixed48 offline full clip; explicit masks, real dt, duration; not real time",
                "controls": CONDITIONS, "criterion_descriptive": "FIT exact>=52/64 and drop>=32 exact under wrong geometry; no promotion or held-out inference",
                "checkpoint_selection": "final epoch160 fixed for every model", "cal_acquired": False, "dev_acquired": False, "test_acquired": False,
                "comparability": "different task from V6.2 isolated-sign classifier; semantic reference T42/T49 failures remain historical, not recomputed on thisFITsubset",
                "limitations": "FIT memorization is not semantic generalization; no gloss/word rules, pretrained LM, target references at generation, or physical camera"}
    # Bound the uncompressed weight payload before spending training compute.
    probe_parameters = sum(p.numel() for p in Net(sp.vocab_size()).parameters())
    assert probe_parameters*4*len(SEEDS)*len(MODES)*4/3+1_000_000 < envelope.MAX_LOG_BYTES
    protocol["parameters_per_arm"] = probe_parameters
    dump("protocol.json", protocol); emit("T50_PROTOCOL", {k: v for k, v in protocol.items() if k not in ("ids", "episodes", "feature_edges")})
    # Freeze every ID before any selected source geometry is acquired.
    acquired = source.acquire("fit64", rows, {i: expected[i] for i in ids}, True)
    assert set(acquired) == set(ids)
    native = sampled(acquired)
    y = nn.utils.rnn.pad_sequence([torch.tensor([BOS]+sp.encode(t, out_type=int)+[EOS]) for t in refs], batch_first=True)
    # Pair each clip with a different clip from the same recording when possible.
    # This is a negative source intervention, not a certified linguistic opposite.
    donors = {}
    reference_by_id = dict(zip(ids, refs))
    for cid in ids:
        candidates = [i for i in ids if i != cid and episodes[i] == episodes[cid] and reference_by_id[i] != reference_by_id[cid]]
        if not candidates:
            candidates = [i for i in ids if i != cid and reference_by_id[i] != reference_by_id[cid]]
        assert candidates, "no distinct-reference donor; frozen cohort cannot be replaced"
        donors[cid] = min(candidates, key=lambda i: (abs(native[cid][3]-native[i][3]), sha(i.encode())))
    dump("controls.json", {"donors": donors, "same_recording_donors": sum(episodes[i] == episodes[j] for i,j in donors.items()),
                           "different_reference_donors": sum(reference_by_id[i] != reference_by_id[j] for i,j in donors.items()),
                           "mask_shuffle": "coordinates permuted, original point mask and clock preserved",
                           "wrong_source": "donor coordinates with original point mask and clock; no text supplied to generation",
                           "static": "valid temporal coordinate means, original point masks and clock retained"})
    models = {}; histories = {}; public_results = {}; private_predictions = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed); agenda = []
        for _ in range(EPOCHS):
            order = rng.permutation(len(ids)).tolist(); agenda.append([order[k:k+BS] for k in range(0,len(order),BS)])
        dump(f"schedule_{seed}.json", agenda)
        for mode in MODES:
            name = f"{seed}_{mode}"
            x = torch.from_numpy(np.stack([features(native[cid], mode) for cid in ids]))
            net, history = train(seed, mode, x, y, agenda, sp.vocab_size(), refs, ids, episodes, sp)
            histories[name] = history
            models[name] = net
        assert len({histories[f"{seed}_{m}"]["initial_state_sha256"] for m in MODES}) == 1
    assert len({h["parameters"] for h in histories.values()}) == 1
    dump("frozen.json", {"protocol_sha256": sha((OUT/"protocol.json").read_bytes()), "models": histories,
                         "cal_opened": False, "dev_opened": False, "test_opened": False})
    for name, net in models.items():
        mode = name.split("_")[1]
        public_results[name] = {}
        private_predictions[name] = {}
        for kind in CONDITIONS:
            inputs = [intervene(native[cid], kind, cid, native[donors[cid]]) for cid in ids]
            z = torch.from_numpy(np.stack([features(q, mode) for q in inputs]))
            t0 = time.perf_counter(); gens = greedy(net, z, sp); elapsed = time.perf_counter()-t0
            result = metrics(gens, refs, ids, episodes)
            result["teacher_forced_tokens"] = token_metrics(net, z, y)
            result["generation_seconds"] = elapsed
            result["generation_ms_per_clip_batch16"] = elapsed*1000/len(ids)
            if kind in ("blank", "zero"):
                _, admission = gated_generate(net, z, inputs, sp, greedy)
                assert admission["decoder_inputs"] == 0 and admission["abstentions"] == len(ids)
                result["executed_integrity_gate"] = admission
            public_results[name][kind] = result
            private_predictions[name][kind] = {cid: {"prediction": g[0], "reference": ref, "token_ids": g[2], "eos": g[1]} for cid,g,ref in zip(ids,gens,refs)}
            emit("T50_RESULT", {"model": name, "condition": kind, **result["summary"]})
    dump("results.json", public_results)
    dump("private_predictions.json", private_predictions)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    dump("runtime.json", {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                          "numpy": np.__version__, "sacrebleu": sacrebleu.__version__, "threads": torch.get_num_threads(),
                          "wall_seconds": time.perf_counter()-started, "rss_max_kib_linux": usage.ru_maxrss,
                          "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
                          "camera_measured": False, "bert_score_available": False, "certified_factual_error_audit": False})
    sums = {p.name: sha(p.read_bytes()) for p in OUT.iterdir() if p.is_file() and p.name != "SHA256SUMS.json"}
    dump("SHA256SUMS.json", sums)
    # Ciphertext-only transfer, no Actions artifact/cache storage and no corpus
    # redistribution in public logs. Reuse the owner's previously persisted key.
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(OUT.iterdir()):
            if path.is_file(): archive.writestr(path.name, path.read_bytes())
    public = pathlib.Path("requests/t50_recipient_public.pem").read_bytes()
    meta, chunks = envelope.pack(output.getvalue(), public)
    envelope.emit_envelope(meta, chunks)
    emit("T50_COMPLETE", {"clips": len(ids), "models": len(models), "epochs_each": EPOCHS,
                          "artifact_sha256": meta["plaintext_sha256"], "artifact_bytes": meta["plaintext_bytes"],
                          "fit_only": True, "promoted": False, "robust_semantic_improvement": False})


if __name__ == "__main__":
    import sys
    if "--smoke" in sys.argv:
        smoke()
    else:
        main()

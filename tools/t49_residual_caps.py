"""T49R: slope-matched residual-cap comparison on historical LSA-T.

Only FIT/CAL fitting and frozen historical DEV diagnostics; no TEST.
Captions and poses remain in the private runner cache. Output contains
residual weights, hashes, IDs, metric receipts and aggregate evidence only.
Whole-clip memory and centered convolution remain offline, not streaming.
"""
import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
import collections
import hashlib
import json
import math
import pathlib
import sys
import time
import traceback
from t49_cap_rules import capped_delta, require_nonempty_lengths

SEEDS = (461202, 461203)
CAPS = (2.0, 8.0)
ARMS = ("visual", "nuisance")
EPOCHS = 4
BATCH = 24
P = pathlib.Path("t42_frozen")
OUT = pathlib.Path("audit_t49r")
BASE_COMMIT = "a5b2073e112cb38b526ceaf0d8cd80e94383c738"


def runtime():
    global np, torch, nn, F, load_file, save_file, spm, base, ref, prev, old, data
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from safetensors.torch import load_file, save_file
    import sentencepiece as spm
    import t46_residual as base
    ref, prev, old, data = base.ref, base.prev, base.old, base.data


def emit(tag, value):
    print(tag, json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def residual_state(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items() if not k.startswith("lm.")}


def load_residual(net, state):
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("lm.") for k in missing)


def make_model(lm, vocab, cap):
    # Subclass the inspected T46 implementation: same modules and parameters.
    class SlopeMatchedResidual(base.Residual):
        def __init__(self):
            super().__init__(lm, vocab)
            capped_delta(0.0, cap, math.tanh)
            self.cap = cap

        def encode(self, x, valid):
            require_nonempty_lengths(valid.sum(1).tolist())
            clean = torch.where(valid[..., None], x, torch.zeros_like(x))
            if not torch.isfinite(clean).all():
                raise ValueError("nonfinite observed source features")
            return super().encode(clean, valid)

        def decode(self, mem, valid, t):
            require_nonempty_lengths(valid.sum(1).tolist())
            h, prior = base.lm_hidden(self.lm, t)
            logits = (self.q(h) @ self.k(mem).transpose(1, 2)) / math.sqrt(base.WIDTH)
            attention = logits.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
            raw = self.out(attention @ self.v(mem))
            return prior + capped_delta(raw, self.cap, torch.tanh)

    return SlopeMatchedResidual()


def smoke(lm=None, vocab=32):
    """Synthetic forward/backward checks; no optimizer or dataset access."""
    torch.manual_seed(SEEDS[0])
    if lm is None:
        lm = ref.Net(vocab, "language").eval().requires_grad_(False)
    x = torch.randn(2, 9, ref.FD)
    valid = torch.tensor([[1] * 9, [1] * 5 + [0] * 4], dtype=torch.bool)
    target = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 0]])
    a = make_model(lm, vocab, 2.0).eval()
    b = make_model(lm, vocab, 8.0).eval()
    load_residual(b, residual_state(a))
    _, prior = base.lm_hidden(lm, target)
    assert torch.equal(a(x, valid, target), prior)
    assert torch.equal(b(x, valid, target), prior)
    # First backward only updates the zero-initialized output projection.
    a.train()
    a(x, valid, target).square().mean().backward()
    assert a.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.count_nonzero() == 0
               for n, p in a.named_parameters() if not n.startswith(("lm.", "out.")))
    with torch.no_grad():
        a.out.weight.normal_(0, .02)
    a.zero_grad(set_to_none=True)
    a(x, valid, target).square().mean().backward()
    for layer in (a.src, a.temporal, a.q, a.k, a.v, a.out):
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in lm.parameters())
    a.eval()
    original = a(x, valid, target)
    padded = x.clone()
    padded[~valid] = float("nan")
    assert torch.equal(original, a(padded, valid, target))
    future = target.clone()
    future[:, 3] = 9
    assert torch.allclose(original[:, :3], a(x, valid, future)[:, :3], atol=2e-6, rtol=1e-5)
    assert not torch.allclose(original, a(torch.zeros_like(x), valid, target))
    for xx, mask in ((x, torch.zeros_like(valid)), (x[:, :0], valid[:, :0])):
        try:
            a(xx, mask, target)
        except ValueError as exc:
            assert "empty source" in str(exc)
        else:
            raise AssertionError("blank stream reached the language model")
    bad = x.clone()
    bad[0, 0, 0] = float("nan")
    try:
        a(bad, valid, target)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite observed input was accepted")
    legacy = base.Residual(lm, vocab).eval()
    legacy.load_state_dict(a.state_dict())
    assert torch.equal(original, legacy(x, valid, target))
    raw = torch.tensor([2., -2.])
    z = torch.tensor([0., 6.])
    assert (z + capped_delta(raw, 2., torch.tanh)).argmax() == 1
    assert (z + capped_delta(raw, 8., torch.tanh)).argmax() == 0
    for cap in CAPS:
        zero = torch.zeros(2, requires_grad=True)
        derivative, = torch.autograd.grad(capped_delta(zero, cap, torch.tanh).sum(), zero)
        assert torch.equal(derivative, torch.full_like(zero, 2.))
    result = {"cap2_matches_t46": True, "initial_logits_identical": True,
              "initial_slope_two": True, "cap8_corrects_margin_six": True,
              "zero_init_gradient_delay_expected": True, "visual_gradients_connected": True,
              "padding_invariant": True, "target_prefix_causal": True,
              "blank_stream_rejected": True, "finite_observed_input_required": True,
              "frozen_language_gradients_absent": True, "training": False}
    emit("T49R_SMOKE", result)
    return result


def make_agenda(ids, seed):
    rng = np.random.default_rng(seed)
    agenda = []
    for _ in range(EPOCHS):
        order = [ids[k] for k in rng.permutation(len(ids))]
        agenda.append([order[i:i + BATCH] for i in range(0, len(order), BATCH)])
    return agenda


def train(label, lm, vocab, cap, src, cal, ys, cy, agenda, cids, state):
    started = time.monotonic()
    net = make_model(lm, vocab, cap)
    load_residual(net, state)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.001, weight_decay=.004)
    best = None
    history = []
    first_gradients = []
    step = 0
    for epoch, groups in enumerate(agenda, 1):
        net.train()
        losses = []
        for ids in groups:
            x, valid, y = ref.batch(src, ys, ids)
            nll, _ = ref.nll_per(net(x, valid, y[:, :-1]), y)
            loss = nll.mean()  # Exactly T46 visual_ce's sequence-mean objective.
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            assert all(p.grad is None for p in lm.parameters())
            if step < 2:
                first_gradients.append({"step": step + 1, "norms": {
                    n: float(p.grad.norm()) for n, p in net.named_parameters()
                    if not n.startswith("lm.") and p.grad is not None}})
            norm = nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.)
            assert torch.isfinite(norm)
            opt.step()
            step += 1
            losses.append(float(loss.detach()))
        cal_nll = ref.val_loss(net, cal, cy, cids)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "cal_token_nll": cal_nll}
        history.append(record)
        emit("T49R_EPOCH", {"model": label, **record})
        if best is None or cal_nll < best[0]:
            best = (cal_nll, residual_state(net), epoch)
    load_residual(net, best[1])
    path = OUT / (label + ".safetensors")
    save_file(best[1], str(path), metadata={"cap": str(cap), "formula": "cap*tanh(2*raw/cap)", "parent": BASE_COMMIT})
    restored = make_model(lm, vocab, cap).eval()
    load_residual(restored, load_file(str(path)))
    xx, vv, yy = ref.batch(cal, cy, cids[:2])
    net.eval()
    with torch.inference_mode():
        assert torch.equal(net(xx, vv, yy[:, :-1]), restored(xx, vv, yy[:, :-1]))
    record = {"cap": cap, "selected_epoch": best[2], "history": history,
              "sha256": ref.sha(path), "trainable_parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
              "initial_gradients": first_gradients, "reload_exact": True,
              "fit_seconds": time.monotonic() - started, "updates": step}
    emit("T49R_FROZEN_MODEL", {"model": label, **record})
    return net, record


def generation_report(generation, refs, rows, baseline=None):
    metrics = base.metrics(generation, refs)
    receipts = ref.eval_generation(generation, refs)["rows"]
    by_episode = {}
    groups = collections.defaultdict(list)
    for i in refs:
        groups[rows[i]["video_ref"]].append(i)
    for episode, ids in sorted(groups.items()):
        r = {i: refs[i] for i in ids}
        by_episode[episode] = base.metrics({i: generation[i] for i in ids}, r)
    if baseline is not None:
        metrics["predictions_changed_from_original"] = sum(generation[i][0] != baseline[i][0] for i in refs)
    return {"summary": metrics, "by_episode": by_episode, "rows": receipts}


def wrong_clip_margins(net, src, targets, partners, rows):
    ids = sorted(partners)
    if not ids:
        return {"clips": 0, "scope": "no eligible same-recording negative"}
    result = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH):
            anchors = ids[start:start + BATCH]
            x, valid, y = ref.batch(src, targets, anchors)
            good, _ = ref.nll_per(net(x, valid, y[:, :-1]), y)
            x, valid, y = ref.batch(src, targets, [partners[i] for i in anchors], targets=anchors)
            wrong, _ = ref.nll_per(net(x, valid, y[:, :-1]), y)
            for i, a, b in zip(anchors, good.tolist(), wrong.tolist()):
                result.append({"id": i, "wrong_id": partners[i], "episode": rows[i]["video_ref"],
                               "correct_token_nll": a, "wrong_token_nll": b, "margin": b - a})
    by_episode = {}
    for episode in sorted({r["episode"] for r in result}):
        values = [r["margin"] for r in result if r["episode"] == episode]
        by_episode[episode] = {"clips": len(values), "mean_margin": float(np.mean(values)),
                               "correct_better": sum(v > ref.EPS for v in values)}
    values = [r["margin"] for r in result]
    return {"clips": len(result), "mean_margin": float(np.mean(values)),
            "correct_better": sum(v > ref.EPS for v in values),
            "ties": sum(abs(v) <= ref.EPS for v in values), "by_episode": by_episode, "rows": result,
            "scope": "teacher-forced same-recording, similar-length, low lexical-overlap control; not certified contrary meanings"}


def main():
    started = time.monotonic()
    runtime()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if "--smoke" in sys.argv:
        smoke()
        return
    OUT.mkdir(exist_ok=True)
    prev.OUT = OUT
    prev.CACHE = pathlib.Path("_t49r_private_cache")
    prev.CACHE.mkdir(exist_ok=True)
    manifest = ref.read(P / "SHA256SUMS.json")
    assert all(ref.sha(P / name) == value for name, value in manifest.items())
    protocol, frozen = ref.read(P / "protocol.json"), ref.read(P / "frozen.json")
    assert ref.sha(P / "protocol.json") == frozen["protocol_sha256"]
    assert ref.sha(P / "text.model") == frozen["tokenizer_sha256"]
    sp = spm.SentencePieceProcessor(model_file=str(P / "text.model"))
    lm = ref.Net(sp.vocab_size(), "language")
    lm.load_state_dict(load_file(str(P / "language.safetensors")), strict=True)
    lm.eval().requires_grad_(False)
    dump("smoke.json", smoke(lm, sp.vocab_size()))
    expected = {s: {r["id"]: r for r in ref.read(P / (s + "_acquisition.json")) if r["status"] == "admitted"}
                for s in ("fit", "cal", "dev")}
    assert [len(expected[s]) for s in ("fit", "cal", "dev")] == [1023, 144, 238]
    episodes = {s: {r["episode"] for r in expected[s].values()} for s in expected}
    for a, b in (("fit", "cal"), ("fit", "dev"), ("cal", "dev")):
        assert not set(expected[a]) & set(expected[b])
        assert not episodes[a] & episodes[b]
    raw = prev.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"], 24 * 1024 * 1024)
    assert hashlib.sha256(raw).hexdigest() == old.ANNOT_SHA == protocol["annotation_sha256"]
    wanted = set().union(*(set(v) for v in expected.values()))
    rows = {r["id"]: q for r in data.read_t(raw) if r["split"] in ("train", "dev") and r["id"] in wanted
            and (q := old.eligible(r)) is not None}
    assert set(rows) == wanted
    ff = prev.acquire("fit", rows, expected["fit"], True)
    cc = prev.acquire("cal", rows, expected["cal"], True)
    ids, cids = sorted(ff), protocol["cal_ids"]
    texts = {i: ref.clean(rows[i]["text"]) for i in ids}
    cal_text = {i: ref.clean(rows[i]["text"]) for i in cids}
    ys = {i: ref.tokens(sp, t) for i, t in texts.items()}
    cy = {i: ref.tokens(sp, t) for i, t in cal_text.items()}
    src, cal = ref.view(ff, "original"), ref.view(cc, "original")
    zero, cal_zero = ref.view(ff, "zero"), ref.view(cc, "zero")
    agendas = {seed: make_agenda(ids, seed) for seed in SEEDS}
    spec = {"experiment": "T49R_20261203", "base_commit": BASE_COMMIT,
            "formula": "delta=cap*tanh(2*raw/cap)", "caps": CAPS, "seeds": SEEDS,
            "initial_slope": 2, "arms": ARMS, "epochs": EPOCHS, "batch": BATCH,
            "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .004, "grad_clip": 1.},
            "loss": "sequence-mean teacher-forced CE, identical to T46 visual_ce; no contrast loss",
            "selection": "minimum CAL token NLL independently per arm; ties choose earlier epoch",
            "fit": len(ff), "cal": len(cc), "dev": len(expected["dev"]),
            "recordings": {s: len(e) for s, e in episodes.items()},
            "agenda_sha256": {str(k): digest(v) for k, v in agendas.items()},
            "parent_lm_sha256": manifest["language.safetensors"],
            "parent_tokenizer_sha256": manifest["text.model"], "annotation_sha256": old.ANNOT_SHA,
            "source_revision": protocol["source_revision"],
            "controls": ["zero", "static", "reverse", "shuffle", "wrong_clip_same_recording"],
            "test_used": False, "dev_reused": True,
            "scope": "historical offline whole-clip translation pilot; cap feasibility does not imply semantics or causal streaming"}
    dump("protocol.json", spec)
    dump("schedules.json", {str(k): v for k, v in agendas.items()})
    emit("T49R_PROTOCOL", spec)
    models, trained = {}, {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = residual_state(make_model(lm, sp.vocab_size(), 2.))
        init_path = OUT / ("initial_" + str(seed) + ".safetensors")
        save_file(initial, str(init_path))
        for cap in CAPS:
            for arm in ARMS:
                torch.manual_seed(seed)
                label = f"s{seed}_{arm}_cap{int(cap)}"
                s, c = (zero, cal_zero) if arm == "nuisance" else (src, cal)
                models[label], trained[label] = train(label, lm, sp.vocab_size(), cap, s, c, ys, cy,
                                                       agendas[seed], cids, initial)
                trained[label].update(seed=seed, arm=arm, initial_sha256=ref.sha(init_path))
                dump("training_checkpoint.json", trained)
    dump("frozen.json", {"models": trained, "protocol_sha256": ref.sha(OUT / "protocol.json"),
                         "dev_poses_acquired": False, "test_used": False})
    del src, cal, zero, cal_zero
    # No model or hyperparameter may change after this boundary.
    dd = prev.acquire("dev", rows, expected["dev"], True)
    dids = protocol["dev_ids"]
    refs = {i: ref.clean(rows[i]["text"]) for i in dids}
    dy = {i: ref.tokens(sp, t) for i, t in refs.items()}
    original, dev_zero = ref.view(dd, "original"), ref.view(dd, "zero")
    partners = base.partners(dids, rows, original, refs)
    dump("wrong_clip_pairs.json", {"partners": partners, "sha256": digest(partners),
                                  "policy": "same recording; duration ratio 0.75..1.33334; content-word Jaccard <=0.2; not semantic annotation"})
    reports = {}
    for label, net in models.items():
        nuisance = trained[label]["arm"] == "nuisance"
        source = dev_zero if nuisance else original
        generation = base.greedy(net, source, dids, sp, frozen["max_generation_tokens"])
        report = generation_report(generation, refs, rows)
        reports[label] = report["summary"]
        dump(label + "_original.json", report)
        emit("T49R_DEV", {"model": label, "view": "original", **report["summary"]})
        margins = wrong_clip_margins(net, source, dy, partners, rows)
        dump(label + "_wrong_clip_nll.json", margins)
        emit("T49R_WRONG_CLIP", {"model": label, **{k: v for k, v in margins.items() if k not in ("rows", "by_episode")}})
        if not nuisance:
            for kind in ("zero", "static", "reverse", "shuffle"):
                altered = dev_zero if kind == "zero" else ref.view(dd, kind)
                pred = base.greedy(net, altered, dids, sp, frozen["max_generation_tokens"])
                record = generation_report(pred, refs, rows, generation)
                dump(label + "_" + kind + ".json", record)
                emit("T49R_DEV", {"model": label, "view": kind, **record["summary"]})
        if partners:
            anchors = sorted(partners)
            wrong_source = {i: source[partners[i]] for i in anchors}
            wrong_refs = {i: refs[i] for i in anchors}
            pred = base.greedy(net, wrong_source, anchors, sp, frozen["max_generation_tokens"])
            record = generation_report(pred, wrong_refs, rows, generation)
            record["original_same_subset"] = base.metrics({i: generation[i] for i in anchors}, wrong_refs)
            dump(label + "_wrong_clip_generation.json", record)
            emit("T49R_DEV", {"model": label, "view": "wrong_clip_same_recording", **record["summary"]})
    lm_generation = base.greedy(lm, original, dids, sp, frozen["max_generation_tokens"])
    lm_report = generation_report(lm_generation, refs, rows)
    dump("t42_language.json", lm_report)
    assert ref.sha(P / "language.safetensors") == manifest["language.safetensors"]
    summary = {"models": reports, "language": lm_report["summary"], "models_trained": len(models),
               "fit": len(ff), "cal": len(cc), "dev": len(dd), "wrong_clip_anchors": len(partners),
               "test_used": False, "elapsed_seconds": time.monotonic() - started,
               "claim": "measurement only; no automatic model promotion; historical DEV and weak caption negatives",
               "scope": "offline whole-clip memory, no causal streaming or new-signer claim"}
    dump("summary.json", summary)
    dump("SHA256SUMS.json", {p.name: ref.sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "SHA256SUMS.json"})
    emit("T49R_COMPLETE", summary)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "--smoke" not in sys.argv:
            OUT.mkdir(exist_ok=True)
            dump("failure.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise

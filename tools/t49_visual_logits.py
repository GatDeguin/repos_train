"""T49: unbounded multimodal logits, trainable language weight, paired CE arms.

The native T42 cohort and its historical DEV are retained. This is an offline
research pilot; there is no claim of incremental translation or blind validation.
Only model heads, hashes and aggregate/per-item statistics are exported.
"""
import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
import collections
import hashlib
import json
import math
import pathlib
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
import sentencepiece as spm
import t46_residual as parent
from t46_residual import ref, prev, old, data
from t49_logits import combine_logits

P = pathlib.Path("t42_frozen")
OUT = pathlib.Path("audit_t49")
OUT.mkdir(exist_ok=True)
prev.OUT = OUT
prev.CACHE = pathlib.Path("_t49_private_cache")
prev.CACHE.mkdir(exist_ok=True)
SEEDS = (491203, 491204)
ARMS = ("visual_ce", "nuisance_ce")
EPOCHS, BATCH, WIDTH = 8, 24, 96
VIEWS = ("original", "zero", "static", "shuffle", "reverse")


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False), encoding="utf-8")


def emit(tag, value):
    print(tag, json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


class VisualLogits(nn.Module):
    def __init__(self, lm, vocab):
        super().__init__()
        self.lm = lm
        self.mode = "visual"
        self.src = nn.Linear(ref.FD, WIDTH)
        self.temporal = nn.Conv1d(WIDTH, WIDTH, 5, padding=2)
        self.norm = nn.LayerNorm(WIDTH)
        self.q = nn.Linear(ref.D, WIDTH)
        self.k = nn.Linear(WIDTH, WIDTH)
        self.v = nn.Linear(WIDTH, WIDTH)
        self.fuse = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, vocab)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.prior_raw_weight = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.lm.eval().requires_grad_(False)

    def prior_weight(self):
        return F.softplus(self.prior_raw_weight)

    def train(self, mode=True):
        super().train(mode)
        self.lm.eval()
        return self

    def encode(self, x, valid):
        if not valid.any(1).all():
            raise ValueError("Empty source must abstain before decoding")
        h = F.gelu(self.src(torch.where(valid[..., None], x, torch.zeros_like(x))))
        h = h.masked_fill(~valid[..., None], 0)
        h = self.norm(h + F.gelu(self.temporal(h.transpose(1, 2)).transpose(1, 2)))
        return h.masked_fill(~valid[..., None], 0)

    def decode(self, mem, valid, tokens):
        hidden, prior = parent.lm_hidden(self.lm, tokens)
        query = self.q(hidden)
        score = (query @ self.k(mem).transpose(1, 2)) / math.sqrt(WIDTH)
        attention = score.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        visual = self.out(F.gelu(self.fuse(query + attention @ self.v(mem))))
        return combine_logits(prior, visual, self.prior_weight())

    def forward(self, x, valid, tokens):
        return self.decode(self.encode(x, valid), valid, tokens)


def head_state(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()
            if not k.startswith("lm.")}


def restore(net, state):
    missing, extra = net.load_state_dict(state, strict=False)
    assert not extra and missing and all(k.startswith("lm.") for k in missing)


def state_digest(net):
    h = hashlib.sha256()
    for name, value in sorted(head_state(net).items()):
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def smoke():
    torch.manual_seed(491203)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    lm = ref.Net(32, "language").eval()
    net = VisualLogits(lm, 32).eval()
    x = torch.randn(2, 9, ref.FD)
    mask = torch.tensor([[1]*9, [1]*5+[0]*4], dtype=torch.bool)
    tokens = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 0]])
    _, prior = parent.lm_hidden(lm, tokens)
    assert torch.equal(net(x, mask, tokens), prior)
    # The actual learned head can overturn a finite language-prior margin.
    with torch.no_grad():
        net.out.bias[9] = float((prior.max(-1).values-prior[..., 9]).max()) + 1
    assert (net(x, mask, tokens).argmax(-1) == 9).all()
    with torch.no_grad():
        net.out.bias.zero_()
        net.out.weight.normal_(0, .02)
    actual = net(x, mask, tokens)
    altered = x.clone()
    altered[~mask] = 1e6
    assert torch.allclose(actual, net(altered, mask, tokens), atol=2e-6, rtol=1e-5)
    future = tokens.clone()
    future[:, 3] = 12
    assert torch.allclose(actual[:, :3], net(x, mask, future)[:, :3], atol=2e-6, rtol=1e-5)
    assert not torch.allclose(actual, net(torch.zeros_like(x), mask, tokens))
    try:
        net.encode(x, torch.zeros_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError("Empty source was accepted")
    net.train()
    net(x, mask, tokens).square().mean().backward()
    assert all(p.grad is None for p in lm.parameters())
    trainable = [p for p in net.parameters() if p.requires_grad]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert net.src.weight.grad.abs().sum() > 0
    assert net.prior_raw_weight.grad.abs() > 0
    emit("T49_SMOKE", {"actual_head_prior_override": True, "padding": True,
                      "target_prefix_isolation": True, "geometry_sensitivity_fixture": True,
                      "empty_source_rejected": True, "frozen_lm": True,
                      "finite_gradients_all_trainable_parameters": True})


def train(seed, arm, lm, src, cal, ys, cy, agenda, cids, vocab):
    torch.manual_seed(seed)
    net = VisualLogits(lm, vocab)
    initial = state_digest(net)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.004)
    best, history = None, []
    for epoch, groups in enumerate(agenda, 1):
        net.train()
        losses = []
        for ids in groups:
            x, valid, y = ref.batch(src, ys, ids)
            nll, _ = ref.nll_per(net(x, valid, y[:, :-1]), y)
            loss = nll.mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            losses.append(float(loss.detach()))
        cal_nll = ref.val_loss(net, cal, cy, cids)
        item = {"epoch": epoch, "train_nll": float(np.mean(losses)),
                "cal_nll": cal_nll, "prior_weight": float(net.prior_weight().detach())}
        history.append(item)
        emit("T49_EPOCH", {"seed": seed, "arm": arm, **item})
        if best is None or cal_nll < best[0]:
            best = (cal_nll, head_state(net), epoch)
    restore(net, best[1])
    file = OUT / f"{seed}_{arm}.safetensors"
    save_file(head_state(net), str(file))
    return net.eval(), {"epoch": best[2], "cal_nll": best[0], "history": history,
                        "prior_weight": float(net.prior_weight().detach()),
                        "sha256": sha(file), "initial_state_sha256": initial,
                        "trainable_parameters": sum(p.numel() for p in params)}


def generation(generated, references, rows):
    result = ref.eval_generation(generated, references)
    extra = parent.metrics(generated, references)
    result.update({k: extra[k] for k in ("chrfpp", "cer")})
    by_episode = collections.defaultdict(list)
    for r in result["rows"]:
        r["episode"] = rows[r["id"]]["video_ref"]
        by_episode[r["episode"]].append(r)
    result["by_episode"] = {
        episode: {"clips": len(rr), "wer": sum(r["edit"] for r in rr)/max(1, sum(r["ref_words"] for r in rr)),
                  "exact": sum(r["exact"] for r in rr), "eos": sum(r["eos"] for r in rr),
                  "generated_words": sum(r["generated_words"] for r in rr)}
        for episode, rr in sorted(by_episode.items())}
    result["macro_wer"] = float(np.mean([r["wer"] for r in result["by_episode"].values()]))
    return result


def effect(original, intervened):
    changed, frames, same_metadata = 0, 0, True
    for cid, a in original.items():
        b = intervened[cid]
        assert a.shape == b.shape
        changed += int((a[:, :2*ref.K] != b[:, :2*ref.K]).any(1).sum())
        frames += len(a)
        same_metadata &= torch.equal(a[:, 2*ref.K:], b[:, 2*ref.K:])
    return {"coordinate_frames_changed": changed, "frames": frames,
            "changed_fraction": changed/max(1, frames),
            "mask_and_duration_identical": same_metadata}


def main():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    smoke()
    manifest = read(P / "SHA256SUMS.json")
    assert all(sha(P/k) == value for k, value in manifest.items())
    pr, frozen = read(P / "protocol.json"), read(P / "frozen.json")
    assert sha(P / "protocol.json") == frozen["protocol_sha256"]
    assert sha(P / "text.model") == frozen["tokenizer_sha256"]
    sp = spm.SentencePieceProcessor(model_file=str(P / "text.model"))
    lm = ref.Net(sp.vocab_size(), "language")
    lm.load_state_dict(load_file(str(P / "language.safetensors")), strict=True)
    lm.eval().requires_grad_(False)
    expected = {s: {r["id"]: r for r in read(P/(s+"_acquisition.json")) if r["status"] == "admitted"}
                for s in ("fit", "cal", "dev")}
    assert {s: len(v) for s, v in expected.items()} == {"fit": 1023, "cal": 144, "dev": 238}
    episodes = {s: {r["episode"] for r in vv.values()} for s, vv in expected.items()}
    for a, b in (("fit", "cal"), ("fit", "dev"), ("cal", "dev")):
        assert not (set(expected[a]) & set(expected[b]))
        assert not (episodes[a] & episodes[b])
    raw = prev.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"], 24*1024*1024)
    assert hashlib.sha256(raw).hexdigest() == old.ANNOT_SHA == pr["annotation_sha256"]
    rows = {r["id"]: q for r in data.read_t(raw)
            if r["split"] in ("train", "dev") and (q := old.eligible(r)) is not None}
    ff = prev.acquire("fit", rows, expected["fit"], True)
    cc = prev.acquire("cal", rows, expected["cal"], True)
    src, cal = ref.view(ff, "original"), ref.view(cc, "original")
    zero, cz = ref.view(ff, "zero"), ref.view(cc, "zero")
    for orig, null in ((src, zero), (cal, cz)):
        for cid in orig:
            assert not null[cid][:, :2*ref.K].any()
            assert torch.equal(orig[cid][:, 2*ref.K:], null[cid][:, 2*ref.K:])
    ids, cids = sorted(ff), pr["cal_ids"]
    ys = {i: ref.tokens(sp, ref.clean(rows[i]["text"])) for i in ids}
    cy = {i: ref.tokens(sp, ref.clean(rows[i]["text"])) for i in cids}
    protocol = {"name": "T49 unbounded multimodal head and learned prior weight",
                "cohort": {s: len(v) for s, v in expected.items()},
                "episodes": {s: len(v) for s, v in episodes.items()},
                "seeds": SEEDS, "arms": ARMS, "epochs": EPOCHS, "batch": BATCH,
                "parent_frozen_sha256": sha(P/"frozen.json"),
                "source_revision": pr["source_revision"], "annotation_sha256": old.ANNOT_SHA,
                "language_sha256": sha(P/"language.safetensors"),
                "head": "Unbounded logits from frozen text hidden state and visual attention, plus learned nonnegative scalar times frozen language logits. Initial scalar 1; zero initialized output.",
                "loss": "Identical per-sequence CE, optimizer, initial weights and schedule in both arms; no contrastive loss.",
                "selection": "Lowest CAL token NLL per arm/seed; no cross-seed winner or DEV selection.",
                "controls": "Trained nuisance CE retains exact masks, lengths, duration. Original/zero/static/shuffle/reverse generation on each selected visual checkpoint; report realized intervention. Additional zero-prior ablation is diagnostic only.",
                "scope": "Offline historical natural LSA-T subset; not full corpus, independent meaning validation or causal streaming.",
                "test_opened": False, "dev_reused": True,
                "max_generation_tokens": frozen["max_generation_tokens"]}
    dump("protocol.json", protocol)
    emit("T49_PROTOCOL", protocol)
    models, history, agendas = {}, {}, {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        agenda = []
        for _ in range(EPOCHS):
            order = [ids[i] for i in rng.permutation(len(ids))]
            groups = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
            agenda.append(groups)
        agendas[str(seed)] = agenda
        for arm in ARMS:
            a, b = (src, cal) if arm == "visual_ce" else (zero, cz)
            key = f"{seed}_{arm}"
            models[key], history[key] = train(seed, arm, lm, a, b, ys, cy, agenda, cids, sp.vocab_size())
            dump("checkpoint.json", history)
        assert history[f"{seed}_visual_ce"]["initial_state_sha256"] == history[f"{seed}_nuisance_ce"]["initial_state_sha256"]
    dump("schedules.json", agendas)
    dump("frozen.json", {"protocol_sha256": sha(OUT/"protocol.json"),
                         "schedule_sha256": sha(OUT/"schedules.json"), "models": history,
                         "DEV_opened": False, "TEST_opened": False})
    emit("T49_FROZEN", {k: {j: v[j] for j in ("epoch", "cal_nll", "prior_weight", "sha256")}
                        for k, v in history.items()})
    del src, cal, zero, cz
    dd = prev.acquire("dev", rows, expected["dev"], True)
    dids = pr["dev_ids"]
    pairs = [tuple(dids[i:i+2]) for i in range(0, len(dids), 2)]
    refs = {i: ref.clean(rows[i]["text"]) for i in dids}
    dy = {i: ref.tokens(sp, t) for i, t in refs.items()}
    views = {kind: ref.view(dd, kind) for kind in VIEWS}
    interventions = {k: effect(views["original"], v) for k, v in views.items()}
    dump("interventions.json", interventions)
    assert interventions["zero"]["mask_and_duration_identical"]
    results, checks = {}, 0
    for name, trained in models.items():
        file = OUT/(name+".safetensors")
        assert sha(file) == history[name]["sha256"]
        net = VisualLogits(lm, sp.vocab_size()).eval()
        restore(net, load_file(str(file)))
        kinds = VIEWS if name.endswith("visual_ce") else ("zero",)
        for kind in kinds:
            v = views[kind]
            mat = ref.matrices(net, v, dy, pairs)
            generated = parent.greedy(net, v, dids, sp, frozen["max_generation_tokens"])
            gen = generation(generated, refs, rows)
            result = {"association": ref.metric(mat), "matrices": mat.tolist(), "generation": gen}
            results[name+"_"+kind] = result
            emit("T49_DEV", {"model": name, "view": kind, "association": result["association"],
                             "generation": {k: val for k, val in gen.items() if k not in ("rows", "by_episode")}})
        # Check saved head inference independently of the in-memory trained instance.
        qids = dids[:8]
        x, m, y = ref.batch(views["original"], dy, qids)
        with torch.inference_mode():
            a, b = net(x, m, y[:, :-1]), trained(x, m, y[:, :-1])
        assert torch.equal(a, b)
        checks += a.numel()
        if name.endswith("visual_ce"):
            with torch.no_grad():
                net.prior_raw_weight.fill_(-1000.)
            assert float(net.prior_weight()) == 0.
            v = views["original"]
            mat = ref.matrices(net, v, dy, pairs)
            g = generation(parent.greedy(net, v, dids, sp, frozen["max_generation_tokens"]), refs, rows)
            results[name+"_without_prior"] = {"association": ref.metric(mat), "matrices": mat.tolist(), "generation": g}
            emit("T49_DEV", {"model": name, "view": "without_prior", "association": ref.metric(mat),
                             "generation": {k: val for k, val in g.items() if k not in ("rows", "by_episode")}})
    base_g = generation(parent.greedy(lm, views["original"], dids, sp, frozen["max_generation_tokens"]), refs, rows)
    results["t42_language"] = {"generation": base_g}
    assert sha(P/"language.safetensors") == manifest["language.safetensors"]
    report = {"results": results, "pairs": pairs, "interventions": interventions,
              "verification": {"saved_head_reinference_values": checks, "max_difference": 0.,
                               "no_test": True, "models_trained": len(models)},
              "interpretation": "Historical pilot. A lower WER/NLL than frozen language alone is insufficient; the visual head must beat trained nuisance and destructive controls consistently. No automatic promotion."}
    dump("report.json", report)
    dump("SHA256SUMS.json", {p.name: sha(p) for p in OUT.iterdir()
                             if p.is_file() and p.name != "SHA256SUMS.json"})
    emit("T49_COMPLETE", report["verification"])


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke()
    else:
        main()

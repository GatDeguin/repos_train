"""T41: matched temporal representations on the admitted T34 natural LSA-T cohort.

Research on weak caption occurrence, not a translation/streaming validation.
Source poses and full captions stay in the runner-local cache, outside audit/.
"""
from __future__ import annotations

import os
os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="2")
import collections
import concurrent.futures as cf
import functools
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

import t30_lsat_semantic as old
import train_data as data
import lsat_pose_bridge as bridge
from t41_temporal_model import Atlas, K, FEATURE_DIM
from t41_temporal_views import features, sample_indices, sampling_receipt
from t41_temporal_downloads import PacedDownloader

OUT = Path("audit_t41")
CACHE = Path("_t41_private_cache")
PARENT = Path("t34_frozen")
SEEDS = tuple(int(s) for s in os.environ.get("T41_SEEDS", "411202,411203").split(","))
assert SEEDS and len(set(SEEDS)) == len(SEEDS)
VIEWS = ("fixed48", "physical16")
ARMS = ("visual", "nuisance")
EPOCHS = 6
BATCH = 16
PAIR_BATCH = 4
EPS = 1e-6
DOWNLOAD_WORKERS = 4
DOWNLOADS = PacedDownloader(requests_per_second=6., max_attempts=6, max_elapsed=900.,
                           reporter=lambda message: print(message, flush=True))
for directory in (OUT, CACHE):
    directory.mkdir(exist_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def admitted_pairs(stage):
    return [r for r in read(PARENT / (stage + "_acquisition.json")) if r["status"] == "admitted"]


def pair_expected(pairs):
    result = {}
    for pair in pairs:
        for member, receipt in zip(pair["members"], pair["files"]):
            assert member["id"] == receipt["id"]
            if member["id"] in result:
                assert result[member["id"]]["sha256"] == receipt["sha256"]
            result[member["id"]] = receipt
    return result


def acquire_one(task):
    row, expected = task
    receipt = {"id": row["id"], "episode": row["video_ref"], "split": row["split"],
               "expected_sha256": expected["sha256"]}
    destination = CACHE / (expected["sha256"] + ".npz")
    try:
        # Retry only transport, once centrally; deterministic hash/admission
        # failures must not multiply the bounded download retry budget.
        download = DOWNLOADS.fetch(row["pose_url"], 40 * 1024 * 1024)
        raw = download.body
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected["sha256"]:
            raise ValueError("source bytes differ from frozen T34 receipt")
        data.check_data(row, "pose", raw)
        decoded = bridge.decode(raw)
        if len(decoded["xy"]) != int(row["n_frames"]):
            raise ValueError("source/annotation frame mismatch")
        if abs(decoded["fps"] - float(row["fps"])) > .05:
            raise ValueError("source/annotation clock mismatch")
        x, mask = old.normalization(decoded)
        fps = float(decoded["fps"])
        duration = float(row["duration"])
        if x.shape != (len(mask), K, 2) or not np.isfinite(x).all():
            raise ValueError("normalized geometry contract")
        # Preserve the historic admission; do not reselect by the new view.
        ix = sample_indices(len(x), fps, "fixed48")
        if mask[ix, 33:75].mean() < .20 or mask[ix, 33:75].any(1).mean() < .55:
            raise ValueError("frozen admission no longer reproduces")
        np.savez_compressed(destination, x=x, mask=mask, fps=fps, duration=duration)
        receipt.update(status="admitted", sha256=digest, cache_sha256=sha(destination),
                       frames=len(x), fps=fps, bytes=len(raw), attempts=download.attempts,
                       source_manual_support=float(mask[:, 33:75].mean()),
                       views={v: sampling_receipt(len(x), fps, v) for v in VIEWS})
        return receipt
    except Exception as exc:
        receipt["error"] = type(exc).__name__ + ": " + str(exc)
    receipt["status"] = "rejected"
    return receipt


def acquire(stage, rows, expected, require_all):
    started = time.monotonic()
    records = []
    ordered = sorted(expected)
    for start in range(0, len(ordered), 64):
        batch = ordered[start:start + 64]
        with cf.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            records.extend(pool.map(acquire_one, [(rows[i], expected[i]) for i in batch]))
        dump(stage + "_acquisition.json", records)
        dump("transport_audit.json", DOWNLOADS.snapshot())
        if start % 512 == 0 or start + 64 >= len(ordered):
            print("T41_ACQUIRE", stage, len(records), "/", len(ordered),
                  "admitted", sum(r["status"] == "admitted" for r in records),
                  "seconds", round(time.monotonic() - started), flush=True)
    accepted = {r["id"]: r for r in records if r["status"] == "admitted"}
    if require_all and len(accepted) != len(expected):
        raise ValueError(stage + ": cannot change frozen evaluation cohort")
    if not require_all and len(accepted) < .98 * len(expected):
        raise ValueError("FIT below predeclared 98% source recovery floor")
    return accepted


class Corpus:
    def __init__(self, rows, receipts, vocabulary, idf):
        self.rows = rows
        self.receipts = receipts
        self.ids = sorted(receipts)
        self.word_index = {word: i for i, word in enumerate(vocabulary)}
        self.idf = torch.tensor(idf, dtype=torch.float32)
        self.labels = {}
        for clip_id in self.ids:
            target = torch.zeros(len(vocabulary))
            for word in rows[clip_id]["words"]:
                if word in self.word_index:
                    target[self.word_index[word]] = 1.
            self.labels[clip_id] = target

    @functools.lru_cache(maxsize=64)
    def native(self, clip_id):
        digest = self.receipts[clip_id]["sha256"]
        with np.load(CACHE / (digest + ".npz"), allow_pickle=False) as arrays:
            return arrays["x"], arrays["mask"], float(arrays["fps"]), float(arrays["duration"])

    @functools.lru_cache(maxsize=64)
    def view(self, clip_id, view, kind):
        x, mask, fps, duration = self.native(clip_id)
        seed = 411602 + int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16)
        f = features(x, mask, fps, duration, kind=kind, seed=seed)
        return f[sample_indices(len(x), fps, view)].copy()

    def batch(self, ids, view, kind):
        seq = [self.view(clip_id, view, kind) for clip_id in ids]
        longest = max(map(len, seq))
        f = torch.zeros(len(ids), longest, FEATURE_DIM)
        valid = torch.zeros(len(ids), longest, dtype=torch.bool)
        for i, array in enumerate(seq):
            f[i, :len(array)] = torch.from_numpy(array)
            valid[i, :len(array)] = True
        y = torch.stack([self.labels[clip_id] for clip_id in ids])
        z = F.normalize(y * self.idf, dim=-1)
        return f, valid, y, z

    def clear(self):
        self.native.cache_clear()
        self.view.cache_clear()


def panel_ids(pairs):
    return [m["id"] for pair in pairs for m in pair["members"]]


@torch.inference_mode()
def predict(net, corpus, ids, view, kind="original"):
    net.eval()
    evidence = []
    for start in range(0, len(ids), BATCH):
        f, valid, _, _ = corpus.batch(ids[start:start + BATCH], view, kind)
        ev, _ = net(f, valid)
        evidence.append(ev)
    return torch.cat(evidence)


def score(evidence, corpus, pairs, prior, content_indices):
    ids = panel_ids(pairs)
    target = torch.stack([corpus.labels[clip_id] for clip_id in ids])
    z = F.normalize(target * corpus.idf, dim=-1).reshape(len(pairs), 2, -1)
    y = target.reshape(len(pairs), 2, -1)
    ev = evidence.reshape(len(pairs), 2, -1)
    centered = F.normalize(ev - ev.mean(-1, keepdim=True), dim=-1)
    matrix = centered @ z.transpose(1, 2)
    different = y[:, 0] != y[:, 1]
    supported = (different & y[:, 0].bool()).any(-1) & (different & y[:, 1].bool()).any(-1)
    post = prior + ev
    metrics = old.evaluate_matrix(matrix, ev, y, supported)
    top = post.topk(5, dim=-1).indices
    hits = y.gather(-1, top)
    content = torch.tensor(content_indices, dtype=torch.long)
    content_top = content[post[..., content].topk(5, dim=-1).indices]
    content_hits = y.gather(-1, content_top)
    records = []
    for i, pair in enumerate(pairs):
        records.append({
            "episode": pair["episode"], "ids": [m["id"] for m in pair["members"]],
            "reference_indices": [torch.where(y[i, j].bool())[0].tolist() for j in range(2)],
            "supported": bool(supported[i]), "matrix": matrix[i].tolist(),
            "strict": bool(metrics["strict"][i]), "assigned": bool(metrics["assigned"][i]),
            "lexical_both": bool(metrics["lexical_both"][i]),
            "top5": top[i].tolist(), "top5_hits": hits[i].sum(-1).tolist(),
            "top1_hits": hits[i, :, 0].tolist(),
            "content_top5": content_top[i].tolist(),
            "content_top5_hits": content_hits[i].sum(-1).tolist(),
            "content_top1_hits": content_hits[i, :, 0].tolist(),
        })
    by_episode = {}
    for episode in sorted({p["episode"] for p in pairs}):
        group = [r for r in records if r["episode"] == episode]
        by_episode[episode] = {
            "pairs": len(group), "strict": sum(r["strict"] for r in group),
            "top5_hits": sum(sum(r["top5_hits"]) for r in group),
            "content_top5_hits": sum(sum(r["content_top5_hits"]) for r in group),
            "content_top1_hits": sum(sum(r["content_top1_hits"]) for r in group),
        }
    summary = {
        "pairs": len(pairs), "clips": len(ids), "supported_pairs": int(supported.sum()),
        "strict": int(metrics["strict"].sum()), "assigned": int(metrics["assigned"].sum()),
        "lexical_both": int(metrics["lexical_both"].sum()),
        "top5_hits": int(hits.sum()), "top5_slots": 5 * len(ids),
        "top1_hits": int(hits[..., 0].sum()),
        "content_top5_hits": int(content_hits.sum()), "content_top5_slots": 5 * len(ids),
        "content_top1_hits": int(content_hits[..., 0].sum()),
        "macro_strict": float(np.mean([r["strict"] / r["pairs"] for r in by_episode.values()])),
    }
    return {"summary": summary, "by_episode": by_episode, "rows": records}


def make_schedule(ids, fit_pairs, seed):
    # Dedicated RNG: dropout and sequence length cannot change data order.
    rng = np.random.default_rng(seed)
    agenda = []
    for _ in range(EPOCHS):
        permutation = [ids[i] for i in rng.permutation(len(ids))]
        pair_order = rng.permutation(len(fit_pairs))
        epoch = []
        for bi, start in enumerate(range(0, len(ids), BATCH)):
            pair_idx = pair_order[(np.arange(PAIR_BATCH) + PAIR_BATCH * bi) % len(pair_order)]
            epoch.append({"clips": permutation[start:start + BATCH],
                          "pairs": [int(i) for i in pair_idx]})
        agenda.append(epoch)
    return agenda


def multi_positive(logits, positive):
    return (torch.logsumexp(logits, -1) -
            torch.logsumexp(logits.masked_fill(~positive, -1e9), -1)).mean()


def train_one(corpus, cal_corpus, cal_pairs, fit_pairs, agenda, prior, pw,
              content_indices, warm_state, seed, view, arm):
    label = f"s{seed}_{view}_{arm}"
    torch.manual_seed(seed)
    net = Atlas(len(prior), prior)
    net.load_state_dict(warm_state, strict=True)
    net.prior.copy_(prior)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0005, weight_decay=.004)
    history = []
    best = None
    started = time.monotonic()
    total_frames = 0
    kind = "original" if arm == "visual" else "zero"
    for epoch_no, epoch in enumerate(agenda, 1):
        net.train()
        losses = []
        for batch in epoch:
            f, valid, y, z = corpus.batch(batch["clips"], view, kind)
            ev, _ = net(f, valid)
            bce = F.binary_cross_entropy_with_logits(prior + ev + pw.log(), y, pos_weight=pw)
            embedding = F.normalize(ev - ev.mean(-1, keepdim=True), dim=-1)
            logits = embedding @ z.T / .11
            positive = z @ z.T >= .90
            positive.fill_diagonal_(True)
            contrastive = (multi_positive(logits, positive) +
                           multi_positive(logits.T, positive.T)) / 2
            pair_ids = [clip for index in batch["pairs"] for clip in fit_pairs[index]]
            pf, pv, py, pz = corpus.batch(pair_ids, view, kind)
            pev, _ = net(pf, pv)
            pev = pev.reshape(-1, 2, len(prior))
            py = py.reshape_as(pev)
            pz = pz.reshape_as(pev)
            diff = py[:, 0] - py[:, 1]
            different = diff != 0
            rank = (F.softplus(-diff * (pev[:, 0] - pev[:, 1])) * different).sum()
            rank = rank / different.sum().clamp_min(1)
            pe = F.normalize(pev - pev.mean(-1, keepdim=True), dim=-1)
            s = pe @ pz.transpose(1, 2)
            margins = torch.stack((s[:, 0, 0] - s[:, 0, 1], s[:, 0, 0] - s[:, 1, 0],
                                   s[:, 1, 1] - s[:, 0, 1], s[:, 1, 1] - s[:, 1, 0]), -1)
            loss = bce + .35 * contrastive + .35 * rank + .40 * F.softplus((.025 - margins) / .09).mean()
            if not torch.isfinite(loss):
                raise ValueError(label + ": nonfinite training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
            total_frames += int(valid.sum()) + int(pv.sum())
        evidence = predict(net, cal_corpus, panel_ids(cal_pairs), view, kind)
        report = score(evidence, cal_corpus, cal_pairs, prior, content_indices)
        cy = torch.stack([cal_corpus.labels[i] for i in panel_ids(cal_pairs)])
        cal_loss = float(F.binary_cross_entropy_with_logits(prior + evidence + pw.log(), cy, pos_weight=pw))
        record = {"epoch": epoch_no, "training_loss": float(np.mean(losses)),
                  "cal_loss": cal_loss, **report["summary"]}
        history.append(record)
        # One fixed CAL rule for every arm. No DEV-driven calibration/selection.
        key = (-cal_loss, -epoch_no)
        if best is None or key > best[0]:
            best = (key, {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch_no)
        print("T41_EPOCH", label, epoch_no, json.dumps(record), flush=True)
    net.load_state_dict(best[1])
    path = OUT / (label + ".safetensors")
    save_file(net.state_dict(), str(path))
    frozen = {
        "seed": seed, "view": view, "arm": arm, "best_epoch": best[2],
        "sha256": sha(path), "epochs": EPOCHS, "history": history,
        "processed_training_frames": total_frames, "fit_seconds": time.monotonic() - started,
        "schedule_sha256": hashlib.sha256(canonical(agenda)).hexdigest(),
    }
    dump(label + "_frozen.json", frozen)
    corpus.clear()
    cal_corpus.clear()
    print("T41_FROZEN", label, frozen["best_epoch"], round(frozen["fit_seconds"]), flush=True)
    return frozen


def compare_reports(reports):
    result = {}
    for seed in SEEDS:
        prefix = "s" + str(seed) + "_"
        fixed = reports[prefix + "fixed48_visual_original"]
        variable = reports[prefix + "physical16_visual_original"]
        fzero = reports[prefix + "fixed48_visual_zero"]
        vzero = reports[prefix + "physical16_visual_zero"]
        fn = reports[prefix + "fixed48_nuisance_zero"]
        vn = reports[prefix + "physical16_nuisance_zero"]
        per_episode = []
        for episode in fixed["by_episode"]:
            f, v = fixed["by_episode"][episode], variable["by_episode"][episode]
            per_episode.append({"episode": episode, "pairs": f["pairs"],
                                "strict_difference": v["strict"] - f["strict"],
                                "strict_rate_difference": (v["strict"] - f["strict"]) / f["pairs"],
                                "content_top5_difference": v["content_top5_hits"] - f["content_top5_hits"]})
        differences = np.array([r["strict_rate_difference"] for r in per_episode])
        rng = np.random.default_rng(411900)
        boots = differences[rng.integers(0, len(differences), (10000, len(differences)))].mean(1)
        table = {name: report["summary"] for name, report in [
            ("fixed48_visual", fixed), ("physical16_visual", variable),
            ("fixed48_same_model_zero", fzero), ("physical16_same_model_zero", vzero),
            ("fixed48_trained_nuisance", fn), ("physical16_trained_nuisance", vn)]}
        result[str(seed)] = {
            "table": table, "by_episode": per_episode,
            "strict_difference": variable["summary"]["strict"] - fixed["summary"]["strict"],
            "content_top5_difference": variable["summary"]["content_top5_hits"] - fixed["summary"]["content_top5_hits"],
            "macro_strict_difference": float(differences.mean()),
            "descriptive_recording_bootstrap_95": np.quantile(boots, [.025, .975]).tolist(),
            "limitation": "Repeatedly used DEV; recording bootstrap is descriptive, not a new confirmatory test.",
        }
    return result


def main():
    started = time.monotonic()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    parent_frozen = read(PARENT / "frozen.json")
    assert sha(PARENT / "protocol.json") == parent_frozen["protocol_sha256"]
    assert sha(PARENT / "continuous.safetensors") == parent_frozen["models"]["continuous"]["sha256"]
    assert sha(PARENT / "vocab.json") == parent_frozen["T31_vocabulary_sha256"]
    vocab = read(PARENT / "vocab.json")
    fit_expected = {r["id"]: r for r in read(PARENT / "fit_acquisition.json") if r["status"] == "admitted"}
    assert len(fit_expected) == parent_frozen["fit_count"] == 4150
    cal_pairs, dev_pairs = admitted_pairs("cal"), admitted_pairs("dev")
    assert len(cal_pairs) == 72 and len(dev_pairs) == 119
    cal_expected = pair_expected(cal_pairs)
    dev_expected = pair_expected(dev_pairs)
    assert not (set(fit_expected) & set(cal_expected))
    assert not ((set(fit_expected) | set(cal_expected)) & set(dev_expected))
    protocol = {
        "experiment": "T41 temporal representation comparison", "source_snapshot_sha": "b48ec8987320f81d5bc111a90171c2840a548d6b",
        "weights_parent_commit": "6c9b01625f88b1570913d034e8d1a4c24ba03818",
        "parent_run": 46975608010, "parent_frozen_sha256": sha(PARENT / "frozen.json"),
        "source_revision": old.REV, "annotation_sha256": old.ANNOT_SHA,
        "seeds": list(SEEDS), "views": list(VIEWS), "arms": list(ARMS), "epochs": EPOCHS,
        "batch": BATCH, "pair_batch": PAIR_BATCH, "learning_rate": .0005,
        "fit_planned": len(fit_expected), "cal_pairs": len(cal_pairs), "dev_pairs": len(dev_pairs),
        "source_layout": "543 source points; same 104 xy points and boolean masks as T34",
        "physical_features": "Native-frame velocities at minimum horizons 1/16 and 1/4 seconds; actual dt; then select view. Log duration in every arm.",
        "views_definition": "fixed48 uses historical rounded linspace; physical16 nearest native frames on 16Hz grid plus endpoints, unique, no truncation.",
        "normalization": "Historical framewise shoulder normalization; GroupNorm excludes time padding; all pooling/layers mask padding.",
        "pairs": "Own masks only, both training and evaluation. Each clip encoder gets no question, choices or partner input.",
        "budget": "Identical real batches, schedules, examples and updates within each seed; variable view uses more compute, measured explicitly.",
        "initialization": "All fits start from the same frozen T34 continuous weights; all parameters train. Buffer prior recomputed from common FIT.",
        "selection": "Minimum balanced BCE on CAL over 6 epochs; tie chooses earlier epoch. No posterior grid tuning.",
        "content_vocabulary": "FIT document frequency >=6 and <=12%, support in >=3 FIT recordings; fixed for every arm.",
        "coverage": "Frozen historical admission, hash identity; >=98% common FIT, all frozen CAL/DEV required; no replacement.",
        "primary_comparison": "T41 physical16 vs T41 fixed48, paired by seed and recording; report raw and geometry-free controls.",
        "scope": "Offline weak caption association on natural LSA-T. Same samples as historical development; no claim of new blind test, linguistic units, free translation or streaming.",
        "test_policy": "No TEST pose acquisition, training, calibration or evaluation.",
        "export_policy": "No source poses, videos, complete captions or private cache in audit artifact.",
    }
    dump("protocol.json", protocol)
    # Operational recovery policy is separate from the unchanged scientific protocol.
    dump("acquisition_policy.json", {
        "revision": "t41-paced-https-v1", "workers": DOWNLOAD_WORKERS,
        "requests_per_second": DOWNLOADS.rate, "max_attempts_per_download": DOWNLOADS.max_attempts,
        "retry_and_queue_window_seconds": DOWNLOADS.max_elapsed,
        "socket_timeout_seconds": DOWNLOADS.timeout,
        "cooldown": "Shared across workers; honor Retry-After HTTP-date/seconds and provider reset headers including Hugging Face RateLimit t. If required wait exceeds budget, fail explicitly without early retry.",
        "retry_scope": "Transport only, without nested acquire_one or train_data.get retries.",
        "science": "Pinned URLs, hashes, admission, splits, cohorts, coverage floors, model, seeds and training remain unchanged.",
    })
    raw = DOWNLOADS.get(data.SOURCE["lsat"]["annotations"], 24 * 1024 * 1024)
    assert hashlib.sha256(raw).hexdigest() == old.ANNOT_SHA
    rows = data.read_t(raw)
    train_rows = {r["id"]: e for r in rows if r["split"] == "train" and (e := old.eligible(r)) is not None}
    assert set(fit_expected) | set(cal_expected) <= set(train_rows)
    cal_episodes = {p["episode"] for p in cal_pairs}
    assert all(train_rows[i]["video_ref"] not in cal_episodes for i in fit_expected)
    fit_receipts = acquire("fit", train_rows, fit_expected, require_all=False)
    cal_receipts = acquire("cal", train_rows, cal_expected, require_all=True)
    fit_corpus = Corpus(train_rows, fit_receipts, vocab["words"], vocab["idf"])
    cal_corpus = Corpus(train_rows, cal_receipts, vocab["words"], vocab["idf"])
    fit_ids = [i for i in fit_corpus.ids if fit_corpus.labels[i].any()]
    y = torch.stack([fit_corpus.labels[i] for i in fit_corpus.ids])
    prior = torch.logit(y.mean(0).clamp(.001, .999))
    pw = torch.sqrt((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).clamp(1, 10)
    episode_support = collections.defaultdict(set)
    for clip_id in fit_corpus.ids:
        for word in train_rows[clip_id]["words"]:
            episode_support[word].add(train_rows[clip_id]["video_ref"])
    df = y.sum(0).tolist()
    content_indices = [i for i, word in enumerate(vocab["words"])
                       if 6 <= df[i] <= .12 * len(y) and len(episode_support[word]) >= 3]
    assert len(content_indices) >= 100
    fit_pool = [r for r in train_rows.values() if r["video_ref"] not in cal_episodes]
    original_pairs = old.pair_select(fit_pool, 480, old.SEED + 1, set())
    original_plan_sha = hashlib.sha256(canonical([old.plan(p) for p in original_pairs])).hexdigest()
    assert original_plan_sha == "c1cc30ca445357ea246dc8cb96604a4292f81dc098259501ad28e57a433a8727"
    fit_pairs = [[r["id"] for r in p["members"]] for p in original_pairs
                 if all(r["id"] in fit_receipts for r in p["members"])]
    fit_pairs = [p for p in fit_pairs if all(fit_corpus.labels[i].any() for i in p)]
    assert len(fit_pairs) >= 350
    dump("cohort.json", {
        "fit_ids": fit_corpus.ids, "fit_labeled_count": len(fit_ids), "fit_pairs": fit_pairs,
        "cal_ids": panel_ids(cal_pairs), "dev_ids": panel_ids(dev_pairs),
        "cal_episodes": sorted(cal_episodes), "content_indices": content_indices,
        "fit_document_frequency": df, "prior": prior.tolist(), "positive_weight": pw.tolist(),
        "fit_plan_sha256": original_plan_sha,
    })
    dump("vocab.json", vocab)
    agendas = {s: make_schedule(fit_ids, fit_pairs, s) for s in SEEDS}
    dump("schedules.json", {str(s): agendas[s] for s in SEEDS})
    warm = load_file(str(PARENT / "continuous.safetensors"))
    frozen = {}
    print("T41_COUNTS", len(fit_corpus.ids), len(fit_ids), len(fit_pairs), len(content_indices), flush=True)
    for seed in SEEDS:
        for view in VIEWS:
            for arm in ARMS:
                label = f"s{seed}_{view}_{arm}"
                frozen[label] = train_one(fit_corpus, cal_corpus, cal_pairs, fit_pairs,
                    agendas[seed], prior, pw, content_indices, warm, seed, view, arm)
                dump("training_checkpoint.json", frozen)
    # All choices/weights frozen before DEV geometry is acquired.
    dump("frozen.json", {
        "protocol_sha256": sha(OUT / "protocol.json"), "cohort_sha256": sha(OUT / "cohort.json"),
        "schedule_file_sha256": sha(OUT / "schedules.json"), "models": frozen,
        "dev_acquired": False, "test_acquired": False,
    })
    fit_corpus.clear()
    dev_rows = {r["id"]: e for r in rows if r["split"] == "dev" and (e := old.eligible(r)) is not None}
    assert set(dev_expected) <= set(dev_rows)
    for pair in dev_pairs:
        for member in pair["members"]:
            assert dev_rows[member["id"]]["text_hash"] == member["text_sha256"]
    dev_receipts = acquire("dev", dev_rows, dev_expected, require_all=True)
    dev_corpus = Corpus(dev_rows, dev_receipts, vocab["words"], vocab["idf"])
    reports = {}
    for label, spec in frozen.items():
        net = Atlas(len(prior), prior)
        assert sha(OUT / (label + ".safetensors")) == spec["sha256"]
        net.load_state_dict(load_file(str(OUT / (label + ".safetensors"))), strict=True)
        kinds = ("original", "zero", "static", "shuffle", "reverse") if spec["arm"] == "visual" else ("zero",)
        for kind in kinds:
            evidence = predict(net, dev_corpus, panel_ids(dev_pairs), spec["view"], kind)
            report = score(evidence, dev_corpus, dev_pairs, prior, content_indices)
            name = label + "_" + kind
            reports[name] = report
            dump(name + "_dev.json", report)
            print("T41_DEV", name, json.dumps(report["summary"]), flush=True)
        dev_corpus.clear()
    frequency = score(torch.zeros(len(panel_ids(dev_pairs)), len(prior)),
                      dev_corpus, dev_pairs, prior, content_indices)
    dump("frequency_dev.json", frequency)
    comparison = compare_reports(reports)
    dump("comparison.json", comparison)
    receipts = list(fit_receipts.values()) + list(cal_receipts.values()) + list(dev_receipts.values())
    total_native = sum(r["frames"] for r in receipts)
    sampling = {}
    for view in VIEWS:
        counts = [len(sample_indices(r["frames"], r["fps"], view)) for r in receipts]
        unique = [len(np.unique(sample_indices(r["frames"], r["fps"], view))) for r in receipts]
        sampling[view] = {"sampled_steps": sum(counts), "unique_source_frames": sum(unique),
                          "median_steps": float(np.median(counts)), "min_steps": min(counts),
                          "max_steps": max(counts), "unique_source_fraction": sum(unique) / total_native}
    summary = {
        "status": "completed", "fit_admitted": len(fit_receipts), "fit_planned": len(fit_expected),
        "cal_clips": len(cal_receipts), "dev_clips": len(dev_receipts), "dev_pairs": len(dev_pairs),
        "native_frames": total_native, "sampling": sampling,
        "seeds": list(SEEDS), "models_trained": len(frozen), "content_vocabulary": len(content_indices),
        "comparison": comparison, "frequency": frequency["summary"],
        "elapsed_seconds": time.monotonic() - started, "test_acquired_or_evaluated": False,
        "claim": "Temporal representation experiment on reused natural LSA-T development data; not validated semantic comprehension or translation.",
    }
    dump("summary.json", summary)
    manifest = {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "SHA256SUMS.json"}
    dump("SHA256SUMS.json", manifest)
    print("T41_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        dump("failure.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise


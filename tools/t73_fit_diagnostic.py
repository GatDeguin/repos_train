"""T73D: fixed-budget predictive learning on historically exposed FIT only.
No acquisition, captions, CAL/DEV/TEST, model selection, promotion or semantic claim.
Original private pose objects and immutable T66 receipts must already be complete.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, pathlib, re, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

SEEDS = (681203, 681204)
ARMS = ("frozen", "adapter", "scratch", "nuisance")
CONTROLS = ("original", "static", "reversepast", "zero")
PARENT_PROTOCOL = "1fedb106a7ea9ce16ff1ca59afe3a49213dded972a31a4b3ba4875d6eb44d6f6"
PARENT_FROZEN = "a20e4c7182953488f3fd77a3e9dc467359a80467b511f9571378bfe51baf5a48"
COHORT_PROTOCOL = "b00097392e95f1b8d24522ad4dc8b35949f5f3f9d492c8d174bf8296ce208940"
FIT_IDS_SHA = "120850b6a665a8b3282ee3e9c835ffd13cc3f2709c89df925056102ae13c6ffa"
ANNOTATIONS_SHA = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha(raw): return hashlib.sha256(raw).hexdigest()
def file_sha(path): return sha(pathlib.Path(path).read_bytes())
def require(condition, message):
    if not condition: raise ValueError(message)
def unique_keys(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON key")
        out[k] = v
    return out
def read(path): return json.loads(pathlib.Path(path).read_text(), object_pairs_hook=unique_keys)
def write(path, value): pathlib.Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_manifest(path, expected_sha256):
    require(file_sha(path) == expected_sha256, "manifest SHA256 mismatch")
    d = read(path)
    contract = dict(schema="t73-lineage-fit-diagnostic-v1", scope="historical_lineage_fit_diagnostic",
                    fit_only=True, historically_exposed=True, blind_validation=False, promotion=False,
                    test_access=False, global_reservations_are_not_released=True)
    require(all(type(d.get(k)) is type(v) and d[k] == v for k, v in contract.items()), "invalid FIT-only scope contract")
    fixed = dict(epochs=6, seeds=list(SEEDS), arms=list(ARMS), sampling_hz=16, context_frames=16,
                 horizons=[1, 2, 4], window_stride=8, max_windows_per_clip=16, learning_rate=.001,
                 weight_decay=.0001, batch_size=64, loss="smooth_l1_observed_only_beta_0.05",
                 source_parent_protocol_sha256=PARENT_PROTOCOL, source_parent_frozen_sha256=PARENT_FROZEN,
                 cohort_source_protocol_sha256=COHORT_PROTOCOL, fit_ids_sha256=FIT_IDS_SHA,
                 annotation_sha256=ANNOTATIONS_SHA)
    require(all(d.get(k) == v for k, v in fixed.items()), "frozen diagnostic contract mismatch")
    rows = d.get("rows", [])
    ids = sorted(r["id"] for r in rows)
    require(len(ids) == len(set(ids)) == 352 and len({r["video_ref"] for r in rows}) == 24, "incomplete FIT cohort")
    require(sha(json.dumps(ids, separators=(",", ":")).encode()) == FIT_IDS_SHA, "FIT identities mismatch")
    catalog = read(ROOT / "docs/catalog/lsat.json")
    require(catalog["revision"] == d["revision"] and catalog["source_annotation_sha256"] == ANNOTATIONS_SHA, "catalog provenance")
    indexed = {r["id"]: r for r in catalog["rows"]}
    for r in rows:
        c = indexed[r["id"]]
        require(r.get("split") == c["split"] == "train", "official TRAIN required")
        require(r["video_ref"] not in d["current_lineage_reserved_recordings"], "current lineage reserved recording")
        require(all(r[k] == c[k] for k in ("video_ref", "pose_file")), "source identity mismatch")
        require(float(r["fps"]) == float(c["fps"]) and int(r["n_frames"]) == int(c["n_frames"]), "source clock mismatch")
    d["rows"] = sorted(rows, key=lambda r: r["id"])
    return d


def preflight_cache(cache, manifest):
    from t66_pose_cache import Spec, digests
    cache = pathlib.Path(cache)
    require((cache / "receipts").is_dir() and (cache / "objects").is_dir(), "incomplete private cache")
    require(not any((cache / name).is_symlink() for name in ("receipts", "objects")), "symlink cache directory")
    source = read(ROOT / "docs/catalog/sources.json")["lsat"]
    wanted = {r["id"]: r for r in manifest["rows"]}
    found = {}
    for path in sorted((cache / "receipts").glob("*.json")):
        require(not path.is_symlink(), "symlink receipt")
        receipt = read(path)
        clip_id = receipt.get("spec", {}).get("clip_id")
        if clip_id not in wanted: continue
        require(clip_id not in found, "duplicate receipt identity")
        row = wanted[clip_id]
        url = source["base"] + row["pose_file"]
        require(row.get("pose_url", url) == url and manifest["revision"] == source["revision"], "source URL/revision")
        expected = dict(dataset="lsat", revision=manifest["revision"], clip_id=clip_id, split="train", source_uri=url,
                        expected_sha256=row.get("expected_sha256"), expected_gitsha=row.get("expected_gitsha"), expected_size=row.get("expected_size"))
        spec = Spec(**expected)
        require(receipt["spec"] == expected and path.name == spec.key + ".json", "receipt provenance mismatch")
        digest = receipt.get("sha256", "")
        require(re.fullmatch(r"[0-9a-f]{64}", digest), "invalid receipt digest")
        obj = cache / "objects" / digest
        require(obj.is_file() and not obj.is_symlink() and 0 < obj.stat().st_size == receipt["bytes"] <= 40 * 1024 * 1024, "missing/corrupt cache object")
        raw = obj.read_bytes()
        a, b = digests(raw)
        require(a == digest and b == receipt["gitsha"], "cache SHA256/gitsha mismatch")
        require(not spec.expected_sha256 or a == spec.expected_sha256, "predeclared source SHA256 mismatch")
        require(not spec.expected_gitsha or b == spec.expected_gitsha, "predeclared source gitsha mismatch")
        require(not spec.expected_size or len(raw) == spec.expected_size, "predeclared source size mismatch")
        integrity = "predeclared" if spec.expected_sha256 or spec.expected_gitsha else "first_use_pin"
        require(receipt["integrity"] == integrity, "incorrect integrity classification")
        found[clip_id] = (obj, receipt)
    require(set(found) == set(wanted), "incomplete cache receipts; acquisition must finish before training")
    return found


def causal_sample(n_frames, fps):
    require(isinstance(n_frames, int) and n_frames > 0 and np.isfinite(fps) and fps > 0, "invalid source clock")
    t = np.arange(n_frames, dtype=np.float64) / fps
    grid = np.arange(int(np.floor(t[-1] * 16)) + 1) / 16.
    idx = np.unique(np.searchsorted(t, grid, side="right") - 1)
    return idx, t[idx]  # Repeated source observations are dropped, never interpolated.


def normalize_pose(x, m):
    require(x.shape == (len(x), 75, 2) and m.shape == (len(x), 75), "75-point source layout required")
    require(np.isfinite(x[m]).all(), "nonfinite observed geometry")
    x = np.where(m[..., None], x, 0).astype(np.float32)
    d = np.linalg.norm(x[:, 11] - x[:, 12], axis=1)
    ok = m[:, 11] & m[:, 12] & (d > 1e-5)
    d = np.where(ok, d, 1.)
    center = (x[:, 11] + x[:, 12]) / 2
    values, masks = [], []
    for w in (33, 54):
        valid = m[:, w:w + 21] & m[:, w:w + 1] & ok[:, None]
        a = (x[:, w:w + 21] - x[:, w:w + 1]) / d[:, None, None]
        a[:, 0] = (x[:, w] - center) / d[:, None]
        values.append(np.where(valid[..., None], np.clip(a, -8, 8), 0).astype(np.float32))
        masks.append(valid)
    return np.concatenate(values, 1), np.concatenate(masks, 1)


def choose_anchors(clip_id, count):
    candidates = range(15, count - 4, 8)
    return sorted(sorted(candidates, key=lambda a: sha(f"T73D:{clip_id}:{a}".encode()))[:16])


def window_arrays(x, m, t, anchors):
    parts = [[] for _ in range(5)]
    for a in anchors:
        require(a >= 15 and a + 4 < len(x), "window outside source")
        future = np.asarray([a + 1, a + 2, a + 4])
        valid = m[future] & m[a] & (t[future] > t[a])[:, None]
        target = np.where(valid[..., None], x[future] - x[a], 0).astype(np.float32)
        for output, value in zip(parts, (x[a - 15:a + 1], m[a - 15:a + 1], t[a - 15:a + 1], target, valid)):
            output.append(value)
    return tuple(np.stack(p) for p in parts)


def build_features(x, m, t, control="original"):
    x = np.where(m[..., None], x, 0).astype(np.float32)
    if control == "static":
        last = np.where(m, np.arange(m.shape[1])[None, :, None], -1).max(1).clip(0)
        x = np.broadcast_to(np.take_along_axis(x, last[:, None, :, None], 1), x.shape).copy()
    elif control == "reversepast":
        for b in range(len(x)):
            groups = collections.defaultdict(list)
            for k, mask in enumerate(np.packbits(m[b, :-1], axis=1)): groups[mask.tobytes()].append(k)
            for indices in groups.values(): x[b, indices] = x[b, indices[::-1]].copy()
    elif control == "zero": x.fill(0)
    else: require(control == "original", "unknown control")
    x = np.where(m[..., None], x, 0)
    delta, common = np.zeros_like(x), np.zeros_like(m)
    gaps = np.diff(t, axis=1)
    common[:, 1:] = m[:, 1:] & m[:, :-1] & ((gaps > 0) & (gaps <= .14))[..., None]
    delta[:, 1:] = (x[:, 1:] - x[:, :-1]) * common[:, 1:, :, None]
    return np.concatenate([a.reshape(*a.shape[:2], -1) for a in (x, delta, np.abs(delta))] + [m, common], -1).astype(np.float32)


class Encoder(nn.Module):
    """Exact T68 run_original.py encode path; no projection/classification head."""
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(336, 48)
        self.conv = nn.ModuleList([nn.Conv1d(48, 48, 3, dilation=d) for d in (1, 2)])
        self.norm = nn.ModuleList([nn.LayerNorm(48) for _ in (1, 2)])
    def forward(self, x):
        h = F.gelu(self.inp(x))
        for c, n in zip(self.conv, self.norm):
            h = n(h + F.gelu(c(F.pad(h.transpose(1, 2), (2 * c.dilation[0], 0))).transpose(1, 2)))
        return h


class Predictor(nn.Module):
    def __init__(self, arm, seed, parent):
        super().__init__()
        require(arm in ARMS, "unknown arm")
        torch.manual_seed(seed)
        self.arm, self.encoder = arm, Encoder()
        if arm in ("frozen", "adapter"):
            self.encoder.load_state_dict(parent, strict=True)
            self.encoder.requires_grad_(False)
        self.adapter = nn.Sequential(nn.Linear(48, 16), nn.GELU(), nn.Linear(16, 48)) if arm == "adapter" else nn.Identity()
        if arm == "adapter": nn.init.zeros_(self.adapter[-1].weight); nn.init.zeros_(self.adapter[-1].bias)
        self.head = nn.Linear(48, 252)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self, x):
        if self.arm == "nuisance": x = torch.cat([torch.zeros_like(x[..., :252]), x[..., 252:]], -1)
        h = self.encoder(x)[:, -1]
        if self.arm == "adapter": h = h + self.adapter(h)
        return self.head(h).reshape(-1, 3, 42, 2)


def masked_loss(prediction, target, mask):
    observed = mask[..., None].expand_as(prediction)
    return F.smooth_l1_loss(prediction[observed], target[observed], beta=.05) if observed.any() else prediction.sum() * 0


def source_weights(folder, manifest):
    folder = pathlib.Path(folder)
    require(file_sha(folder / "protocol.json") == PARENT_PROTOCOL and file_sha(folder / "frozen.json") == PARENT_FROZEN, "source parent provenance")
    protocol, frozen = read(folder / "protocol.json"), read(folder / "frozen.json")
    require(protocol["fit_signers"] == [1, 2, 3, 4], "source parent FIT signers")
    result = {}
    for seed in SEEDS:
        info = manifest["source_parent_weights"][str(seed)]
        require(info["file"] == f"cross_{seed}.safetensors", "source cross parent required")
        require(file_sha(folder / info["file"]) == info["sha256"] == frozen["models"][f"cross_{seed}"]["weights_sha256"], "source weight SHA256")
        state = load_file(str(folder / info["file"]))
        result[seed] = {k: v for k, v in state.items() if k.startswith(("inp.", "conv.", "norm."))}
        Encoder().load_state_dict(result[seed], strict=True)
    return result


def metrics(prediction, target, mask, recordings):
    error = np.where(mask[..., None], np.abs(prediction - target), 0)
    def subset(indices):
        valid = mask[indices]
        counts = valid.sum((0, 2)).astype(np.int64) * 2
        totals = (error[indices] * valid[..., None]).sum((0, 2, 3), dtype=np.float64)
        return {"windows": int(indices.sum()), "observed_coordinates": counts.tolist(),
                "mae": [float(a / n) if n else None for a, n in zip(totals, counts)]}
    return {"all": subset(np.ones(len(mask), bool)), "by_recording": {r: subset(recordings == r) for r in sorted(set(recordings))}}


@torch.inference_mode()
def predict(net, arrays, control):
    net.eval()
    x, m, t, _, _ = arrays
    return torch.cat([net(torch.from_numpy(build_features(x[i:i + 64], m[i:i + 64], t[i:i + 64], control))) for i in range(0, len(x), 64)])


def run(manifest_path, manifest_sha256, cache, parent_folder, out):
    manifest = load_manifest(manifest_path, manifest_sha256)
    parents = source_weights(parent_folder, manifest)
    objects = preflight_cache(cache, manifest)
    out = pathlib.Path(out).resolve()
    require(not any((p / ".git").exists() for p in (out, *out.parents)), "private output must be outside Git")
    require(not out.exists() or not any(out.iterdir()), "output must be new/empty; preserve previous evidence")
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    plan, recordings = [], []
    for r in manifest["rows"]:
        idx, t = causal_sample(int(r["n_frames"]), float(np.float32(r["fps"])))
        anchors = choose_anchors(r["id"], len(idx))
        plan.append(dict(id=r["id"], sampled_source_indices=idx.tolist(), anchors=anchors))
        recordings.extend([r["video_ref"]] * len(anchors))
    require(recordings, "no eligible context windows")
    agendas = {str(s): [np.random.default_rng(s + epoch * 100000).permutation(len(recordings)).tolist() for epoch in range(6)] for s in SEEDS}
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    write(out / "protocol.json", dict(manifest=manifest, manifest_sha256=manifest_sha256,
          code_sha256=file_sha(__file__), window_plan=plan, target="normalized displacement at observed common endpoints",
          sampling="16Hz last available source frame; repeated source indices dropped; true source timestamps",
          horizon_units="1/2/4 subsequent sampled observations; elapsed time is derived from source indices/fps",
          gap_guard_seconds=.14, decoder_sha256=file_sha(ROOT / "tools/lsat_pose_bridge.py"),
          cache_code_sha256=file_sha(ROOT / "tools/t66_pose_cache.py"),
          runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, cpu_threads=1, deterministic=True),
          controls="static latest observed posture per point; reverse past within equal-mask strata, anchor fixed; zero geometry",
          semantic_evaluation=False, evaluation_scope="same FIT windows, descriptive in-sample diagnostic only"))
    write(out / "agendas.json", agendas)  # Fixed before reading any target geometry.
    from lsat_pose_bridge import decode
    chunks, provenance = [], []
    for r, p in zip(manifest["rows"], plan):
        obj, receipt = objects[r["id"]]
        raw = obj.read_bytes()
        require(sha(raw) == receipt["sha256"], "cache changed after preflight")
        d = decode(raw)
        require(len(d["xy"]) == int(r["n_frames"]) and d["fps"] == float(np.float32(r["fps"])), "decoded source clock mismatch")
        q, m = normalize_pose(d["xy"], d["mask"] & (d["confidence"] > 0))
        idx = np.asarray(p["sampled_source_indices"])
        if p["anchors"]: chunks.append(window_arrays(q[idx], m[idx], idx / d["fps"], p["anchors"]))
        provenance.append(dict(id=r["id"], raw_sha256=receipt["sha256"], integrity=receipt["integrity"], windows=len(p["anchors"])))
    arrays = tuple(np.concatenate([c[k] for c in chunks]) for k in range(5))
    x, m, t, y, valid = arrays
    require(valid.any(), "no observed prediction targets; training refused")
    recordings = np.asarray(recordings)
    target, mask = torch.from_numpy(y), torch.from_numpy(valid)
    baseline = metrics(np.zeros_like(y), y, valid, recordings)
    results = dict(scope="FIT-only historically exposed; no generalization/semantic evaluation", promotion=False,
                   manifest_sha256=manifest_sha256, persistence=baseline, source_objects=provenance,
                   target_sha256=sha(y.tobytes()), target_mask_sha256=sha(valid.tobytes()), controls={}, models={})
    for condition in CONTROLS:
        changed = 0
        for i in range(0, len(x), 64):
            original = build_features(x[i:i + 64], m[i:i + 64], t[i:i + 64])
            altered = build_features(x[i:i + 64], m[i:i + 64], t[i:i + 64], condition)
            require(np.array_equal(original[..., 252:], altered[..., 252:]), "control changed mask features")
            changed += int(np.any(original[..., :252] != altered[..., :252], axis=-1).sum())
        results["controls"][condition] = dict(changed_geometry_feature_frames=changed, total_context_frames=len(x) * 16,
                                             mask_features_preserved=True, target_unchanged=True)
    write(out / "source_provenance.json", provenance)
    for seed in SEEDS:
        for arm in ARMS:
            net = Predictor(arm, seed, parents[seed])
            before = predict(net, arrays, "original")
            require(not before.any(), "initial predictions differ from persistence")
            opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001, weight_decay=.0001)
            history = []
            for epoch, agenda in enumerate(agendas[str(seed)], 1):
                net.train(); total = count = 0.
                for start in range(0, len(agenda), 64):
                    ids = np.asarray(agenda[start:start + 64])
                    n = int(mask[ids].sum()) * 2
                    if not n: continue
                    f = torch.from_numpy(build_features(x[ids], m[ids], t[ids]))
                    opt.zero_grad(); loss = masked_loss(net(f), target[ids], mask[ids]); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
                    total += float(loss.detach()) * n; count += n
                history.append(dict(epoch=epoch, observed_smooth_l1=total / count))
                print(json.dumps(dict(arm=arm, seed=seed, **history[-1])), flush=True)
            if arm in ("frozen", "adapter"):
                require(all(torch.equal(v, parents[seed][k]) for k, v in net.encoder.state_dict().items()), "frozen parent changed")
            path = out / f"{arm}_{seed}.safetensors"
            save_file({k: v.detach().contiguous() for k, v in net.state_dict().items()}, str(path))
            restored = Predictor(arm, seed, parents[seed]); restored.load_state_dict(load_file(str(path)), strict=True)
            record = dict(weights_sha256=file_sha(path), before=baseline, history=history,
                          trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad), after={})
            for condition in CONTROLS:
                prediction = predict(net, arrays, condition)
                reproduced = predict(restored, arrays, condition)
                require(torch.equal(prediction, reproduced), "checkpoint reload prediction mismatch")
                record["after"][condition] = dict(metrics=metrics(prediction.numpy(), y, valid, recordings),
                    predictions_sha256=sha(prediction.numpy().tobytes()), reloaded_values=prediction.numel(), maximum_reload_difference=0.)
            results["models"][f"{arm}_{seed}"] = record
            write(out / "results.json", results)
    source_weights(parent_folder, manifest)
    write(out / "completion.json", dict(complete=True, models=8, results_sha256=file_sha(out / "results.json"),
          protocol_sha256=file_sha(out / "protocol.json"), agendas_sha256=file_sha(out / "agendas.json"), semantic_evaluation=False, promotion=False))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "manifest-sha256", "cache", "source-parent", "out"): p.add_argument("--" + name, required=True)
    a = p.parse_args()
    run(a.manifest, a.manifest_sha256, a.cache, a.source_parent, a.out)

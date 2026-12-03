"""Deterministic source contrast pairs; metadata-only plan, shared masks/clocks.

Pairing is an experimental source discrimination task, not a declaration that
the two Spanish references express mutually contradictory propositions.
"""
import hashlib
import math
import numpy as np
import t51_features as visual


def sha(value):
    return hashlib.sha256(value).hexdigest()


def reference_hash(text):
    return sha(text.encode("utf-8"))


def make_plan(ids, refs, episodes, durations, lengths):
    """Pick one different-reference donor for every anchor, before optimization.

    Prefer the same recording; otherwise use all allowed IDs. Within that pool
    minimize |log(duration ratio)| + |log(complete target length ratio)|, then
    SHA256(anchor + NUL + donor). No geometry or model score enters this rule.
    refs must already have the original T51 cleaning applied. lengths includes
    EOS and excludes BOS, exactly as the mean-token contrast loss.
    """
    if len(ids) != len(set(ids)) or len(ids) != len(refs) or len(ids) < 2:
        raise ValueError("pairing requires distinct IDs and aligned references")
    if set(ids) != set(episodes) or set(ids) != set(durations) or set(ids) != set(lengths):
        raise ValueError("pair metadata must cover the exact allowed denominator")
    if any(not math.isfinite(durations[i]) or durations[i] <= 0 or lengths[i] < 1 for i in ids):
        raise ValueError("invalid pair duration or complete target length")
    by_id = dict(zip(ids, refs))
    if len(set(refs)) < 2:
        raise ValueError("no different-reference donor in the allowed cohort")
    by_recording = {}
    for cid in ids:
        by_recording.setdefault(episodes[cid], []).append(cid)
    plan = []
    for cid in ids:
        candidates = [j for j in by_recording[episodes[cid]] if by_id[j] != by_id[cid]]
        same = bool(candidates)
        if not candidates:
            candidates = [j for j in ids if by_id[j] != by_id[cid]]
        def distance(j):
            return abs(math.log(durations[cid]/durations[j])) + abs(math.log(lengths[cid]/lengths[j]))
        donor = min(candidates, key=lambda j: (distance(j), sha((cid+"\0"+j).encode("utf-8"))))
        assert donor != cid and by_id[donor] != by_id[cid]
        plan.append({"anchor": cid, "donor": donor, "same_recording": same,
                     "anchor_recording": episodes[cid], "donor_recording": episodes[donor],
                     "anchor_reference_sha256": reference_hash(by_id[cid]),
                     "donor_reference_sha256": reference_hash(by_id[donor]),
                     "anchor_duration": float(durations[cid]), "donor_duration": float(durations[donor]),
                     "anchor_target_tokens_including_eos": int(lengths[cid]),
                     "donor_target_tokens_including_eos": int(lengths[donor]),
                     "distance": distance(donor),
                     "tie_break_sha256": sha((cid+"\0"+donor).encode("utf-8"))})
    assert len(plan) == len(ids)
    return plan


def common_inputs(anchor, donor):
    """Donor geometry only; visibility, observed clock and duration shared."""
    ax, am, at, ad = anchor
    dx, dm, _dt, _dd = donor
    if (np.asarray(ax).shape != (visual.STEPS, visual.K, 2)
            or np.asarray(dx).shape != np.asarray(ax).shape
            or np.asarray(am).shape != (visual.STEPS, visual.K)
            or np.asarray(dm).shape != np.asarray(am).shape
            or np.asarray(am).dtype != np.bool_ or np.asarray(dm).dtype != np.bool_):
        raise ValueError("pair source layout mismatch")
    common = am & dm
    positive = (np.where(common[..., None], ax, 0).astype(np.float32), common.copy(), np.asarray(at).copy(), float(ad))
    negative = (np.where(common[..., None], dx, 0).astype(np.float32), common.copy(), np.asarray(at).copy(), float(ad))
    # These assertions concern the physical inputs before feature extraction.
    assert np.array_equal(positive[1], negative[1])
    assert np.array_equal(positive[2], negative[2]) and positive[3] == negative[3]
    return positive, negative


def equality_receipts(plan, native, source_receipts):
    """Hash/statistic receipts only. Never write coordinates or reference text."""
    out = []
    for pair in plan:
        cid, did = pair["anchor"], pair["donor"]
        pos, neg = common_inputs(native[cid], native[did])
        pz, nz = visual.features(pos, "nuisance"), visual.features(neg, "nuisance")
        if not np.array_equal(pz, nz) or pz.tobytes() != nz.tobytes():
            raise AssertionError("nuisance contrast inputs are not byte-identical")
        common = pos[1]
        out.append({"anchor": cid, "donor": did,
                    "anchor_source_sha256": source_receipts[cid]["sha256"],
                    "donor_source_sha256": source_receipts[did]["sha256"],
                    "common_visible_points": int(common.sum()),
                    "common_visible_frames": int(common.any(axis=1).sum()),
                    "common_visible_hand_points": int(common[:, 33:75].sum()),
                    "common_mask_sha256": sha(common.tobytes()),
                    "anchor_clock_sha256": sha(np.asarray(pos[2]).tobytes()),
                    "shared_duration": pos[3],
                    "nuisance_positive_sha256": sha(pz.tobytes()),
                    "nuisance_negative_sha256": sha(nz.tobytes()),
                    "nuisance_byte_identical": True,
                    "geometry_identical": bool(np.array_equal(pos[0], neg[0]))})
    assert len(out) == len(plan)
    return out


def pair_tensors(plan, native, mode):
    """One mode at a time; no persistent coordinates are produced here."""
    pos, neg = [], []
    for pair in plan:
        p, n = common_inputs(native[pair["anchor"]], native[pair["donor"]])
        pos.append(visual.features(p, mode))
        neg.append(visual.features(n, mode))
    pz, nz = np.stack(pos), np.stack(neg)
    if mode == "nuisance" and pz.tobytes() != nz.tobytes():
        raise AssertionError("nuisance tensor equality failed")
    return pz, nz

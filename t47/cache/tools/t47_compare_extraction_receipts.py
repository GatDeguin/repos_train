"""Compare historical256 extraction receipts only; no NPZ/array/classifier access."""
import argparse
import hashlib
import json
import pathlib
import zipfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--historical-manifest", type=pathlib.Path, required=True)
    p.add_argument("--recovered-zip", type=pathlib.Path, required=True)
    p.add_argument("--report", type=pathlib.Path, required=True)
    args = p.parse_args()
    old_bytes = args.historical_manifest.read_bytes()
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    old = json.loads(old_bytes)
    with zipfile.ZipFile(args.recovered_zip) as z:
        # Only this JSON is read. No coordinate member is opened.
        new_bytes = z.read("manifest.json")
    new = json.loads(new_bytes)
    expected = {f"{c:03d}_{s:03d}_001" for c in range(1,65) for s in (1,4,7,8)}
    assert set(old["rows"]) == set(new["rows"]) == expected
    assert old_sha == new["historical_manifest_sha256"]
    changes = []
    by_signer = {str(s): {"clips":64,"higher_hand_frames":0,"lower_hand_frames":0,"equal_hand_frames":0,
                         "old_hand_frames_total":0,"new_hand_frames_total":0} for s in (1,4,7,8)}
    equal_frames = 0
    for ident in sorted(expected):
        a, b = old["rows"][ident], new["rows"][ident]
        assert "error" not in a and "error" not in b
        assert a["sha256"] == b["video_sha256"]
        equal_frames += a["frames"] == b["frames"]
        _, signer, _ = map(int, ident.split("_"))
        delta = b["hand_frames"] - a["hand_frames"]
        by_signer[str(signer)]["higher_hand_frames" if delta > 0 else "lower_hand_frames" if delta < 0 else "equal_hand_frames"] += 1
        by_signer[str(signer)]["old_hand_frames_total"] += a["hand_frames"]
        by_signer[str(signer)]["new_hand_frames_total"] += b["hand_frames"]
        if delta:
            changes.append({"id":ident,"signer":signer,"old_frames":a["frames"],"new_frames":b["frames"],
                            "old_hand_frames":a["hand_frames"],"new_hand_frames":b["hand_frames"],"delta":delta})
    old_zero = {i for i in expected if old["rows"][i]["hand_frames"] == 0}
    new_zero = {i for i in expected if new["rows"][i]["hand_frames"] == 0}
    report = {
        "scope":"manifest-count comparison only, not detection quality or classification",
        "requested":256,"video_sha256_matches":256,"same_frame_counts":equal_frames,
        "same_hand_frame_counts":256-len(changes),
        "higher_hand_frame_count_clips":sum(c["delta"]>0 for c in changes),
        "lower_hand_frame_count_clips":sum(c["delta"]<0 for c in changes),
        "net_hand_frame_difference":sum(c["delta"] for c in changes),
        "old_no_hand_count":len(old_zero),"new_no_hand_count":len(new_zero),"same_zero_hand_ids":old_zero==new_zero,
        "old_zero_hand_ids":sorted(old_zero),"new_zero_hand_ids":sorted(new_zero),
        "became_zero_hand":sorted(new_zero-old_zero),"recovered_from_zero_hand":sorted(old_zero-new_zero),
        "changes":changes,"by_signer":by_signer,
        "historical_manifest_sha256":old_sha,"recovery_manifest_sha256":hashlib.sha256(new_bytes).hexdigest(),
        "recovery_zip_sha256":hashlib.sha256(args.recovered_zip.read_bytes()).hexdigest(),
        "historical_runtime_source":"SLT_v2@10f4499cbd42697b23a932db3eb28a39eea83676/.github/workflows/lsa64-camera-domain.yml",
        "historical_opencv_distribution":"opencv-python-headless==4.11.0.86",
        "recovery_runtime":new["runtime"],
        "old_npz_bytes_available":False,"coordinate_numeric_parity_measured":False,
        "array_loads":0,"test_samples":0,"classifier_inferences":0,
        "interpretation":"More detected hand frames can include false detections; counts do not establish improvement. The runtime differs and the previous coordinate arrays are unavailable, so coordinate identity cannot be assessed.",
    }
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(report,sort_keys=True))


if __name__ == "__main__":
    main()

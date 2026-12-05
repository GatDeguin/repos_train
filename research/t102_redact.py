"""Privacy-preserving APN development diagnostic on first decoded frames per second."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import resource
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np


VIDEO_SHA = "df72ca84f16b34278d057aed271bd90cb19545236b260144bc2b59e4312e0501"
ARMS = ("original", "full_band", "selective")
HAND_FIELDS = ("left_hand", "right_hand")
PRESENCE = ("left_hand", "right_hand", "any_hand", "both_hands", "face", "pose")
GRAY = 127


def summary(values):
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {"n": len(values), "mean": float(np.mean(values)),
            "p50": float(np.median(values)), "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values))}


def first_frames(video, w, h):
    # First frame in each represented second. No repeats to fill time gaps.
    vf = (r"setpts=PTS-STARTPTS,select=isnan(prev_selected_t)+gt(floor(t)\,floor(prev_selected_t)),"
          f"scale={w}:{h}:flags=bilinear")
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-noautorotate", "-i", str(video),
               "-map", "0:v:0", "-an", "-sn", "-vf", vf, "-vsync", "0", "-threads", "1",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as p:
        try:
            while True:
                raw = p.stdout.read(w*h*3)
                if not raw:
                    break
                if len(raw) != w*h*3:
                    raise ValueError("truncated RGB frame")
                yield np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            if p.wait():
                raise RuntimeError("ffmpeg failed")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.terminate()


def word_boxes(rgb, psm, cv2):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h,w = gray.shape
    payload = f"P5\n{w} {h}\n255\n".encode() + gray.tobytes()
    proc = subprocess.run(["tesseract", "stdin", "stdout", "-l", "spa", "--psm", str(psm),
                           "tsv"], input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          timeout=45, env={**os.environ, "OMP_THREAD_LIMIT":"1"}, check=True)
    boxes = []
    for r in csv.DictReader(io.StringIO(proc.stdout.decode("utf-8", errors="replace")),
                            delimiter="\t", quoting=csv.QUOTE_NONE):
        if r.get("level") != "5" or not r.get("conf") or float(r["conf"]) < 60:
            continue
        if any(c.isalnum() for c in (r.get("text") or "")):
            boxes.append(tuple(int(r[k]) for k in ("left","top","width","height")))
    return boxes


def observe(result, shape):
    height, width = shape[:2]
    def xy(landmarks):
        return np.asarray([(v.x*width, v.y*height) for v in landmarks.landmark], dtype=np.float64)
    hands = {key: xy(lm) for key in HAND_FIELDS
             if (lm := getattr(result, key+"_landmarks")) is not None}
    for hand in hands.values():
        if hand.shape != (21,2) or not np.isfinite(hand).all():
            raise ValueError("invalid hand geometry")
    pose = result.pose_landmarks
    scale = None
    if pose is not None and min(pose.landmark[i].visibility for i in (11,12)) >= 0.5:
        p = xy(pose)
        d = float(np.linalg.norm(p[11] - p[12]))
        if np.isfinite(d) and d > 1.0:
            scale = d
    visible = {key: key in hands for key in HAND_FIELDS}
    visible.update(any_hand=bool(hands), both_hands=len(hands)==2,
                   face=result.face_landmarks is not None, pose=pose is not None)
    return hands, scale, visible


def summarize_geometry(base, compare, state):
    base_hands, scale, _ = base
    other_hands = compare[0]
    frame_distances = []
    for side in HAND_FIELDS:
        reference, observed = side in base_hands, side in other_hands
        category = "both" if reference and observed else "lost" if reference else "gained" if observed else "neither"
        state["pairs"][category] += 1
        if reference and observed and scale is not None:
            distance = np.linalg.norm(other_hands[side]-base_hands[side], axis=1)/scale
            state["all_points"].extend(distance.tolist())
            state["hand_mean"].append(float(np.mean(distance)))
            frame_distances.extend(distance)
    if frame_distances:
        state["frame_mean"].append(float(np.mean(frame_distances)))


def audit(video):
    import cv2
    import mediapipe as mp
    with video.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != VIDEO_SHA:
        raise ValueError("not the pinned APN development video")
    info = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,duration,start_time,nb_frames,avg_frame_rate","-of","json",str(video)
    ]))["streams"][0]
    width, height = int(info["width"]),int(info["height"])
    w=min(1280,width)
    h=round(height*w/width)
    y0=round(0.68*h)
    if not 0 < y0 < h:
        raise ValueError("bad crop")
    version=subprocess.check_output(["tesseract","--version"]).decode().splitlines()[0]
    langs=subprocess.check_output(["tesseract","--list-langs"]).decode().splitlines()
    if "spa" not in langs:
        raise ValueError("Spanish OCR missing")
    optical={a:Counter({k:0 for k in ("positive_frames","verified_words",*PRESENCE)}) for a in ARMS}
    geo={a:{"pairs":Counter({k:0 for k in ("both","lost","gained","neither")}),
            "all_points":[],"hand_mean":[],"frame_mean":[]} for a in ARMS[1:]}
    ms={key:[] for key in ["detect", *["verify_"+a for a in ARMS], *["pose_"+a for a in ARMS]]}
    changes={a:Counter({k:0 for k in ("both_positive","removed","new_positive","both_negative")}) for a in ARMS[1:]}
    detected=boxes_total=available_shoulders=n=0
    fill_fractions=[]
    start=time.perf_counter()
    holistic_options=dict(static_image_mode=True, model_complexity=1, smooth_landmarks=False,
                          enable_segmentation=False, refine_face_landmarks=False,
                          min_detection_confidence=0.5, min_tracking_confidence=0.5)
    with ExitStack() as stack:
        # static_image_mode re-detects on every sample, without a tracking history.
        model=stack.enter_context(mp.solutions.holistic.Holistic(**holistic_options))
        for original in first_frames(video,w,h):
            n+=1
            t=time.perf_counter()
            boxes=word_boxes(original[y0:],11,cv2)
            ms["detect"].append((time.perf_counter()-t)*1000)
            boxes_total+=len(boxes)
            detected+=bool(boxes)
            band=original.copy()
            band[y0:]=GRAY
            sel=original.copy()
            mask=np.zeros((h-y0,w),dtype=bool)
            for x,y,bw,bh in boxes:
                mask[max(0,y-3):min(h-y0,y+bh+3),max(0,x-3):min(w,x+bw+3)]=True
            sel[y0:][mask]=GRAY
            fill_fractions.append(float(mask.mean()))
            observations={}
            positives={}
            for a,img in zip(ARMS,(original,band,sel)):
                t=time.perf_counter()
                words=len(word_boxes(img[y0:],6,cv2))
                ms["verify_"+a].append((time.perf_counter()-t)*1000)
                positives[a]=words>0
                optical[a]["positive_frames"]+=words>0
                optical[a]["verified_words"]+=words
                t=time.perf_counter()
                observations[a]=observe(model.process(img),img.shape)
                ms["pose_"+a].append((time.perf_counter()-t)*1000)
                optical[a].update(observations[a][2])
            available_shoulders+=observations["original"][1] is not None
            for a in ARMS[1:]:
                summarize_geometry(observations["original"],observations[a],geo[a])
                key=("both_positive" if positives[a] and positives["original"] else "removed"
                     if positives["original"] else "new_positive" if positives[a] else "both_negative")
                changes[a][key]+=1
    if not n or any(sum(item["pairs"].values())!=2*n for item in geo.values()):
        raise ValueError("inconsistent denominators")
    out_geometry={}
    for a,g in geo.items():
        if len(g["all_points"]) != 21*len(g["hand_mean"]):
            raise ValueError("hand point count mismatch")
        out_geometry[a]={"compared_hand_slots":2*n,"hand_counts_vs_original":dict(g["pairs"]),
                         "per_point_displacement":summary(g["all_points"]),
                         "per_hand_mean_displacement":summary(g["hand_mean"]),
                         "per_frame_mean_displacement":summary(g["frame_mean"])}
    for a in ARMS:
        optical[a]["positive_frame_rate"]=optical[a]["positive_frames"]/n
        optical[a]["samples"]=n
    return {"source_sha256":sha,"original_video_metadata":info,"sampled_frames":n,
            "samples_with_usable_original_shoulders":available_shoulders,"input_size":[w,h],
            "bottom_band_rows":[y0,h],"detect_psm":11,"verify_psm":6,"ocr_conf":60,
            "ocr_language":"spa","required_alphanumeric":True,"mask_margin_px":3,"gray":GRAY,
            "grid_rule":"first decoded frame in each represented second from first PTS, no upsampling",
            "psm11":{"positive_frames":detected,"positive_frame_rate":detected/n,
                     "accepted_boxes":boxes_total,"band_fraction_masked":summary(fill_fractions)},
            "verifier_and_landmarks":optical,"paired_verifier_positive":changes,
            "geometry":out_geometry,"geometry_units":"2D image pixel displacement / original shoulder width; original shoulders visibility >=0.5 and separation >1px. Same original coordinate frame, matched hand sides and 21 same-index points. No tracking or pooling between epochs.",
            "latency_ms":{k:summary(v) for k,v in ms.items()},
            "wall_s":time.perf_counter()-start,"self_maxrss_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "versions":{"opencv":cv2.__version__,"mediapipe":mp.__version__,"numpy":np.__version__,"tesseract":version},
            "holistic_options":holistic_options,"limits":"Single non-independent development video. The two OCR configurations share engine, language and region. Undetected or outside-band text may remain. Landmark agreement compares detections, not anatomy ground truth. No linguistic inference or test."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    result=audit(parser.parse_args().video)
    print("T102RESULT "+json.dumps({"stage":"redaction","data":result},allow_nan=False,sort_keys=True),flush=True)

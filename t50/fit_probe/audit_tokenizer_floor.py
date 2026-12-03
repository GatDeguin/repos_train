"""Read-only T50 tokenizer audit; emits hashes, codepoints and aggregates only.

No inference, training, new captions, dependency installation or corpus access.
Only reads the already-opened T50 FIT64 predictions and the frozen T42 tokenizer.
The small protobuf reader uses the pinned official SentencePiece v0.2.1 schema.
The restricted ID decoder follows that release's processor for this verified
model contract: no bytes, no user-defined pieces, no denormalizer, identity.
It is not a replacement for the general SentencePiece encoder or processor.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
from pathlib import Path
import struct
import unicodedata
import zipfile

MODEL_SHA = "3e32161916a925fa12852355d779b072041ab8e4821f318438518ea114eb17a8"
SOURCES = {
    "schema": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_model.proto",
               "git_blob_sha": "7c3e3f54d688ff9bc33ac1897290ef58ff4549f3"},
    "decoder": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_processor.cc",
                "git_blob_sha": "bca962e73e9e9a6c0d6e7084ad4bb220cd6277eb"},
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def varint(data, pos):
    result = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated protobuf varint")
        current = data[pos]
        pos += 1
        result |= (current & 127) << shift
        if not current & 128:
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("invalid protobuf varint")


def fields(data):
    result, pos = [], 0
    while pos < len(data):
        key, pos = varint(data, pos)
        number, wire = key >> 3, key & 7
        assert number > 0
        if wire == 0:
            value, pos = varint(data, pos)
        elif wire in (1, 2, 5):
            if wire == 2:
                count, pos = varint(data, pos)
            else:
                count = {1: 8, 5: 4}[wire]
            assert pos+count <= len(data), "truncated protobuf payload"
            value = data[pos:pos+count]
            pos += count
        else:
            raise ValueError("unsupported protobuf wire type")
        result.append((number, wire, value))
    return result


def singleton_fields(data):
    items = fields(data)
    assert len({i[0] for i in items}) == len(items), "duplicate scalar field"
    return {number: value for number, _, value in items}


def model_contract(data):
    assert sha(data) == MODEL_SHA, "unexpected tokenizer"
    top = fields(data)
    pieces = []
    for number, wire, value in top:
        if number == 1:
            assert wire == 2
            p = singleton_fields(value)
            pieces.append((p[1].decode("utf-8"), p.get(3, 1)))
    trainer = singleton_fields(next(value for number, _, value in top if number == 2))
    normalizer = singleton_fields(next(value for number, _, value in top if number == 3))
    assert len(pieces) == 1024
    assert normalizer.get(1, b"").decode() == "identity"
    assert not normalizer.get(2, b""), "unsupported precompiled map"
    assert not any(number == 5 for number, _, _ in top), "unsupported denormalizer"
    assert not trainer.get(35, False), "unsupported byte fallback"
    assert set(t for _, t in pieces) == {1, 2, 3}
    unk_id = trainer.get(40, 0)
    assert unk_id == 3 and pieces[unk_id] == ("<unk>", 2)
    assert trainer.get(3, 1) == 2, "expected BPE"
    assert sum(t == 2 for _, t in pieces) == 1
    surface = trainer.get(44, " \u2047 ".encode()).decode()
    return pieces, trainer, normalizer, surface


def decode_ids(ids, pieces, normalizer, unknown_surface):
    """Exact ID decoding for the checked restricted model, no encode claim."""
    add_prefix = bool(normalizer.get(3, True))
    remove_extra = bool(normalizer.get(4, True))
    text = ""
    expect_bos_space, bos_space_seen = True, False
    for token in ids:
        assert type(token) is int and 0 <= token < len(pieces)
        piece, kind = pieces[token]
        if bos_space_seen or text:
            expect_bos_space = False
        if kind == 3:
            decoded, bos_space_seen = "", False
        elif kind == 2:
            decoded, bos_space_seen = unknown_surface, False
        else:
            assert kind == 1
            bos_space_seen = False
            if expect_bos_space and (add_prefix or remove_extra):
                if piece.startswith("\u2581"):
                    piece = piece[1:]
                    bos_space_seen = True
                if remove_extra:
                    bos_space_seen = False
            decoded = piece.replace("\u2581", " ")
        text += decoded
    return text


def codepoint(c):
    return {"codepoint": f"U+{ord(c):04X}", "unicode_name": unicodedata.name(c, "UNNAMED")}


def audit(artifact, parent_zip):
    private_bytes = (artifact/"private_predictions.json").read_bytes()
    private = json.loads(private_bytes)
    manifest = json.loads((artifact/"SHA256SUMS.json").read_text())
    assert sha(private_bytes) == manifest["private_predictions.json"]
    with zipfile.ZipFile(parent_zip) as z:
        data = z.read("text.model")
    pieces, trainer, normalizer, unknown_surface = model_contract(data)
    # Controls never emit their literal token spelling. In particular the '/'
    # in the EOS spelling </s> cannot be emitted by a model token sequence.
    emitted_alphabet = {c for piece, kind in pieces if kind == 1 for c in piece}
    emitted_alphabet.discard("\u2581")
    emitted_alphabet.update(" ")
    emitted_alphabet.update(unknown_surface)
    original = private["501203_relation"]["original"]
    refs = {cid: item["reference"] for cid, item in original.items()}
    assert len(refs) == 64
    unavailable = {cid: sorted(set(ref)-emitted_alphabet) for cid, ref in refs.items()}
    unavailable = {cid: chars for cid, chars in unavailable.items() if chars}
    assert len(unavailable) == 1
    impossible_id, missing_chars = next(iter(unavailable.items()))
    assert missing_chars == ["/"]
    decode_checks = 0
    for name, conditions in private.items():
        assert set(conditions["original"]) == set(refs)
        for condition, rows in conditions.items():
            for cid, item in rows.items():
                assert item["reference"] == refs[cid]
                reconstructed = decode_ids(item["token_ids"], pieces, normalizer, unknown_surface)
                assert reconstructed == item["prediction"], "saved ID decode mismatch (text suppressed)"
                decode_checks += 1
    models = []
    for seed in (501203, 501204):
        for mode in ("relation", "raw"):
            name = f"{seed}_{mode}"
            rows = private[name]["original"]
            wrong = [cid for cid, item in rows.items() if item["prediction"] != refs[cid]]
            assert wrong == [impossible_id]
            item, ref = rows[impossible_id], refs[impossible_id]
            hyp = item["prediction"]
            assert ref.replace("/", unknown_surface) == hyp
            assert item["token_ids"].count(3) == 1
            differences = []
            for op, a, b, c, d in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
                if op != "equal":
                    differences.append({"kind": op, "reference_length": b-a,
                                        "prediction_length": d-c,
                                        "reference_codepoints": [codepoint(x) for x in ref[a:b]],
                                        "prediction_codepoints": [codepoint(x) for x in hyp[c:d]]})
            models.append({"model": name, "exact": 63, "clips": 64,
                           "clip_id_sha256": sha(impossible_id.encode()),
                           "reference_sha256": sha(ref.encode()), "prediction_sha256": sha(hyp.encode()),
                           "reference_characters": len(ref), "prediction_characters": len(hyp),
                           "reference_words": len(ref.split()), "prediction_words": len(hyp.split()),
                           "unknown_ids": 1, "generated_token_count": len(item["token_ids"]),
                           "difference": differences})
    return {
        "stage": "T50", "status": "PASS", "scope": "already-opened 64 T42 FIT clips; read-only diagnostic",
        "tokenizer_sha256": sha(data), "private_predictions_sha256": sha(private_bytes),
        "schema_sources": SOURCES,
        "contract": {"vocabulary": len(pieces), "piece_types": dict(collections.Counter(t for _, t in pieces)),
                     "model_type": "BPE", "unk_id": trainer[40], "byte_fallback": False,
                     "normalizer": "identity", "precompiled_map_bytes": 0, "denormalizer": False,
                     "character_coverage": struct.unpack("<f", trainer[10])[0] if 10 in trainer else .9995,
                     "unk_surface_default": 44 not in trainer,
                     "unk_surface_codepoints": [codepoint(c) for c in unknown_surface]},
        "independently_decoded_saved_sequences": decode_checks,
        "no_emitible_slash_piece": not any("/" in p for p, t in pieces if t in (1, 4, 6)),
        "missing_reference_codepoints": [codepoint(c) for c in missing_chars],
        "unrepresentable_references": 1, "exact_match_upper_bound": 63, "clips": 64,
        "four_visual_arms_reach_string_exact_upper_bound": True,
        "visual_model_diagnostics": models,
        "metrics_unchanged": True,
        "inference": "The sole common literal mismatch is caused by unavailable U+002F and UNK rendering; all remaining reference characters match exactly.",
        "limits": ["FIT memorization only; no evidence of semantic generalization.",
                   "Not a general SentencePiece encoder; target BPE segmentation not independently reproduced.",
                   "No claim that 3 word/character errors is the minimum possible edit distance for this tokenizer.",
                   "The exact-match ceiling is a diagnostic, not a replacement metric or retuned selection rule.",
                   "No model, tokenizer, data selection, reference or official metric was changed."]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--parent-zip", type=Path,
                        default=Path("/workspace/scratch/a2269b678626/recovered/t42/t42-reference-audit.zip"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.artifact.resolve()):
        raise ValueError("Audit output must remain outside the immutable payload directory")
    result = audit(args.artifact.resolve(), args.parent_zip.resolve())
    payload = (json.dumps(result, indent=2, ensure_ascii=True)+"\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(json.dumps({"status": result["status"], "output": str(args.output), "sha256": sha(payload),
                      "independently_decoded_saved_sequences": result["independently_decoded_saved_sequences"],
                      "unrepresentable_references": result["unrepresentable_references"],
                      "exact_upper_bound": result["exact_match_upper_bound"], "clips": 64}))


if __name__ == "__main__":
    main()

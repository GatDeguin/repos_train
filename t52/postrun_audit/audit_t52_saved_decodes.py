"""T52 cardinalities around the immutable, verified T51 SentencePiece decoder."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys
import zipfile

HELPER_SHA = "5f6d34934b30a06c112515da41e618c11e6f28129bfd4d0123c14aefc81fc2d9"
NEW_TOKENIZER_SHA = "26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af"
DIRECT = tuple(f"{seed}_{arm}_{mode}" for seed in (511203, 511204)
               for arm in ("ce", "contrast") for mode in ("relation", "raw", "nuisance"))
BASELINES = ("t42_visual", "t42_language")
CONDITIONS = ("original", "zero", "static", "shuffle", "mask_shuffle", "reverse", "wrong_source", "blank")


def load_decoder():
    directory = Path(__file__).resolve().parents[2] / "t51/postrun_audit"
    path = directory / "audit_saved_token_decodes.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_SHA, "inherited decoder hash mismatch"
    if str(directory) not in sys.path:
        sys.path.append(str(directory))
    import audit_saved_token_decodes as helper
    assert Path(helper.__file__).resolve() == path.resolve(), "unexpected inherited decoder import"
    return helper


def validate_layout(private):
    assert set(private) == set(DIRECT + BASELINES), "T52 decoder model set mismatch"
    total = reports = 0
    cohort = None
    for name, conditions in private.items():
        expected = CONDITIONS if name in DIRECT else ("original",)
        assert set(conditions) == set(expected), "T52 decoder condition set mismatch"
        for rows in conditions.values():
            assert len(rows) == 144, "T52 decoder denominator mismatch"
            if cohort is None:
                cohort = set(rows)
            assert set(rows) == cohort, "T52 decoder cohort mismatch"
            reports += 1
            total += len(rows)
    assert reports == 98 and total == 14112, "T52 decoder total mismatch"
    return reports, total


def audit_saved_decodes_t52(root, private, old_zip, protocol):
    reports, expected_total = validate_layout(private)
    helper = load_decoder()
    assert protocol["tokenizer"]["sha256"] == NEW_TOKENIZER_SHA, "T52 tokenizer changed"
    new_binary = (Path(root) / "text.model").read_bytes()
    with zipfile.ZipFile(old_zip) as archive:
        old_binary = archive.read("text.model")
    new = helper.RestrictedTokenizer(new_binary, NEW_TOKENIZER_SHA, True)
    old = helper.RestrictedTokenizer(old_binary, helper.OLD_MODEL_SHA, False)
    total, invalid_total, models = 0, 0, {}
    for name, conditions in sorted(private.items()):
        tokenizer = old if name in BASELINES else new
        model_count = unknowns = byte_tokens = invalid = 0
        by_condition = {}
        for condition, rows in conditions.items():
            count = 0
            for item in rows.values():
                decoded, malformed = tokenizer.decode(item["token_ids"])
                assert decoded == item["prediction"], "saved T52 token decode differs; private text suppressed"
                count += 1
                invalid += malformed
                unknowns += item["token_ids"].count(3)
                byte_tokens += sum(token in tokenizer.byte_values for token in item["token_ids"])
            assert count == 144, "T52 decoded condition count mismatch"
            by_condition[condition] = count
            model_count += count
        assert model_count == (1152 if name in DIRECT else 144), "T52 decoded model count mismatch"
        models[name] = {"saved_sequences_decoded": model_count, "by_condition": by_condition,
                        "unknown_token_instances": unknowns, "byte_token_instances": byte_tokens,
                        "invalid_byte_replacement_instances": invalid}
        total += model_count
        invalid_total += invalid
    assert total == expected_total == 14112, "T52 decoded total mismatch"
    return {"status": "PASS", "saved_sequences_decoded": total, "generation_reports": reports,
            "models": models, "invalid_byte_replacement_instances": invalid_total,
            "new_tokenizer": new.metadata, "T42_tokenizer": old.metadata,
            "inherited_decoder_sha256": HELPER_SHA, "primary_sources": helper.PRIMARY_SOURCES,
            "scope": "independent saved ID decoding only; not BPE re-encoding, inference, training or a new bank"}


def self_test():
    helper = load_decoder()
    helper.self_test()
    fixture = {name: {condition: {f"synthetic_{i}": {"prediction": "", "token_ids": []}
                                for i in range(144)}
                      for condition in (CONDITIONS if name in DIRECT else ("original",))}
               for name in DIRECT + BASELINES}
    assert validate_layout(fixture) == (98, 14112)
    missing = fixture[DIRECT[0]]["original"].pop("synthetic_143")
    try:
        validate_layout(fixture)
    except AssertionError:
        pass
    else:
        raise AssertionError("synthetic missing decoder row was accepted")
    fixture[DIRECT[0]]["original"]["synthetic_143"] = missing
    fixture[BASELINES[0]]["zero"] = fixture[BASELINES[0]]["original"]
    try:
        validate_layout(fixture)
    except AssertionError:
        pass
    else:
        raise AssertionError("synthetic duplicate baseline condition was accepted")
    return {"status": "PASS", "scope": "synthetic layout/UTF8 tests only; no artifact/tokenizer/prediction file read",
            "expected_reports": 98, "expected_sequences": 14112}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test()))

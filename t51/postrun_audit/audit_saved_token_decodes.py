"""Decode saved SentencePiece IDs locally, without Torch or SentencePiece.

Restricted to the checked identity-normalized T42/T51 model contracts. Supports
byte fallback, including replacement of each invalid UTF-8 byte as SentencePiece
v0.2.1 does. Does not implement BPE encoding or regenerate model predictions.
"""
from __future__ import annotations
import collections
import hashlib
from pathlib import Path
import re
import struct
import zipfile

OLD_MODEL_SHA = "3e32161916a925fa12852355d779b072041ab8e4821f318438518ea114eb17a8"
PRIMARY_SOURCES = {
    "schema": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_model.proto", "git_blob_sha": "7c3e3f54d688ff9bc33ac1897290ef58ff4549f3"},
    "processor": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/sentencepiece_processor.cc", "git_blob_sha": "bca962e73e9e9a6c0d6e7084ad4bb220cd6277eb"},
    "utf8_impl": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/util.cc", "git_blob_sha": "3ae390928f22c1542679ba0ec33e424312161dea"},
    "utf8_contract": {"url": "https://github.com/google/sentencepiece/blob/v0.2.1/src/util.h", "git_blob_sha": "9ee06ffa77456d007bd9a23997990e7aa4165a34"},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def varint(data, pos):
    value = shift = 0
    while True:
        assert pos < len(data), "truncated protobuf varint"
        current = data[pos]; pos += 1
        value |= (current & 127) << shift
        if not current & 128:
            return value, pos
        shift += 7
        assert shift < 70, "invalid protobuf varint"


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
            assert pos+count <= len(data), "truncated protobuf field"
            value = data[pos:pos+count]; pos += count
        else:
            raise AssertionError("unsupported protobuf wire type")
        result.append((number, wire, value))
    return result


def scalars(data):
    return {number: value for number, _, value in fields(data)}


def decode_byte_run(data):
    """UTF-8 scalar validation with one replacement per invalid leading byte."""
    output, pos, invalid = [], 0, 0
    while pos < len(data):
        b = data[pos]
        if b < 128:
            output.append(chr(b)); pos += 1
            continue
        width, minimum, initial = 0, 0, 0
        if b & 0xE0 == 0xC0:
            width, minimum, initial = 2, 0x80, b & 0x1F
        elif b & 0xF0 == 0xE0:
            width, minimum, initial = 3, 0x800, b & 0x0F
        elif b & 0xF8 == 0xF0:
            width, minimum, initial = 4, 0x10000, b & 0x07
        valid = width > 0 and pos+width <= len(data)
        point = initial
        if valid:
            for tail in data[pos+1:pos+width]:
                if not 0x80 <= tail <= 0xBF:
                    valid = False
                    break
                point = (point << 6) | (tail & 0x3F)
        if valid and point >= minimum and (point < 0xD800 or 0xE000 <= point <= 0x10FFFF):
            output.append(chr(point)); pos += width
        else:
            output.append("\ufffd"); pos += 1; invalid += 1
    return "".join(output), invalid


class RestrictedTokenizer:
    def __init__(self, binary, expected_sha, byte_fallback):
        assert sha(binary) == expected_sha, "tokenizer hash mismatch"
        top = fields(binary)
        self.pieces = []
        for number, wire, value in top:
            if number == 1:
                assert wire == 2
                p = scalars(value)
                self.pieces.append((p[1].decode("utf-8"), p.get(3, 1)))
        trainer = scalars(next(value for number, _, value in top if number == 2))
        normalizer = scalars(next(value for number, _, value in top if number == 3))
        assert len(self.pieces) == 1024 and trainer.get(3, 1) == 2, "unexpected model contract"
        assert (trainer.get(43, -1), trainer.get(41, 1), trainer.get(42, 2), trainer.get(40, 0)) == (0, 1, 2, 3)
        assert self.pieces[:4] == [("<pad>", 3), ("<s>", 3), ("</s>", 3), ("<unk>", 2)]
        assert bool(trainer.get(35, False)) == byte_fallback
        assert normalizer.get(1, b"").decode() == "identity" and not normalizer.get(2, b"")
        assert not any(number == 5 for number, _, _ in top), "denormalizer is unsupported"
        self.byte_values = {}
        for token, (piece, kind) in enumerate(self.pieces):
            assert kind in (1, 2, 3, 6), "unsupported piece type"
            if kind == 6:
                assert re.fullmatch(r"<0x[0-9a-fA-F]{2}>", piece)
                self.byte_values[token] = int(piece[3:5], 16)
        if byte_fallback:
            assert len(self.byte_values) == 256 and set(self.byte_values.values()) == set(range(256))
        else:
            assert not self.byte_values
        self.unknown_surface = trainer.get(44, " \u2047 ".encode()).decode()
        self.add_prefix = bool(normalizer.get(3, True))
        self.remove_extra = bool(normalizer.get(4, True))
        coverage = struct.unpack("<f", trainer[10])[0] if 10 in trainer else .9995
        if byte_fallback:
            assert coverage == 1.0
        self.metadata = {"sha256": expected_sha, "vocabulary": 1024, "byte_fallback": byte_fallback,
                         "piece_type_counts": dict(collections.Counter(t for _, t in self.pieces)),
                         "normalizer": "identity", "denormalizer": False, "character_coverage": coverage}

    def decode(self, ids):
        text, byte_run = "", bytearray()
        expect_bos_space, bos_space_seen = True, False
        bad_bytes = 0
        for token in ids:
            assert type(token) is int and 0 <= token < 1024, "invalid saved token id"
            piece, kind = self.pieces[token]
            if kind == 6:
                byte_run.append(self.byte_values[token])
                continue
            if byte_run:
                decoded, nbad = decode_byte_run(byte_run)
                text += decoded; bad_bytes += nbad; byte_run.clear()
            if bos_space_seen or text:
                expect_bos_space = False
            if kind == 3:
                decoded, bos_space_seen = "", False
            elif kind == 2:
                decoded, bos_space_seen = self.unknown_surface, False
            else:
                assert kind == 1
                bos_space_seen = False
                if expect_bos_space and (self.add_prefix or self.remove_extra):
                    if piece.startswith("\u2581"):
                        piece = piece[1:]; bos_space_seen = True
                    if self.remove_extra:
                        bos_space_seen = False
                decoded = piece.replace("\u2581", " ")
            text += decoded
        if byte_run:
            decoded, nbad = decode_byte_run(byte_run)
            text += decoded; bad_bytes += nbad
        return text, bad_bytes


def audit_saved_decodes(root, private, old_zip, protocol):
    new_binary = (Path(root)/"text.model").read_bytes()
    with zipfile.ZipFile(old_zip) as archive:
        old_binary = archive.read("text.model")
    new = RestrictedTokenizer(new_binary, protocol["tokenizer"]["sha256"], True)
    old = RestrictedTokenizer(old_binary, OLD_MODEL_SHA, False)
    total, bad_bytes, models = 0, 0, {}
    for name, conditions in sorted(private.items()):
        tokenizer = old if name.startswith("t42_") else new
        model_count = unknowns = byte_tokens = invalid = 0
        for condition, rows in conditions.items():
            for cid, item in rows.items():
                decoded, malformed = tokenizer.decode(item["token_ids"])
                assert decoded == item["prediction"], "saved token decoding disagrees (private text suppressed)"
                model_count += 1; invalid += malformed
                unknowns += item["token_ids"].count(3)
                byte_tokens += sum(token in tokenizer.byte_values for token in item["token_ids"])
        models[name] = {"saved_sequences_decoded": model_count, "unknown_token_instances": unknowns,
                        "byte_token_instances": byte_tokens, "invalid_byte_replacement_instances": invalid}
        total += model_count; bad_bytes += invalid
    assert total == 7200
    return {"status": "PASS", "saved_sequences_decoded": total, "models": models,
            "invalid_byte_replacement_instances": bad_bytes,
            "new_tokenizer": new.metadata, "T42_tokenizer": old.metadata,
            "primary_sources": PRIMARY_SOURCES,
            "scope": "independent saved ID decoding only, not BPE re-encoding, network inference or a new evaluation bank"}


def self_test():
    for value in ("", "texto ñ /", "🧩", "\ufffd", "\x00", "𐀀", "\U0010ffff"):
        assert decode_byte_run(value.encode()) == (value, 0)
    assert decode_byte_run(b"\xf0\x9f") == ("\ufffd\ufffd", 2)
    assert decode_byte_run(b"\xc0\xaf") == ("\ufffd\ufffd", 2)
    assert decode_byte_run(b"\xed\xa0\x80") == ("\ufffd\ufffd\ufffd", 3)
    assert decode_byte_run(b"a\xffb") == ("a\ufffdb", 1)
    assert decode_byte_run(b"\xf4\x90\x80\x80") == ("\ufffd"*4, 4)


if __name__ == "__main__":
    self_test()
    print("saved_token_decoder_self_test_pass: synthetic fixtures only")

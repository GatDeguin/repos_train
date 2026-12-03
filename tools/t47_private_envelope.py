"""Private research-result envelope; never contains or prints a private key.

The logger exports ciphertext only. Decryption is a separate local command.
No corpus text, RGB video, or unencrypted coordinate array belongs in logs.
"""
import base64
import hashlib
import json
import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

AAD = b"T47"
PUBLIC_SHA256 = "a7b46f6b1fca5adbac86f45674b8db5732e862aa325b6f3573c8c9c1bb538f81"
MAX_LOG_BYTES = 8_000_000
CHUNK_CHARS = 4096


def digest(data):
    return hashlib.sha256(data).hexdigest()


def oaep():
    return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None)


def pack(data, public_pem):
    if digest(public_pem) != PUBLIC_SHA256:
        raise ValueError("unexpected recipient public key")
    pub = serialization.load_pem_public_key(public_pem)
    if not isinstance(pub, rsa.RSAPublicKey) or pub.key_size != 3072:
        raise ValueError("expected RSA3072 recipient")
    key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, data, AAD)
    encoded = base64.b64encode(ciphertext).decode("ascii")
    chunks = [encoded[i:i+CHUNK_CHARS] for i in range(0, len(encoded), CHUNK_CHARS)]
    meta = {
        "schema": 1, "suite": "AES-256-GCM+RSA3072-OAEP-SHA256",
        "recipient_public_sha256": PUBLIC_SHA256,
        "plaintext_sha256": digest(data), "plaintext_bytes": len(data),
        "ciphertext_sha256": digest(ciphertext), "ciphertext_bytes": len(ciphertext),
        "wrapped_key_b64": base64.b64encode(pub.encrypt(key, oaep())).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "aad_b64": base64.b64encode(AAD).decode("ascii"),
        "chunk_chars": CHUNK_CHARS, "chunks": len(chunks), "base64_chars": len(encoded),
    }
    log_bytes = len("T47_ENVELOPE_META ") + len(json.dumps(meta)) + 1
    log_bytes += sum(len("T47_ENVELOPE_CHUNK ") + len(json.dumps({"i": i, "data": c})) + 1
                     for i, c in enumerate(chunks))
    log_bytes += 256  # final completion record
    if log_bytes > MAX_LOG_BYTES:
        raise ValueError("encrypted envelope exceeds 8 MB log budget")
    meta["estimated_log_bytes"] = log_bytes + 64
    return meta, chunks


def unpack(meta, chunks, private_pem):
    if meta.get("schema") != 1 or meta.get("suite") != "AES-256-GCM+RSA3072-OAEP-SHA256":
        raise ValueError("unknown envelope schema")
    if meta.get("recipient_public_sha256") != PUBLIC_SHA256:
        raise ValueError("unexpected recipient fingerprint")
    if meta.get("chunk_chars") != CHUNK_CHARS or len(chunks) != meta.get("chunks"):
        raise ValueError("incomplete chunk set")
    if not 1 <= len(chunks) <= MAX_LOG_BYTES // CHUNK_CHARS + 1:
        raise ValueError("chunk count outside bound")
    if any(not isinstance(c, str) or not 0 < len(c) <= CHUNK_CHARS for c in chunks):
        raise ValueError("invalid chunk length")
    if any(len(c) != CHUNK_CHARS for c in chunks[:-1]):
        raise ValueError("unexpected short nonfinal chunk")
    encoded = "".join(chunks)
    if len(encoded) != meta.get("base64_chars") or len(encoded) > MAX_LOG_BYTES:
        raise ValueError("encoded length mismatch")
    ciphertext = base64.b64decode(encoded, validate=True)
    if len(ciphertext) != meta.get("ciphertext_bytes") or digest(ciphertext) != meta.get("ciphertext_sha256"):
        raise ValueError("ciphertext integrity mismatch")
    nonce = base64.b64decode(meta["nonce_b64"], validate=True)
    aad = base64.b64decode(meta["aad_b64"], validate=True)
    if len(nonce) != 12 or aad != AAD:
        raise ValueError("invalid nonce or associated data")
    private = serialization.load_pem_private_key(private_pem, password=None)
    if not isinstance(private, rsa.RSAPrivateKey) or private.key_size != 3072:
        raise ValueError("expected RSA3072 private key")
    pub = private.public_key().public_bytes(serialization.Encoding.PEM,
                                          serialization.PublicFormat.SubjectPublicKeyInfo)
    if digest(pub) != PUBLIC_SHA256:
        raise ValueError("private key does not match recipient")
    key = private.decrypt(base64.b64decode(meta["wrapped_key_b64"], validate=True), oaep())
    if len(key) != 32:
        raise ValueError("invalid AES key length")
    data = AESGCM(key).decrypt(nonce, ciphertext, aad)
    if len(data) != meta.get("plaintext_bytes") or digest(data) != meta.get("plaintext_sha256"):
        raise ValueError("plaintext integrity mismatch")
    return data


def emit_envelope(meta, chunks):
    print("T47_ENVELOPE_META", json.dumps(meta, sort_keys=True), flush=True)
    for i, chunk in enumerate(chunks):
        print("T47_ENVELOPE_CHUNK", json.dumps({"i": i, "data": chunk}), flush=True)
    print("T47_ENVELOPE_COMPLETE", json.dumps({
        "ciphertext_sha256": meta["ciphertext_sha256"], "chunks": len(chunks),
        "plaintext_sha256": meta["plaintext_sha256"],
    }, sort_keys=True), flush=True)


def parse_log(text):
    """Ignore runner timestamps; require exactly one complete framed envelope."""
    meta = None
    chunks = {}
    end = None
    for line in text.splitlines():
        for tag in ("T47_ENVELOPE_META", "T47_ENVELOPE_CHUNK", "T47_ENVELOPE_COMPLETE"):
            pos = line.find(tag + " ")
            if pos < 0:
                continue
            obj = json.loads(line[pos+len(tag)+1:])
            if tag == "T47_ENVELOPE_META":
                if meta is not None:
                    raise ValueError("multiple envelopes in log")
                meta = obj
            elif tag == "T47_ENVELOPE_CHUNK":
                i = obj["i"]
                if type(i) is not int or i < 0 or i in chunks:
                    raise ValueError("duplicate or invalid chunk index")
                chunks[i] = obj["data"]
            else:
                if end is not None:
                    raise ValueError("multiple envelope completion records")
                end = obj
    if meta is None or end is None:
        raise ValueError("missing envelope metadata or completion marker")
    if (end.get("ciphertext_sha256") != meta.get("ciphertext_sha256") or
        end.get("plaintext_sha256") != meta.get("plaintext_sha256") or
        end.get("chunks") != meta.get("chunks")):
        raise ValueError("completion record mismatch")
    n = meta.get("chunks")
    if type(n) is not int or not 1 <= n <= MAX_LOG_BYTES // CHUNK_CHARS + 1:
        raise ValueError("invalid declared chunk count")
    if set(chunks) != set(range(n)):
        raise ValueError("missing or out-of-range chunks")
    return meta, [chunks[i] for i in range(n)]

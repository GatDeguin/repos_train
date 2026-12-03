"""T51 uses the existing recipient/schema, with a declared 16 MB log ceiling.

Historical T50 source and its 8 MB limit remain unchanged on disk. Import this
wrapper for T51 packing/parsing; one complete envelope is emitted per run.
"""
import t50_private_envelope as _parent

MAX_LOG_BYTES = 16_000_000
_parent.MAX_LOG_BYTES = MAX_LOG_BYTES
PUBLIC_SHA256 = _parent.PUBLIC_SHA256
AAD = _parent.AAD
CHUNK_CHARS = _parent.CHUNK_CHARS


def pack(data, public_pem):
    try:
        return _parent.pack(data, public_pem)
    except ValueError as exc:
        if "log budget" in str(exc):
            raise ValueError("T51 envelope exceeds the predeclared 16 MB log budget") from exc
        raise


unpack = _parent.unpack
parse_log = _parent.parse_log
emit_envelope = _parent.emit_envelope

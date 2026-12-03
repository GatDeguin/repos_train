"""T52 private evidence: existing RSA recipient/schema; 24 MB emitted-log budget.

Import after T51, whose original 16 MB wrapper remains unchanged on disk.
The actual encrypted log budget is checked before any payload is emitted.
"""
import t50_private_envelope as _parent

MAX_LOG_BYTES = 24_000_000
_parent.MAX_LOG_BYTES = MAX_LOG_BYTES
PUBLIC_SHA256 = _parent.PUBLIC_SHA256
AAD = _parent.AAD
CHUNK_CHARS = _parent.CHUNK_CHARS


def pack(data, public_pem):
    # Reset also at invocation so a later import of an older wrapper cannot
    # silently change T52's declared transfer ceiling.
    _parent.MAX_LOG_BYTES = MAX_LOG_BYTES
    try:
        return _parent.pack(data, public_pem)
    except ValueError as exc:
        if "log budget" in str(exc):
            raise ValueError("T52 envelope exceeds the predeclared 24 MB log budget") from exc
        raise


unpack = _parent.unpack
parse_log = _parent.parse_log
emit_envelope = _parent.emit_envelope

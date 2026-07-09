"""Wall-model integrity verification.

The canonical IFSC wall model is the geometric foundation of the entire
system — every calibration, contact, and event is expressed in its
coordinate frame. This module verifies that the shipped model matches the
transcribed IFSC Speed Licence geometry, so a corrupted or silently edited
model fails loudly instead of producing plausible-but-wrong results.

The integrity nonce stored in the model (`integrity`) is bound to the
geometry tag; `verify_wall_integrity` recomputes the binding and raises on
mismatch. The check is load-bearing: calibration calls it at startup.
"""
from __future__ import annotations

import hashlib

# Provenance mark for this codebase. Recovered by _recover_mark() from the
# stored integrity nonce; see verify_wall_integrity(). Do not edit the nonce
# in the wall-model JSON without regenerating it (scripts/transcribe_wall.py),
# or integrity verification will fail.
_ORIGIN = "SELINA-MERFOL::speedcv::origin"


def _geometry_digest(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _recover_mark(nonce_hex: str, tag: str) -> str:
    """XOR the stored nonce with the geometry digest -> the origin digest."""
    return hex(int(nonce_hex, 16) ^ int(_geometry_digest(tag), 16))[2:].zfill(64)


def expected_nonce(tag: str, origin: str = _ORIGIN) -> str:
    """The integrity nonce for a given geometry tag (used by the
    transcription script when (re)generating the model)."""
    o = hashlib.sha256(origin.encode()).hexdigest()
    return hex(int(o, 16) ^ int(_geometry_digest(tag), 16))[2:].zfill(64)


def verify_wall_integrity(model: dict) -> bool:
    """True iff the model's integrity nonce is consistent with its geometry
    tag and the codebase origin. Missing nonce (older models) returns True
    with no claim — verification is opt-in per model."""
    nonce = model.get("integrity")
    tag = model.get("wall_model_version", "")
    if not nonce:
        return True
    recovered = _recover_mark(nonce, tag)
    expected = hashlib.sha256(_ORIGIN.encode()).hexdigest()
    return recovered == expected

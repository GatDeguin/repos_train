"""Validate the private external 104-to-57 shoulder-normalized geometry adapter.

Input coordinates use the T83 104-landmark layout in shoulder-normalized isotropic
units, with zeros at invalid joints. Uniformly sampled input times are in seconds.
The caller supplies native T108 code, the original frozen candidate terms, and the
exact T113 targets function. No download, training, or corpus serialization occurs.
"""
import hashlib
import numpy as np

WEIGHTS_SHA = "f3a6bd71d78c1b4de9fe1cb15bcd6aa36c131187f910b9417ed0c8b8b360a8d8"
VOCAB_SHA = "e301b2c7b69822fb96031b49c6feaccf52525a652c31dbbd22e475ba0b1a205d"
FACE104 = (1,4,10,13,14,17,33,133,159,145,263,362,386,374,61,291,70,63,105,66,107,336,296,334,293,300,78,308,152)
SELECT = [0,11,12,13,14,15,16,*range(33,75),*(75+FACE104.index(j) for j in (1,33,263,61,291,13,14,152))]


def sha_array(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def from104(x, m, fps):
    if x.ndim != 3 or x.shape[1:] != (104,2) or m.shape != x.shape[:2] or m.dtype != bool:
        raise ValueError("expected [frames,104,2] x/y and a Boolean [frames,104] validity mask")
    if not np.isfinite(x).all() or np.max(np.abs(x),initial=0)>8.00001 or np.any(x[~m]!=0):
        raise ValueError("invalid normalized geometry or nonzero missing joints")
    if not 1<=fps<=120:
        raise ValueError("sampling rate")
    a, w = x[:,SELECT].astype(np.float32), m[:,SELECT].copy()
    shoulders = w[:,1] & w[:,2]
    if np.any(w.any(1)&~shoulders):
        raise ValueError("valid joints without anchor")
    anchor=(a[:,1]+a[:,2])*0.5
    unit=np.linalg.norm(a[:,1]-a[:,2],axis=1)
    if np.any(np.abs(anchor[shoulders])>0.002) or np.any(np.abs(unit[shoulders]-1)>0.002):
        raise ValueError("expected shoulder-centered isotropic coordinates")
    return (a, w, None, 0, None, float(fps))

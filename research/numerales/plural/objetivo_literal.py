"""A reversible Spanish text target with a fixed 259-symbol alphabet.

PAD=0, BOS=1, EOS=2. The IDs 3..258 refer to single UTF-8 bytes. Tokens preserve
sequence order, plural endings, numerals, negation and punctuation as written.
Normalization intentionally disregards case, repeated whitespace and canonical
Unicode spelling. No gloss or sign boundary is inferred by this codec.
"""
import unicodedata

PAD, BOS, EOS, BYTE_OFFSET = 0, 1, 2, 3
ALPHABET_SIZE = 259

def normaliza(texto):
    minusculas=unicodedata.normalize('NFC',texto).casefold()
    return ' '.join(unicodedata.normalize('NFC',minusculas).split())

def codifica(texto):
    return (BOS, *(b+BYTE_OFFSET for b in normaliza(texto).encode('utf-8')), EOS)

def decodifica(ids):
    ids=tuple(ids)
    if len(ids)<2 or ids[0]!=BOS or ids[-1]!=EOS:
        raise ValueError('Se esperan marcadores de comienzo y fin.')
    return bytes(b-BYTE_OFFSET for b in ids[1:-1]).decode('utf-8')

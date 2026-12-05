"""Corpus metrics pinned to the T102 configuration. pip install sacrebleu==2.5.1."""
import unicodedata
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

def scores(rows):
    assert sacrebleu.__version__=='2.5.1'
    def normalize(s):return ' '.join(unicodedata.normalize('NFC',s).lower().split())
    refs=[normalize(r) for r,h in rows]; hyps=[normalize(h) for r,h in rows]
    b=BLEU(lowercase=True,tokenize='13a',smooth_method='exp',effective_order=False).corpus_score(hyps,[refs])
    c=CHRF(char_order=6,word_order=2,beta=2,lowercase=True,whitespace=False,eps_smoothing=False).corpus_score(hyps,[refs])
    return {'bleu_13a':b.score,'chrfpp':c.score,'bleu_ref_len':b.ref_len,'bleu_sys_len':b.sys_len,'sacrebleu':sacrebleu.__version__}

"""Verify committed metadata and results, optional independent rerun of the pronoun probe."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def metrics(p):
    return {k: v for k, v in read(p).items() if k not in {"elapsed_seconds", "peak_rss_KiB_linux"}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeticion-sonda", type=Path)
    p.add_argument("--salida", type=Path)
    args = p.parse_args()
    lex = read(HERE / "encoder/lexico.json")
    results = {}
    for arm, tab in lex["paired_against_previous"]["full_sequence_dtw"].items():
        old_only, new_only = tab.get("old_only", 0), tab.get("new_only", 0)
        discordant = old_only + new_only
        low = min(old_only, new_only)
        prob = min(1, 2*sum(math.comb(discordant, k) for k in range(low+1)) / 2**discordant)
        results[arm] = dict(n=sum(tab.values()), before=tab.get("both",0)+old_only,
                            after=tab.get("both",0)+new_only, gains=new_only, losses=old_only,
                            exact_p_two_sided_unadjusted=prob)
    part = read(HERE / "particion.json")
    receipts = read(HERE / "recepciones.json")
    assert len(receipts) == part["fit"]["n"]+part["dev"]["n"] and all("error" not in r for r in receipts.values())
    probe = metrics(HERE / "sonda_resultado.json")
    panel = probe["dev_weak"]["MIL"]["original"]
    assert sum(r[1] for r in panel["by_recording"].values()) == panel["n"]
    assert sum(r[0] for r in panel["by_recording"].values()) == panel["top1"]
    frozen = read(HERE / "composicion/manifiesto.json")
    hours = read(HERE / "composicion/extraccion_horas.json")
    assert {r["ref"] for r in frozen} == {"nosotros","ellos","aislado","horas"}
    assert set(hours) == {"horas_2","horas_3"}
    assert set(read(HERE / "composicion/h543_horas.json")) == set(hours)
    translation = read(HERE / "composicion/espanol_horas.json")
    assert all(translation[m]["original"]["generation"]["omitted_numbers"]==2 for m in ("511203_ce_raw","511204_ce_raw"))
    checks = {"pares_correctos_lexico":results, "poses_fit_dev_recibidas":len(receipts),
              "grabaciones_dev":len(panel["by_recording"]), "extracciones_primarias_horas":len(hours)}
    if args.repeticion_sonda:
        assert metrics(args.repeticion_sonda)==probe
        checks["sonda_repetida"] = {"identicas":True, "campos_excluidos":["elapsed_seconds","peak_rss_KiB_linux"],
                                     "sha256_de_metricas_y_pesos":sha256(json.dumps(probe,sort_keys=True,separators=(",",":")).encode()).hexdigest()}
    text = json.dumps(checks,ensure_ascii=False,indent=2)+"\n"
    print(text, end="")
    if args.salida:
        args.salida.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

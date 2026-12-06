"""Index the metadata of two UNCuyo dictionary pages. Never fetch media URLs."""
import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

from composicion.fuente import ARCHIVES, read

HOME = "https://www.diccionariodigitallsa.com/"
ROOT_CAPTURE = "https://web.archive.org/web/20250917164622id_/" + HOME


class Gallery(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = set()

    def handle_starttag(self, tag, attrs):
        if tag != "img":
            return
        attrs = dict(attrs)
        source = (attrs.get("src") or "").split("/v1/")[0]
        label = (attrs.get("alt") or "").strip()
        if label and source.startswith("https://static.wixstatic.com/media/") and source.lower().endswith(".gif"):
            self.entries.add((label, source))


def catalog(root, groups):
    marker = '"pagesMap":'
    directory, _ = json.JSONDecoder().raw_decode(root.decode("utf-8").split(marker, 1)[1].lstrip())
    if not directory or not all(k == row["pageId"] for k, row in directory.items()):
        raise ValueError("Unexpected institutional directory")
    records = []
    summary = {"portada": ROOT_CAPTURE, "sha256_html_portada": hashlib.sha256(root).hexdigest(),
               "titulos_de_pagina": len(directory), "indices_de_galeria": {}}
    for group, raw in groups.items():
        parser = Gallery()
        parser.feed(raw.decode("utf-8"))
        if not parser.entries:
            raise ValueError(f"No labelled GIFs in gallery {group}")
        summary["indices_de_galeria"][group] = {
            "captura": ARCHIVES[group], "sha256_html": hashlib.sha256(raw).hexdigest(),
            "entradas_con_rotulo_y_gif": len(parser.entries),
        }
        records.extend((HOME + group, label, source) for label, source in sorted(parser.entries))
    return records, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--resumen", type=Path)
    args = parser.parse_args()
    records, summary = catalog(read(ROOT_CAPTURE), {g: read(u) for g, u in ARCHIVES.items()})
    args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.resumen:
        args.resumen.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))

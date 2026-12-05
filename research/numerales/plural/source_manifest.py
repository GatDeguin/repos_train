"""Verify the paired lexical labels in the source article without opening their videos."""
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
pdf=Path(sys.argv[1])
assert hashlib.sha256(pdf.read_bytes()).hexdigest()=='23cd036522b9d87a734844d38e72fa4f0aa7de70bca37cbdd7ae05f99c93cf9d'
body=subprocess.check_output(['pdftotext','-layout',str(pdf),'-']).decode().rsplit('RESUMEN EN LSA:',1)[1]
lines=dict(re.findall(r'^\s*(\w+)\s+(https://(?:youtu\.be/|www\.youtube\.com/watch\?v=)[\w-]+)',body,flags=re.MULTILINE))
labels={'bicicleta':('BICICLETA','BICICLETAS'),'libro':('LIBRO','LIBROS'),'médico':('MEDICO','MEDICOS'),'mes':('MES','MESES'),'moneda':('MONEDA','MONEDAS'),'niñx':('NIÑX','NIÑXS'),'persona':('PERSONA','PERSONAS')}
protocol=json.loads((root/'protocol.json').read_text())
with (root/'pares_fuente.csv').open('w',newline='',encoding='utf-8') as f:
    out=csv.writer(f)
    out.writerow(('lema','numero','rotulo_anexo','particion','url_obra','fuente_etiqueta','estado_video'))
    for lemma,forms in labels.items():
        role=next(k for k in ('fit','development','test_sealed') if lemma in protocol[k])
        for number,label in zip(('singular','plural'),forms):
            out.writerow((lemma,number,label,role,lines[label],'Moretti et al., 2023, anexo p. 24, DOI 10.5281/zenodo.7956672','No abierto para aprendizaje ni puntuación'))

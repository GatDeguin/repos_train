"""Resolve two editorial labels using SQLite and the ZIP central directory only."""
import argparse
import hashlib
import json
import sqlite3
from zipfile import ZipFile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('archive',type=Path)
p.add_argument('out',type=Path)
a=p.parse_args()
with ZipFile(a.archive) as z:
    db=sqlite3.connect(':memory:')
    raw=z.read('data/bd')
    db.deserialize(raw)
    qry="""select word.id, word.fullName, word.sign, language.name
           from word join letter on word.id_letter=letter.id
           join language on letter.id_language=language.id
           where word.name in ('nene','nenes') order by word.id"""
    rows=[]
    for key,label,sign,lang in db.execute(qry):
        member=f'media/languages/{lang}/letras/n/{label}/{sign}'
        i=z.getinfo(member)
        rows.append({'word_id':key,'spanish':label,'member':member,'declared_media_bytes':i.file_size,'directory_crc32':f'{i.CRC:08x}'})
assert [r['spanish'] for r in rows]==['nene','nenes']
result={'fuente':'Sueñaletras, CEDETi UC, Argentina','consulta':'tablas word, letter y language y directorio central del ZIP',
        'institucion':'https://www.cedeti.cl/tecnologias-inclusivas/software-educativo/suenaletras/',
        'editorial_database_sha256':hashlib.sha256(raw).hexdigest(),
        'media_contents_opened':False,'frames_read':0,'use':'reserva posterior a selección; dos realizaciones de un solo sustantivo, sin identidad comparativa de señante','rows':rows}
a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

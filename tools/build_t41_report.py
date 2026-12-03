"""Format the verified final three-seed T41 aggregate; no new analysis or inference."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import json
import hashlib
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def num(x, digits=2):
    return f'{x:.{digits}f}'.replace('.', ',')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--aggregate', required=True, type=Path)
    parser.add_argument('--assessment', required=True, type=Path)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    a = read(args.aggregate)
    assert a['status'] == 'aggregated_verified_artifacts'
    assert a['seeds'] == [411202, 411203, 411204]
    # The fixed-method narrative below is only valid for this exact study.
    assert hashlib.sha256(json.dumps(a['cross_run_identity'], sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest() == 'c97d15c258a327d8508c0dd29ff51b6b8ca5cfb0af33b10a0681999e12314842'
    seeds = a['seeds']
    reps = a['per_seed_reports']
    primary = a['comparisons']['physical16_minus_fixed48_visual']['joint_metrics']['strict']
    freq = reps[str(seeds[0])]['frequency']['counts']
    resources = a['resource_cost']['per_seed']
    def count(seed, view, metric='strict', arm='visual', kind='original'):
        return reps[str(seed)][f'{view}:{arm}:{kind}']['counts'][metric]
    def mean(view, metric='strict', arm='visual', kind='original'):
        return statistics.mean(count(s, view, metric, arm, kind) for s in seeds)
    lines = [
        '# SLT-LSA — T41: resolución temporal, tres semillas y controles',
        '',
        'Fecha del informe: ' + datetime.now(ZoneInfo('America/Argentina/Buenos_Aires')).strftime('%d/%m/%Y %H:%M') + ' (Buenos Aires).',
        '',
        '## Resultado e interpretación',
        '',
        args.assessment.read_text().strip(),
        '',
        '## 1. Qué se comparó',
        '',
        'La pregunta fue si conservar cuadros sobre una grilla física de 16 Hz mejora la asociación entre poses y subtítulos respecto de comprimir cada clip a 48 cuadros. Se completó esta primera comparación de resolución temporal; no se ejecutó un brazo de 30 Hz.',
        '',
        'Las dos vistas parten de las mismas poses, los mismos pesos T34, la misma arquitectura y la misma supervisión. `fixed48` conserva el muestreo histórico redondeado, incluidas sus repeticiones en clips cortos. `physical16` selecciona cuadros nativos próximos a una grilla de 16 Hz, incluye los extremos y elimina duplicados. No interpola ni recorta la duración del clip.',
        '',
        'La entrada mantiene 104 puntos xy y máscaras booleanas de T34, extraídos de 543 puntos fuente. No es una evaluación de H553 ni de profundidad. Las velocidades se calculan sobre la secuencia nativa, con horizontes físicos mínimos de 1/16 y 1/4 de segundo, y se dividen por el tiempo observado antes de seleccionar cada vista. Ambas incluyen duración. Al cambiar la vista también cambia la escala física que abarca cada paso de las convoluciones; el contraste es entre representaciones temporales.',
        '',
        'El padding se distingue de los puntos ausentes. Normalización, atención y agregación excluyen los cuadros de padding. Cada clip conserva sus propias máscaras: el encoder no recibe las opciones, la referencia ni la máscara del otro miembro del par.',
        '',
        '## 2. Datos y ajustes',
        '',
        table(['Partición / elemento', 'Uso efectivo'], [
            ['FIT recuperado', '4.150 clips, con identidad de bytes verificada'],
            ['FIT con al menos una palabra del vocabulario', '4.138 clips'],
            ['Pares auxiliares de FIT', '369'],
            ['CAL', '72 pares / 144 clips, seis grabaciones de TRAIN'],
            ['DEV', '119 pares / 238 clips, siete grabaciones'],
            ['Vocabulario', '1.520 palabras; subconjunto filtrado de 1.199'],
            ['Semillas', ', '.join(map(str, seeds))],
            ['Modelos ajustados', '12: dos vistas × dos brazos × tres semillas'],
            ['Presupuesto por ajuste', '6 épocas; batch real 16 y cuatro pares auxiliares por actualización'],
            ['Selección', 'Mínima pérdida BCE ponderada en CAL; empate a favor de la época anterior'],
            ['TEST', 'Sin adquisición de poses ni evaluación'],
        ]),
        '',
        'Cada ajuste recorrió seis épocas con una agenda guardada. Dentro de cada semilla se igualaron ejemplos, pares y presupuesto de actualizaciones. Todos ajustaron los mismos parámetros desde los mismos pesos T34. El checkpoint elegido puede corresponder a una época anterior según CAL. Se midió el costo de cómputo; no se igualaron FLOPs ni tiempo de ejecución.',
        '',
        'La integración de las dos ejecuciones exige identidad exacta de las cohortes reales, bytes fuente, vocabulario, prior, referencias, pares y ajustes científicos. No basta con que ambas superen el mínimo de recuperación del 98%. En los artefactos finales, las huellas de identidad coinciden.',
        '',
        '## 3. Comparación principal: asociación estricta',
        '',
        'Un par estricto requiere que ambos clips favorezcan su subtítulo asociado y que se cumplan las dos comparaciones cruzadas. Es una medida de asociación entre representaciones; no certifica la traducción de una oración ni la comprensión de sus hechos.',
        '',
        table(['Semilla', '48 cuadros / 119', '16 Hz / 119', 'Diferencia de pares'], [[s, count(s, 'fixed48'), count(s, 'physical16'), f"{count(s, 'physical16')-count(s, 'fixed48'):+d}"] for s in seeds]),
        '',
        f"La diferencia media es **{num(primary['mean_count_difference_per_seed'])} pares por semilla**, equivalente a **{num(primary['mean_micro_rate_difference']*100)} puntos porcentuales** en la tasa micro. La diferencia macro, que da el mismo peso a cada grabación, es **{num(primary['mean_macro_recording_rate_difference']*100)} puntos porcentuales**, con intervalo bootstrap descriptivo del 95% **[{num(primary['recording_bootstrap_95'][0]*100)}; {num(primary['recording_bootstrap_95'][1]*100)}]**.",
        '',
        'El intervalo corresponde a la diferencia macro. Primero se promedian las diferencias de las semillas dentro de cada grabación; después se remuestrean siete grabaciones. Las semillas no se convierten en nuevos ejemplos independientes. El bootstrap de 20.000 réplicas y las 128 inversiones de signo del JSON son descriptivos, condicionados a estas semillas y a DEV reutilizado, sin un umbral de promoción predefinido.',
        '',
        '## 4. Controles completos',
        '',
        table(['Condición'] + [f'{s} · {v}' for s in seeds for v in ('48', '16 Hz')], [
            [label] + [count(s, view, arm=arm, kind=kind) for s in seeds for view in ('fixed48', 'physical16')]
            for label, arm, kind in [
                ('Geometría original', 'visual', 'original'),
                ('Control entrenado sin geometría', 'nuisance', 'zero'),
                ('Mismo modelo con geometría nula', 'visual', 'zero'),
                ('Geometría estática', 'visual', 'static'),
                ('Cuadros desordenados', 'visual', 'shuffle'),
                ('Secuencia invertida', 'visual', 'reverse'),
            ]
        ]),
        '',
        'Todas las cifras son pares estrictos sobre 119. El control entrenado sin geometría conserva duración, longitud y máscaras. Es distinto de anular coordenadas en un modelo entrenado con geometría: esa intervención cambia su distribución de entrada y por sí sola no mide la ventaja sobre un predictor entrenado para explotar información no geométrica.',
        '',
        f"La ventaja media visual sobre el control entrenado es {num(mean('fixed48')-mean('fixed48', arm='nuisance', kind='zero'))} pares para 48 cuadros y {num(mean('physical16')-mean('physical16', arm='nuisance', kind='zero'))} para 16 Hz. Su cambio debe leerse junto con el cambio del modelo visual ({num(mean('physical16')-mean('fixed48'))}) y el del control ({num(mean('physical16', arm='nuisance', kind='zero')-mean('fixed48', arm='nuisance', kind='zero'))}); una caída del control no es una mejora del modelo visual.",
        '',
        'El control estático usa la posición media por punto válido; el desordenamiento permuta sólo entre cuadros con máscaras idénticas; la inversión revierte coordenadas y máscaras. Las velocidades se recalculan tras cada intervención. No se exportó una cuantificación del porcentaje efectivo de cuadros permutados. Estático e invertido no son negaciones lingüísticas universales, y estos controles no sustituyen una evaluación semántica anotada.',
        '',
        '## 5. Coincidencias léxicas y prior de frecuencia',
        '',
        'Top-1 cuenta si la primera palabra propuesta aparece en el vocabulario del subtítulo; top-5 cuenta coincidencias en cinco posiciones. El subconjunto restringido se definió sólo en FIT: presencia en al menos seis clips, como máximo 12% de FIT y al menos tres grabaciones. El filtro no clasifica lingüísticamente palabras de contenido ni certifica señas o glosas.',
        '',
        table(['Métrica'] + [f'{s} · 48 → 16 Hz' for s in seeds] + ['Sólo frecuencia'], [
            [label] + [f"{count(s, 'fixed48', metric)} → {count(s, 'physical16', metric)}" for s in seeds] + [freq[metric]]
            for label, metric in [('Top-1 bruto / 238', 'raw_top1_hits'), ('Top-5 bruto / 1.190', 'raw_top5_hits'), ('Top-1 restringido / 238', 'content_top1_hits'), ('Top-5 restringido / 1.190', 'content_top5_hits')]
        ]),
        '',
        'El top-1 restringido vuelve a buscar la mejor palabra dentro del subconjunto; no equivale a contar cuántas primeras predicciones brutas pertenecen a ese subconjunto. Los top-k no son frases traducidas, recuperación de hechos ni cobertura de signos. El vocabulario es cerrado y procede de FIT histórico.',
        '',
        '## 6. Diferencias por grabación',
        '',
        table(['ID', 'Pares'] + [str(s) for s in seeds] + ['Media de tasas, pp'], [
            [f'R{i+1}', g['pairs']] + [f"{round(g['per_seed_rate_differences'][str(s)]['strict']*g['pairs']):+d}" for s in seeds] + [num(g['mean_seed_rate_differences']['strict']*100)]
            for i, g in enumerate(a['comparisons']['physical16_minus_fixed48_visual']['by_recording'])
        ]),
        '',
        'Las columnas por semilla son diferencias de pares estrictos (16 Hz − 48). La última columna es la media de diferencias de tasas entre semillas dentro de cada grabación.',
        '',
        '\n'.join(f'- **R{i+1}:** `{episode}`' for i, episode in enumerate(a['recordings'])),
        '',
        '## 7. Información conservada y costo observado',
        '',
        table(['Magnitud sobre FIT + CAL + DEV', '48 cuadros', '16 Hz'], [
            ['Cuadros fuente disponibles', '1.121.148', '1.121.148'],
            ['Pasos muestreados', '217.536', '602.711'],
            ['Cuadros nativos únicos conservados', '217.493', '602.711'],
            ['Fracción de cuadros nativos', '19,399%', '53,758%'],
            ['Mediana / rango de pasos por clip', '48 / 48–48', '116 / 21–320'],
        ]),
        '',
        'La mayor retención de cuadros es una propiedad de la representación. Su utilidad para la tarea se juzga por las métricas y controles anteriores.',
        '',
        table(['Semilla', 'Visual 48, s', 'Visual 16 Hz, s', 'Factor de tiempo', 'Factor de cuadros válidos', 'Época CAL: 48 / 16'], [
            [s, num(resources[str(s)]['models']['fixed48:visual']['reported_fit_seconds'], 1), num(resources[str(s)]['models']['physical16:visual']['reported_fit_seconds'], 1), num(resources[str(s)]['ratios']['visual']['physical16_over_fixed48_fit_seconds']), num(resources[str(s)]['ratios']['visual']['physical16_over_fixed48_valid_frame_exposures']), f"{resources[str(s)]['models']['fixed48:visual']['epoch_selected_on_cal']} / {resources[str(s)]['models']['physical16:visual']['epoch_selected_on_cal']}"] for s in seeds
        ]),
        '',
        f"Los doce ajustes suman {num(a['resource_cost']['sum_reported_fit_seconds_not_elapsed_wall_time']/60)} minutos de ajuste/CAL registrados. Esta suma combina ejecuciones que se superpusieron; no es tiempo de espera del usuario ni una medición de FLOPs. Los cuadros válidos excluyen padding; el costo real también incluye cálculo sobre el lote rellenado, carga, selección y guardado. No se midió latencia de inferencia de una aplicación local.",
        '',
        '## 8. Verificación e incidente de adquisición',
        '',
        'Las pruebas previas comprueban muestreo, horizontes físicos, máscaras, padding, gradientes y paridad sin padding con T34. La primera ejecución pasó 21 pruebas; la réplica reparada pasó 36, incluidas 15 pruebas de transporte simulado. El análisis estadístico tiene seis fixtures sintéticos. Son garantías de ingeniería, no pruebas de comprensión de LSA.',
        '',
        'El verificador independiente comprueba hashes, parentesco, cohortes, agendas, estructura de checkpoints, prior, mínimo CAL registrado y aritmética de reportes. Las verificaciones finales no registran errores. No vuelven a ejecutar los modelos: no reconstruyen logits desde pesos, pérdidas CAL ni el contraste lexical_both completo. Los resultados deben leerse con ese alcance de auditoría.',
        '',
        'El primer intento de la tercera semilla, run 46997158478, se detuvo antes de entrenar: 3.885/4.150 clips recuperados, con 265 errores HTTP 429 concentrados en tres grabaciones. El mínimo de cobertura no se redujo. La reparación impuso seis solicitudes por segundo y cuatro trabajadores, respetó las pausas del proveedor y eliminó reintentos anidados. Las políticas y estadísticas de transporte se conservaron por separado. Ese intento fallido no cuenta como una semilla entrenada.',
        '',
        '## 9. Alcance y decisión de proyecto',
        '',
        'CAL y DEV ya fueron usados en investigaciones anteriores. No son una validación ciega nueva. Las referencias son ocurrencias de palabras de subtítulos, sin anotación de señas, alineación temporal ni verificación de hechos. Un único slot de pose no acredita identidad del señante ni generalización a personas nuevas. Tampoco se probó otro dominio, webcam, streaming o generación de oraciones.',
        '',
        'T41 queda como investigación reproducible, con pesos y resultados completos. V6.2 y la referencia T34 conservan su papel operativo. Una mejora de este contraste no equivale a haber mejorado el traductor completo; tampoco permite atribuir un cambio frente a T34 sólo al número de cuadros, porque ambos brazos T41 comparten otros cambios de representación y selección.',
        '',
        'T42 quedó preparado como diseño **no ejecutado y no congelado**: una referencia encoder-decoder de poses a texto libre, vocabulario aprendido sólo en FIT, máscaras explícitas, decoder causal, selección CAL y control entrenado sin geometría. Su próximo paso es medir throughput y memoria en FIT antes de fijar presupuesto. El diseño distingue el artículo del código público y no afirma que haya pesos LSA compatibles verificados ni que sea una réplica exacta del artículo.',
        '',
        '## 10. Evidencia y reproducción',
        '',
        '- Dos primeras semillas: https://github.com/GatDeguin/repos_train/actions/runs/46996035305',
        '- Tercera semilla reparada: https://github.com/GatDeguin/repos_train/actions/runs/47000420051',
        '- Intento de adquisición fallido: https://github.com/GatDeguin/repos_train/actions/runs/46997158478',
        '- Código productor original: https://github.com/GatDeguin/repos_train/tree/88c5b3632e52af2d287e9cb6819578bb5dfc656e',
        '- Código productor de la réplica: https://github.com/GatDeguin/repos_train/tree/7bea9be17ebe85f866963f5a0d66eea84c6632dd',
        '- Auditoría y estadísticas, publicados antes de inspeccionar DEV de T41: https://github.com/GatDeguin/repos_train/tree/b18ce98985e2a6f416a539958bda1e49ba07f4a7',
        '- Diseño T42 y primera versión del gráfico: https://github.com/GatDeguin/repos_train/tree/fd7daa95767c6d0836c84712029c83c5f0a73173',
        '- Código consolidado y gráfico final: https://github.com/GatDeguin/repos_train/tree/' + args.source_commit,
        '- Referencia T42 de los autores: https://github.com/pedroodb/slt_models_tryout/tree/f34b97b0d1a0ff8c88bad4a4c996dbc4c2b9bb3f',
        '- Artículo oficial: https://sedici.unlp.edu.ar/bitstream/handle/10915/176192/Documento_completo.pdf-PDFA.pdf?isAllowed=y&sequence=1',
        '',
        'El paquete conserva los dos artefactos T41 completos, el artefacto padre T34, el intento fallido, verificaciones, agregado, gráfico PNG/SVG, correspondencia de grabaciones y procedencia. Los pesos están dentro de los ZIP originales, sin seleccionar sólo los modelos favorables. No incluye poses fuente, videos, captions completos ni el caché privado.',
        '',
        'Para auditar, extraer cada ZIP T41 en un directorio separado y ejecutar `tools/verify_t41_artifact.py` con `--audit`, `--parent-zip` y `--out`. Integrar los recibos aprobados con `tools/summarize_t41_results.py`; el script exige cohortes iguales. `tools/plot_t41_results.py` genera el gráfico desde el JSON agregado. Los tres scripts de análisis usan Python, NumPy y biblioteca estándar; el gráfico añade Matplotlib. El entrenamiento utilizó Python 3.13, PyTorch 2.10.0 CPU, NumPy 2.3.5, pose-format 0.15.0 y safetensors 0.7.0, según los workflows fijados.',
    ]
    for i, line in enumerate(lines):
        if line.startswith('- ') and ': https://' in line:
            title, url = line[2:].split(': ', 1)
            lines[i] = '- [' + title + '](' + url + ')'
    args.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'report': str(args.out.resolve()), 'words': len('\n'.join(lines).split()), 'seeds': seeds}))


if __name__ == '__main__':
    main()

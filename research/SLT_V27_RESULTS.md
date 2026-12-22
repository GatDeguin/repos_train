# SLT-LSA V27 · Qué traducciones cambiaron con el video

22 de diciembre de 2026 · Investigación con una persona visible por toma. No se habilitan subtítulos ni validación humana.

## Dictamen

En desarrollo se obtuvieron dos bienvenidas completas con el mismo modelo, conservando la fórmula en español y cambiando el destino. Las oraciones no figuraban completas en el ajuste. El lector conocía el comienzo y disponía de dos nombres obtenidos de otra guía. Volver a procesar los MP4 presegmentados sin audio reprodujo ambos aciertos. El resultado sigue siendo de vocabulario restringido y posterior a observar errores en esas escenas.

La prueba original de cambio de destino falló. Una prueba posterior con otros dos destinos reveló una asignación errónea aunque ambas extracciones coincidían. Se conserva la abstención en producción. Tampoco queda identificado el movimiento que modifica la oración.

## Diseño y exposición

- Se procesaron 48 clips de siete emisiones de [LSA-T](https://pedroodb.github.io/publications/2022dal/) ya exploradas en TRAIN y 17 [signoguías de la Administración de Parques Nacionales](https://www.argentina.gob.ar/parquesnacionales/audioguias-y-signoguias) en tres etapas de 11, 4 y 2 grabaciones. Las guías aportan 53.355 cuadros al barrido completo y los clips de TRAIN, 5.211. Hay 90 intervalos únicos en las guías, además de tres extensiones de apoyos. No se trata de 90 grabaciones independientes.
- El control combina barrido automático, muestreo visual e inspección de anomalías y vecinos. Las detecciones auxiliares sobre las manos se conservan en el registro bruto. Se retira un último cuadro negro de una guía. No se encontraron copias exactas de los recortes centrales reducidos entre segmentos distintos en cada banco. No se certifica identidad ni independencia por persona. La toma es la unidad de admisión.
- El modelo procesa puntos de manos, parte superior del cuerpo y cara. La franja de subtítulos queda fuera del recorte. No recibe audio, transcripción, reloj, identidad, respuesta vecina ni título. El texto delimita las ventanas antes de inferir y aporta supervisión débil. Cada evaluación usa todo el segmento. No se ha validado la segmentación automática de un flujo.
- Se comparan el rastreo de 32 cuadros equiespaciados y el de todos los cuadros remuestreado a 32. Sólo cuenta el acierto en ambos. Son dos vistas correlacionadas. Una emisión indebida en cualquiera cuenta como error. Se conservan acentos y orden, se omiten signos y capitalización. Una abstención en un positivo vale como eliminación de todas sus palabras.
- [V27](SLT_V27_PROTOCOL.md) se registró en c1c571b y la arquitectura de la primera transferencia en d697e93. [V27-B](SLT_V27B_PROTOCOL.md) quedó en 026bde7. Antes de la primera predicción el control de cardinalidad detuvo el ajuste porque la comparación con los nombres ignoraba la contracción española. Se corrigió la expansión del artículo en f38ae7c, sin modificar los datos. [El control de destinos ajenos](SLT_V27_OPEN.md) se fijó en 251b1a7 antes de puntuar las últimas dos guías.

## Resultados por banco

Cada par reúne las dos oraciones de una misma emisión o guía y exige un único ajuste. Las bienvenidas de distintos destinos forman además un contraste transversal. Ese contraste no suma otra muestra al denominador.

| Banco y sistema | Exactas | Pares exactos | Falsas emisiones |
|---|---:|---:|---:|
| CN histórico, lector por posición con movimiento global | 1/6 | 0/3 | 0/19 |
| CN histórico, alineación local | 5/6 | 2/3 | 0/19 |
| CN histórico, alineación sin rechazo | 5/6 | 2/3 | 19/19 |
| Primeras guías reservadas, por posición con alineación | 1/6 | 0/3 | 0/9 |
| Primeras guías reservadas, recuperación de frases | 3/6 | 1/3 | 0/9 |
| Primeras guías reservadas, composición restringida | 3/6 | 1/3 | 0/9 |
| Segundo contraste, V27-B en reserva | 1/4 | 0/2 | 1/10 |
| Mismo contraste, V27-C en desarrollo | 1/4 | 0/2 | 1/10 |
| Mismo contraste, V27-D en desarrollo | 2/4 | 0/2 | 1/10 |

Las filas comparten ejemplos. V26 estudió objetos y tamaños en una narración diferente. El nuevo banco no permite informar una ganancia frente a esas cifras como si fuese la misma tarea.

### Emisiones de CN

Se retiró cada emisión completa por turno. La alineación usa regresión regularizada con núcleos, distancias locales y una decisión de pertinencia calibrada por grupo de ajuste. La validación por palabras suma 3 ediciones en 42 palabras, con el peor recuento por oración de las dos vistas. La única variación coincide con la paráfrasis admitida de antemano. El lector alcanza su límite de vocabulario posicional. Se obtienen seis equivalencias y tres pares equivalentes.

El control sin orden obtuvo 3/6, visibilidad 2/6, mezcla 1/6 y permutación de etiquetas 0/6. La duración sola identifica la función en los seis positivos si se sabe que son positivos. Al obligar a entregar seis textos en todo el panel obtuvo 0/6 exactos y ocupó los seis lugares con negativos. La alineación mantuvo 5/6 y cero negativos. Al reducir las consultas a 1,8 segundos centrales desaparecieron los pares exactos. La demostración directa con el mismo lector sobre cinco MP4 de una emisión reprodujo dos oraciones y tres abstenciones. Los mensajes son fórmulas conocidas.

### Signoguías

En la primera reserva se retiraron tres grabaciones juntas. La composición produjo seis respuestas, cinco equivalentes y dos pares equivalentes. El único par literal repite frases de otra guía y también lo logra un método sin orden temporal. En el contraste entre parques el sistema usó el mismo lugar dos veces. Falló el criterio de transferencia.

Para la segunda reserva se usaron 59 segmentos de diez guías de ajuste. Ambos nombres procedían de menciones narrativas de la misma guía. Dos grabaciones completas con 14 consultas se mantuvieron fuera. El lector aprendió el comienzo compartido y aplicó la contracción española del artículo. El inventario de dos sintagmas fue delimitado específicamente para este contraste. Los cierres se recuperan por similitud. No se exige que las dos aperturas reciban nombres distintos.

| Variante en la segunda reserva | Bienvenidas exactas | Nombre correcto en menciones internas | Ediciones sobre 24 palabras |
|---|---:|---:|---:|
| B, coincidencia local original | 1/2 | 1/4 | 13 |
| B, visibilidad sola | 2/2 | 2/4 | 16 |
| C, contexto ampliado | 1/2 | 2/4 | 13 |
| D, canales separados | 2/2 | 1/4 | 10 |
| D, sólo forma para el nombre | 2/2 | 1/4 | 10 |
| D, sólo variación para el nombre | 1/2 | 1/4 | 13 |
| D, tercer candidato | 2/2 | 0/4 | 10 |
| D, apoyo corto | 2/2 | 2/4 | 10 |

C y D son exploratorios. Tras inspeccionar el desfase entre señas y subtítulos se ampliaron los tres apoyos a 280 cuadros cada uno. C usa ventanas de distintas duraciones sobre la mano más visible del ajuste. D busca por separado el nivel y la variación de muñeca y dedos en la segunda mitad de cada saludo. Se examinaron distintas restricciones temporales y formas de agregar similitudes en los mismos ejemplos. Las extensiones de apoyo no fueron necesarias para acertar las dos aperturas. D emitió tres de los cuatro positivos, con tres equivalencias, un par equivalente y un error en un control narrativo. El nombre calculado en las cuatro menciones se puntúa aun cuando se rechaza la fórmula.

### Alcance de los controles

Los dos nombres se conservaron al interpolar detecciones ausentes dentro de cada clip y fijar todos los indicadores de visibilidad. Esa interpolación puede dejar huellas de las omisiones originales. También se conservaron con los últimos 16 cuadros de representación congelados tras esa interpolación. Con coordenadas nulas el lector especializado se abstuvo en ambos. La duración de los dos saludos sigue el orden de la duración de los apoyos originales. El control individual de duración no logró el contraste. Una regla que mirase la pareja completa sí podría aprovechar ese orden.

Al ocultar la ventana de ocho muestras seleccionada por D sin consultar la referencia, un cambio de nombre se produjo en una vista y no se repitió en la otra. Uno de los dos controles temporales no tenía actividad comparable. Falta evidencia selectiva y replicable de un movimiento con significado.

La prueba adicional de un lector de bienvenidas aplicó consenso y un margen calibrado en nueve aperturas del ajuste. En ocho hubo acuerdo en el nombre candidato y se usó el máximo de los márgenes mínimos de esas ocho. Se conservaron las dos bienvenidas de desarrollo. Entre dos aperturas nuevas ajenas al vocabulario hubo una abstención y una asignación falsa, tanto con el margen como sin él. El filtro falló. Este lector no evalúa cierres.

## Verificación y próxima decisión

Los comandos de reproducción requieren la copia privada con sus insumos. El repositorio conserva el código y este informe agregado. Con el entorno cargado, la orden de auditoría es la siguiente.

~~~bash
python -B gitref/tools/slt_lsa_cli.py v27 guard
~~~

Se verifican sellos, archivos de entrenamiento, centros, variables de lectura y particiones. El paquete privado agrega recuentos independientes para el desarrollo y las intervenciones. La salida de cámara sigue deshabilitada. No se validaron preguntas, negaciones, traducción abierta ni desempeño con una persona nueva. La próxima prueba útil requiere apariciones nuevas de destinos conocidos y desconocidos en condiciones de visibilidad y ritmo comparables. Debe medir aciertos de ambas oraciones, cambios de destino en narración y abstenciones por separado.

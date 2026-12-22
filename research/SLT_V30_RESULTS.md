# V30 · Qué transfirió el lector a una producción nueva

**El ensayo de generalización y traducción de narraciones falló.** Se mantiene deshabilitada la salida para usuarios. Las cuatro aperturas anteriores se reprodujeron con V29-E. Los destinos no aparecieron en las nuevas guías, por lo que las tres abstenciones del especialista sólo aportan controles negativos.

## Procedencia y cierre

Se revisaron siete [videoguías del Museo del Cabildo](https://cabildonacional.cultura.gob.ar/noticia/cabildoabierto-el-programa-de-accesibilidad-del-museo-del-cabildo/). Cuatro contenían cambios de persona y quedaron excluidas. Tres tomas sumaban 350,817 segundos y 10.514 cuadros, una persona visible durante cada toma. Se conservaron una o dos imágenes negras de cola por toma. El filtro V14 estricto había descartado las siete. La revisión de las alertas de las tres admitidas mostró oclusiones y detecciones de manos. Es una excepción documentada de V30. Las 50 ediciones alternativas de Parques Nacionales repetían aperturas y quedaron fuera.

Las tres grabaciones son inéditas respecto del historial comprobable. No se identificaron archivos o cuadros activos reutilizados frente a las 25 trazas anteriores de parques, ni duplicación activa entre ellas. No se acredita independencia de sesiones, identidad entre videos ni ausencia en el preentrenamiento de terceros. Son narraciones expositivas preparadas de una misma producción. No se evaluó conversación espontánea.

El protocolo se registró en 28f77eb, el código y cierre en 01b3604 y las huellas de predicción en b0d25ba antes de puntuar. Las dos pasadas sobre una copia sin los textos nuevos dieron las mismas salidas. Cada video se procesó completo, sin audio, con la banda de texto oculta y sin tiempos de referencia. La generación por ventanas contiguas reinicia la memoria lingüística entre ventanas. No permite afirmar manejo de referentes de largo alcance.

## Métricas

Media aritmética por archivo. El error WER incluye sustituciones, borrados e inserciones y puede exceder el 100 %. F1 cuenta palabras de contenido con su multiplicidad dentro de la guía, sin exigir orden ni sentido. El cálculo de oraciones interiores exige coincidencia literal normalizada y orden, excluye primera y última y no usa los cambios de placa como límites de oración.

| Condición | WER | F1 de contenido |
|---|---:|---:|
| Video | 86,73 % | 3,36 % |
| Generador sin memoria visual | 93,75 % | 0,57 % |
| Entrada nula | 93,39 % | 0,00 % |
| Cuadro central | 88,09 % | 0,57 % |
| Indicadores de observación | 87,56 % | 2,98 % |
| Secuencia invertida | 87,56 % | 3,63 % |
| Secuencia mezclada | 223,21 % | 2,79 % |

Dos guías superaron al generador sin imagen por ambas métricas. Sólo una prefirió su referencia frente a las otras dos por ambas métricas. La ventaja media de F1 frente al generador sin imagen fue de 2,79 puntos, inferior a los cinco exigidos. El orden invertido superó al original por F1. Ninguna semilla aprobó. El diagnóstico visual temporal previo a la apertura obtuvo AUC por guía de 0,552, 0,681 y 0,470. Los contrastes con rotación tuvieron fracciones de empate o superación de 0,273, 0,100 y 0,696. No se infiere asociación temporal general.

De las 516 palabras de referencia, 140 caían fuera del vocabulario. Faltaban 123 de las 131 apariciones de contenido que sí podía emitir. Sólo dos de las 26 oraciones interiores podían reproducirse íntegramente. La salida acertó cero. La distancia total fue de 441 ediciones, con 329 sustituciones, 106 omisiones y seis inserciones. Hubo 150 de 158 apariciones de contenido sin coincidencia literal. El indicador no equivale a un conteo de alucinaciones semánticas. Se observó un año sin respaldo y cuatro negaciones en la guía sin negación de referencia. No se encontraron preguntas en las referencias.

## Diagnósticos posteriores a la apertura

Un localizador con apoyos de las otras dos grabaciones produjo máximos dentro de la placa esperada en cinco de 37 combinaciones de palabra compartida y grabación. Se corrigió el desempate que asignaba el primer instante incluso a una curva plana. Se preservó el intento original. En tres de los cinco casos, varios términos tenían perfiles idénticos. De los dos restantes, uno cambió de placa según el rastreo. En el otro, la negación ocupó el noveno lugar entre 153 candidatos y retrocedió al invertir localmente el movimiento. El máximo siguió dentro de la placa. No se acredita localización causal ni traducción de la negación.

Se entrenó otra pareja de lectores con las mismas fuentes históricas y segmentación BPE aprendida en esas fuentes, usando SentencePiece 0.2.3. El modelo de piezas obtuvo 92,65 % de WER, 3,31 % de F1 y cero oraciones interiores exactas. Las 516 palabras se pueden construir con las unidades disponibles, pero sólo se mantuvieron ocho coincidencias de contenido entre 182 apariciones emitidas. El generador sin imagen tuvo un WER menor, de 90,06 %. Se descarta también esta variante. El resultado de piezas corresponde a desarrollo sobre una reserva ya abierta.

## Reproducción y decisión

Se ejecutaron 694 pruebas de software. Una segunda implementación verificó 63 combinaciones de condición, modelo y video, más 18 cruzadas. La repetición desde las poses conservó pesos, resultados e indicadores del ensayo principal. Para V30 se requiere el paquete privado con datos y metadatos de V29, los archivos de supervisión histórica y los registros de las tres grabaciones. Se mantienen fuera de la rama las referencias privadas, salidas, pesos y poses. Los programas de ajuste y prueba se ejecutan desde la raíz privada con Python 3.12 y la ruta de herramientas del proyecto.

- Ajuste y selección mediante los módulos slt_lsa.v30_model, slt_lsa.v30_lex y slt_lsa.v30_dev.
- Cierre e inferencia con slt_lsa.v30_blind y puntuación con slt_lsa.v30_open, usando las huellas documentadas.
- Después de la apertura se ejecutan localize_v30, ablate_v30, pieces_v30 y decode_pieces_v30 como módulos de slt_lsa. El prefijo v30_ se reservó para el conjunto cerrado de archivos.

La condición de reanudación es obtener evidencia local que distinga palabras dentro de la misma frase. El próximo contraste debe variar la negación preservando el resto del contenido y variar la expresión preservando el sentido, con una reserva externa ajena a estas guías. No se debe inferir que la referencia de un subtítulo localiza una seña. Los tres videos quedan registrados como expuestos.

```
ce9f82ffae2a37d79e675b8a1e563fd1b63da075416de95f1a332c554c68f259  report.json
3260dcfd6b6f1044e14c348f4c4d6c5cad1f282aee8c632b38fdef296cf88a96  localize.json
57586ac61e327b348a7a37b95d752dbdf9ebdfb9da22ebfe0c39f6f5fd5ef5a3  ablate.json
4195181cb26939a2a12c0ea4ae3f56dda2b902443f263fef325db9e6128246d8  pieces_report.json
```

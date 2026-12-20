# SLT-LSA · ¿Ayudan las unidades visuales recurrentes a traducir?

**El modelo aún falla al traducir mensajes continuos.** En 120 clips nuevos, la variante con unidades obtuvo 2,65 % de F1 al excluir palabras frecuentes, frente a 2,14 % del control. Al asignar a cada referencia el resultado del otro clip del par, bajó a 0,97 %. Solo 20 clips tuvieron alguna coincidencia fuera de las palabras frecuentes. Ninguna de las 120 frases coincidió íntegramente y en ninguno de los 60 pares se generaron los dos términos que distinguían los mensajes.

El sistema permanece en modo experimental. Las salidas pueden cambiar una negación, una cantidad o un referente. El modo de cámara se abstiene de entregar traducciones por defecto.

## Qué se entrenó

El [protocolo](SLT_UNITS_PROTOCOL.md) y la [configuración](SLT_UNITS_CONFIGURATION.md) se registraron antes de puntuar el panel nuevo. Se verificaron 4.270 secuencias adicionales y se pasó de 2.474 a 6.744 clips de 50 grabaciones de TRAIN. Se excluyó una grabación de tres clips reservada para un contraste histórico. Los 6.744 ejemplos incluyen puntos de manos, rostro y cuerpo con movimiento. Hay características adicionales de recortes de video en 678 ejemplos. Los 6.066 restantes se entrenan con los puntos y su dinámica.

- `units5` tiene 1.596.897 parámetros en el modelo entrenado. Aprende 1.431 prototipos con palabras de subtítulos y compara ventanas en grabaciones distintas. La rama local de pose ve hasta 0,75 segundos. Las características de video transferidas pueden contener contexto más largo.
- `global5` usa los mismos datos, orden de lotes, semilla y generador. Desactiva a la vez las pérdidas locales y la conexión de los prototipos con el generador. El contraste mide el efecto combinado.
- Se entrenaron los dos modelos ampliados durante 24 épocas progresivas, nueve con los 6.744 ejemplos. Los dos pilotos usaron 2.474 clips durante 18 épocas. Se volvieron a evaluar tres modelos históricos. Las diferencias entre pilotos y modelos ampliados también reflejan cambios de vocabulario y exposición.
- El generador recibe las señales visuales y produce texto libre. Las referencias de desarrollo y prueba se incorporan al puntuar las hipótesis guardadas. Las palabras del subtítulo son etiquetas débiles. Se desconocen tanto los límites de cada seña como su correspondencia exacta con el español.

## Comparación sobre los mismos clips

Prueba comprende 119 referencias de varias palabras y una de una palabra. Los cinco videos fuente aportan 74, 32, 8, 4 y 2 clips. Cada par contiene clips vecinos por duración dentro de una grabación. La mediana de las diferencias es de 0,27 segundos. Se excluyeron los clips de paneles previos. Las grabaciones ya habían aportado otros clips a la investigación. Se comprobó la separación entre ajuste, desarrollo y prueba por claves, grabaciones y huellas de poses. Se desconoce la independencia por señante.

El F1 completo cuenta coincidencias de palabras con multiplicidad sin exigir orden. El F1 principal excluye las mismas 18 palabras presentes en al menos 10 % de los subtítulos de ajuste. Ambos se promedian por clip. El intercambio mantiene el mismo criterio de exclusión. El WER mide ediciones sobre todas las palabras y puede superar el 100 % por las inserciones. La negación y las cifras se controlan sobre el texto íntegro.

| Modelo | F1 completo | F1 principal | F1 al intercambiar | WER | Negaciones omitidas | Cifras con error |
|---|---:|---:|---:|---:|---:|---:|
| units5 | 10,74 % | 2,65 % | 0,97 % | 101,89 % | 18/21 | 13/13 |
| global5 | 10,61 % | 2,14 % | 1,93 % | 103,07 % | 19/21 | 13/13 |
| pilot5 | 8,90 % | 1,26 % | 1,43 % | 105,37 % | 17/21 | 13/13 |
| pilotglobal5 | 9,80 % | 2,40 % | 2,03 % | 103,48 % | 20/21 | 13/13 |
| plus3 | 10,24 % | 1,74 % | 1,30 % | 105,99 % | 18/21 | 13/13 |
| timed4 | 9,46 % | 2,28 % | 1,49 % | 103,07 % | 16/21 | 13/13 |
| plain4 | 9,63 % | 1,37 % | 1,24 % | 105,94 % | 16/21 | 13/13 |

Con el mismo peso para cada grabación, la diferencia de `units5` frente a `global5` fue de +1,40 puntos porcentuales y frente al intercambio de +4,16. Ambos contrastes favorecieron al modelo en cuatro de cinco grabaciones. Las fracciones bilaterales al enumerar cambios de signo por grabación fueron 0,3125 y 0,1875. La evidencia es limitada. Por pares, el F1 principal favoreció al video correcto en 15, al cruzado en 6 y empató en 39. La similitud de frases con MiniLM favoreció al correcto en 37, al cruzado en 22 y empató en 1. La similitud puede tolerar errores graves de sentido.

En los 98 clips de desarrollo reutilizados de siete grabaciones, el F1 principal fue de 2,20 % para `units5`, 1,40 % para `global5` y 2,29 % para `timed4`. El modelo principal superó al control en seis de siete grabaciones y al intercambio en cuatro de siete. Omitió 8 de 9 negaciones y falló en los 19 casos con cifras. Ninguno de los siete modelos produjo una frase exacta en los dos paneles.

## Qué ocurre al cambiar la señal visual

Se conservaron los pesos. En la intervención sin imágenes se quita la rama de video transferida y se mantienen la pose y el movimiento. El intercambio adicional de estas salidas es un análisis exploratorio posterior a la evaluación.

| Modelo y panel | Señal completa | Imagen fija | Tiempo invertido | Sin imágenes | Sin imágenes e intercambiado |
|---|---:|---:|---:|---:|---:|
| units5 · prueba | 2,65 % | 0,68 % | 2,16 % | 3,48 % | 2,00 % |
| units5 · desarrollo | 2,20 % | 1,05 % | 2,37 % | 1,82 % | 1,63 % |
| global5 · prueba | 2,14 % | 1,67 % | 2,50 % | 5,92 % | 3,03 % |
| global5 · desarrollo | 1,40 % | 0,86 % | 1,30 % | 1,63 % | 0,80 % |

Con señal vacía, el F1 principal de `units5` fue cero en ambos paneles. Al quitar las imágenes en prueba también subió el resultado de los intercambios. La variante con mayor puntuación exploratoria en prueba queda por debajo del modelo principal en desarrollo. No hay una ganancia estable atribuible a la rama de video ni fundamento para elegir otra variante a partir de TEST.

## Distinguir palabras propuestas y generarlas

Cuando se proporciona una palabra exclusiva de uno de los subtítulos para consultar los puntajes ya guardados, el modelo principal la asigna al clip correcto en 413 de 717 comparaciones (57,60 %). El control obtiene 411 de 717. La duración sola alcanza 54,53 %, la señal vacía 50 % y el tiempo invertido 58,16 %. Los empates cuentan medio punto. En desarrollo, el resultado normal es 55,91 % frente a 56,26 % con duración sola. Este contraste no acredita comprensión del orden temporal.

| Prueba con dos términos exclusivos | Prueba | Desarrollo |
|---|---:|---:|
| Asignación conjunta con ambos términos dados, units5 | 38/60 | 33/48 |
| Asignación conjunta con ambos términos dados, global5 | 34/60 | 33/48 |
| Ambos términos generados espontáneamente en su lado y ausentes del opuesto, units5 | 0/60 | 0/48 |

Un par de desarrollo carecía de dos términos elegibles. El generador de palabras completas podía expresar íntegramente 27 de las 120 referencias de prueba y 16 de las 98 de desarrollo. Cubría 1.645 de 1.954 palabras de prueba y 1.363 de 1.671 de desarrollo, contando repeticiones. Aun en las referencias representables, la coincidencia exacta fue cero.

### Ocultamiento de tramos

De 728 palabras candidatas de aparición única, el localizador eligió el primer cuarto del clip 221 veces, el segundo 159, el tercero 154 y el último 194. El generador emitió 21. Solo tres desaparecieron al quitar el tramo propuesto y sobrevivieron al quitar cualquiera de los otros tres. Dos de esas tres también pasaron al usar el mapa del otro clip. En desarrollo, de 570 consultas se emitieron 19 palabras y ninguna superó el control estricto. El ocultamiento comprueba sensibilidad de la salida. La validación del significado de cada tramo sigue pendiente de revisión por personas competentes en LSA.

## Auditoría y decisión

Las 1.526 hipótesis normales de siete modelos y 218 clips se reprodujeron una a una invirtiendo el orden de evaluación. Por separado, en 15 MP4 históricos con extracción desde píxeles hubo tres coincidencias exactas del modelo principal, las tres en una misma despedida de una palabra. La prueba de la interfaz de cámara se hizo con archivos MP4. Aún falta validación con webcam física.

Se mantiene la abstención predeterminada. El próximo contraste debería evaluar en desarrollo un vocabulario abierto y una fusión que aprenda cuándo confiar en las imágenes. Para decidir si sirve, importa que las dos traducciones libres conserven el cambio de significado, las cantidades y la negación en grabaciones nuevas. Se necesita además revisión lingüística independiente.

[Instrucciones de entrenamiento, inferencia y reproducción de métricas](../tools/slt_lsa/README.md#quinta-serie--unidades-visuales-recurrentes)

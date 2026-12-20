# SLT-LSA · ¿El modelo sabe dónde se expresó cada concepto?

**Resultado del 20 de diciembre de 2026.** Las dos variantes generaron cero frases exactas en 100 clips de prueba y en 98 clips de desarrollo. El único acierto estricto de localización en la prueba se obtiene también al señalar siempre el último tramo. Ningún intercambio de segmentos produjo el cambio correcto en ambas direcciones. **Se mantiene desactivada la salida automática de subtítulos.**

## Qué se entrenó

Se aplicó el [protocolo de localización](SLT_LOCALIZATION_PROTOCOL.md) a la misma selección de la tercera serie. Se entrenaron dos adaptadores nuevos de 1.133.771 parámetros cada uno, durante 32 épocas, semilla 201226. Usan 2.474 secuencias de 50 grabaciones de LSA-T. Hay 678 con puntos y recortes visuales, y 1.796 solo con puntos. El modelo integra cuerpo, rostro, manos y movimiento en 32 pasos, estima evidencia local de 458 términos y la incorpora por una conexión aprendida al generador de subpalabras en español. La versión con CTC favorece débilmente el orden del subtítulo en 2.394 ejemplos compatibles. La otra omite esa pérdida. Ambas generan desde la señal visual, sin el texto de referencia como entrada. No se transfirieron pesos internos de ChatGPT.

El verificador congelado de la [tercera serie](SLT_SEMANTIC_RESULTS.md) tiene otros pesos y comparte datos y parte de la arquitectura. Se guardan las generaciones y propuestas visuales antes de puntuarlas. En un diagnóstico separado se usa el prefijo real para medir el costo de predecir una palabra. La referencia procede del corpus, sin anotación lingüística independiente de los límites de la seña.

## Traducción libre

Los 100 clips de prueba son nuevos, de cinco grabaciones ya utilizadas en otros paneles de evaluación. Las 98 secuencias de desarrollo pertenecen a otras siete grabaciones. Todas las referencias contienen más de una palabra. No hay grabaciones compartidas entre los dos paneles ni con el entrenamiento. Esto no prueba independencia de señantes. El segundo panel corresponde a una [réplica exploratoria](SLT_LOCALIZATION_REPLICATION.md) definida al observar el sesgo en el primero. Se conservan ambos por separado.

| Panel | Adaptador | F1 real | F1 de otro clip | F1 inverso | WER | Negación omitida | Cifras incorrectas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prueba | Con CTC | 11,90 % | 12,18 % | 13,08 % | 100,16 % | 12/15 | 13/13 |
| Prueba | Sin CTC | 13,64 % | 13,52 % | 13,06 % | 102,98 % | 13/15 | 13/13 |
| Prueba | Verificador | 13,12 % | 12,16 % | 12,97 % | 100,99 % | 13/15 | 13/13 |
| Desarrollo | Con CTC | 13,78 % | 11,81 % | 11,39 % | 103,65 % | 7/9 | 19/19 |
| Desarrollo | Sin CTC | 12,70 % | 11,15 % | 12,35 % | 106,70 % | 6/9 | 19/19 |
| Desarrollo | Verificador | 12,98 % | 10,77 % | 11,83 % | 104,13 % | 8/9 | 18/19 |

F1 cuenta coincidencias de palabras con repeticiones, sin considerar el orden, y se promedia por clip. WER divide las ediciones totales por las palabras de referencia. Las inserciones pueden llevarla por encima del 100 %. Las comprobaciones de negación y cifras buscan marcadores y dígitos. La coincidencia exacta ignora puntuación y mayúsculas. Una paráfrasis válida podría no coincidir. Los errores de contenido, el escaso solapamiento léxico y los controles de intercambio impiden concluir que haya traducción fiable.

Con CTC, el F1 de prueba favoreció la asignación real en 24 pares, la intercambiada en 23 y empató en 3. Omitiendo las 16 palabras presentes en al menos el 10 % de las referencias de entrenamiento, el F1 se redujo a 1,88 % frente al 1,73 % de otro clip. En desarrollo fueron 2,43 % y 0,62 %. Es un diagnóstico adicional. La lista omite también un marcador de negación, por lo que los errores críticos se cuentan siempre sobre el texto íntegro. Con imagen fija, vacío y sin la rama transferida, el F1 de prueba con CTC fue 6,08 %, 0 % y 11,48 %, respectivamente.

## Qué pasa al ocultar un tramo

Se eligieron las palabras del vocabulario local que aparecen una sola vez en su referencia. En prueba hubo 495 consultas de 217 palabras diferentes en 97 clips. El verificador emitió solo 22 de ellas con el video completo. Para el análisis de especificidad quedaron 488 consultas en 90 clips con dos o más palabras elegibles. En desarrollo hubo 396 consultas en 96 clips, 12 emitidas y 385 evaluables para especificidad en 85 clips.

El acierto estricto exige que la palabra del texto libre original desaparezca solo al borrar el tramo predicho. La especificidad mide cuánto más sube el costo de la palabra al retirar ese tramo, descontando el efecto del mismo recorte en otras palabras del clip. La unidad es el nat por subpalabra, con prefijo correcto. Se promedian las consultas por clip, luego los clips por grabación y después las grabaciones. Las columnas de mapa ajeno usan la propuesta del otro video del par para la misma palabra y conservan las intervenciones del original.

| Panel | Mapa | Último tramo | Aciertos estrictos | Aciertos con mapa ajeno | Especificidad | Con mapa ajeno |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prueba | Con CTC | 474/495 | 1 | 1 | 0,0174 | 0,0115 |
| Prueba | Con CTC centrado | 149/495 | 0 | 0 | 0,0027 | −0,0986 |
| Prueba | Sin CTC | 134/495 | 0 | 1 | 0,1257 | 0,0408 |
| Prueba | Sin CTC centrado | 130/495 | 0 | 0 | 0,1048 | 0,0537 |
| Prueba | Siempre al final | 495/495 | 1 | 1 | 0 | 0 |
| Desarrollo | Con CTC | 360/396 | 0 | 0 | 0,0429 | 0,0156 |
| Desarrollo | Con CTC centrado | 118/396 | 1 | 1 | 0,0775 | 0,0511 |
| Desarrollo | Sin CTC | 87/396 | 0 | 0 | −0,0200 | −0,0935 |
| Desarrollo | Sin CTC centrado | 93/396 | 0 | 0 | 0,0312 | −0,0717 |
| Desarrollo | Siempre al final | 396/396 | 0 | 0 | 0 | 0 |

En la prueba, la diferencia bruta con CTC fue +0,2379 en promedio y positiva en las cinco grabaciones. Al descontar la pérdida simultánea de otras palabras quedó en +0,0174 y fue positiva en tres. En 88 de 97 clips se eligió el mismo tramo para todas las consultas. La caída general de información al borrar el final explica por qué el efecto bruto puede parecer prometedor.

El centrado resta la media de las 458 puntuaciones de cada tramo. Cambia la atribución, sin alterar la traducción. En desarrollo, la ventaja de la propuesta centrada con CTC frente a la ajena fue +0,0264 en promedio y positiva en cinco de siete grabaciones. La fracción bilateral de cambios de signo por grabación fue 0,625. Las pocas grabaciones y las consultas dependientes impiden convertir estos resultados en una garantía estadística.

## Sustituciones y entrada desde video

De los 50 pares de prueba, 43 cumplían los criterios para elegir dos marcadores. Los otros siete carecían de una alternativa en al menos un lado. El verificador emitió correctamente ambos marcadores originales en un solo par y el modelo con CTC en ninguno. Tras reemplazar el tramo por el del otro video, ambos lograron **0/43** cambios correctos en los dos sentidos. El control con la ventana opuesta obtuvo también 0/43. El escaso reconocimiento inicial limita la interpretación del ensayo. Las sustituciones son artificiales.

En otro control se reutilizó el seguimiento de 15 MP4 históricos obtenido directamente desde píxeles. Hubo una coincidencia exacta con CTC y dos sin CTC, todas en textos de una palabra. El verificador obtuvo dos. En una ejecución adicional del flujo de cámara sobre archivo, el modelo con CTC confundió una despedida con un saludo. No se probó una webcam física ni la segmentación libre de una conversación larga.

## Revisión y decisión

Las 594 generaciones originales se reprodujeron al invertir el orden del lote y procesar los clips individualmente. Se revisaron las huellas de poses, videos, pesos y archivos sellados, se reconstruyeron los mapas y se recalcularon los contrastes por palabra. Las [instrucciones](../tools/slt_lsa/README.md) permiten repetir la verificación. Los pesos y predicciones individuales se conservan en el paquete privado.

No se promueve ninguna variante a producción. La prioridad es comprobar si palabras de contenido pueden distinguirse en contextos comparables, con límites de señas y traducciones revisados por personas competentes en LSA. La mejora debe sostenerse frente a una posición fija y al mapa de otro video, y también aparecer en textos generados libremente.

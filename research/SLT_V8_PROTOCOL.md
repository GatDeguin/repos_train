# SLT-LSA V8 · Protocolo anterior al entrenamiento

El objetivo es conservar en el español generado los cambios de significado que se observan entre dos mensajes de LSA continua. Esta etapa es exclusivamente automática. Ninguna referencia, categoría, clave de video ni frase candidata se suministra al traductor al predecir. No se utiliza una evaluación humana.

## Entrenamiento

Se reservan para entrenamiento las 6.744 secuencias de pose del manifiesto de V5. Huella de las claves ordenadas y concatenadas `2c780ed9295bd8324668d45ad0aa0ede2994fb82e2ee3c4411536944c25dca01`. Se conservan los 360 clips con RGB del reajuste de V6 y V7. El resto usa las trayectorias derivadas de los videos, con la rama de píxeles ausente. El ajuste no usa las poses de desarrollo o prueba. V8 parte de los tres V6-B con interrogación ajustada, con las semillas 61201, 61202 y 61203.

1. Reconstruir ventanas enmascaradas y predecir movimiento futuro sin texto en TRAIN. El preentrenamiento visual y el inventario de prototipos se comparten entre semillas.
2. Descubrir prototipos de movimientos recurrentes entre grabaciones mediante agrupamiento de ventanas. Aprender su asociación con términos a partir de los subtítulos de entrenamiento. Un prototipo no se considera por sí solo una seña.
3. Aprender representaciones de acciones, participantes, objetos, cantidades, referentes, negación e interrogación, a partir de dependencias del español.
4. Aprender una correspondencia débil entre ventanas del video y conceptos mediante supervisión por secuencia. No se dispone de marcas temporales de referencia de señas individuales.
5. Reponderar la distribución del decodificador con soporte visual aprendido y penalizar contenido ausente. Entrenar contra emparejamientos incorrectos. Evitar palabras o signos insertados por reglas.
6. Contrastar automáticamente el significado de ambas traducciones con sus dos referencias y con la asignación invertida. Esta última intervención es una evaluación, no una fuente de etiquetas para optimizar pesos.

Se compararán el modelo completo V y el control Z entrenado con el mismo conjunto y presupuesto de ajuste, sin las ramas adicionales de V. Se fijan seis épocas de supervisión y se usa la última. También se intervendrá sobre las vías del modelo ya entrenado en la comparación principal, informando dependencias entre componentes. Se reportará la media de tres semillas sin elegir la mejor.

## Paneles

Se mantienen las hipótesis históricas V6-B original (B), V6-B con signos (P) y V7 conjunta (T). La comparación principal corresponde a los 78 clips y 39 pares de prueba filtrados de V7. Se informan por separado 92 de desarrollo, 184 adicionales de desarrollo y 26 adicionales de prueba, con el mismo filtro. Se preservan los grupos sin filtrar y 16 repeticiones con seguimiento recalculado desde los píxeles. No se suman las vistas repetidas para estimar el tamaño de la muestra.

Una reserva prospectiva de 64 clips distintos de los paneles anteriores se fija con la huella de claves `9a6bf1e21950d61d38028fb8ec43633d333ea7ce1c8b017ab179b06b79b6bedb`. Son 32 pares de la partición oficial de prueba. Se excluyen repeticiones del texto, coincidencias de ocho palabras y el tramo retransmitido identificado en V7. Se exige una diferencia de contenido por lado y se empareja por emisión y duración. Esta reserva sólo contrasta afirmaciones. Las emisiones ya aportaron otros clips a la investigación. No se certifica independencia por señante.

Una prueba secundaria vuelve a combinar clips filtrados dentro de la misma partición y grabación, sin duplicar clips en esa prueba. Busca un tema común y un cambio de acción, participante, cantidad, negación o pregunta. Se evalúa por separado. Los videos naturales no forman pares mínimos controlados.

## Decisión

Se conservan F1 de contenido, WER, marcas, núcleo negado, tipo y tema interrogativos y contraste estricto de V7. Para un acierto semántico de V8 se exige preservar relaciones, lemas y rasgos críticos de los dos lados y que cada salida se ajuste mejor al subtítulo propio que al opuesto. Las hipótesis vacías o sin evidencia cuentan como fallos. Se informa la cobertura del análisis automático, incluidos los pares que no puede calificar positivamente.

Se guardan los textos antes de puntuarlos. Se compara el video real con entrada vacía, video opuesto, intercambio ajustado a la duración del destino e inversión de intervalos de 250 ms. La prueba de asignación de subtítulos por probabilidad condicional se realiza después del sellado. Se informa separada de la generación libre, con referencias fijas, control de longitud y empates. Se controlará la sensibilidad a la grabación dominante. Una mejora de clasificación o de forma no demuestra traducción.

Se exige que V supere a P, B y T en contenido y en pares semánticos, sin empeorar el WER, en la prueba principal y la reserva prospectiva, con ventaja frente al intercambio y sin contradicciones graves de polaridad o cantidades en los aciertos. No se habilitará el uso operativo ante resultados insuficientes. No se iniciará evaluación humana en esta etapa.

Los pares secundarios se fijan antes del entrenamiento. En desarrollo son 19 pares de cuatro emisiones (huella de los índices y la categoría `2757231c1c3fe3df1f699bbc5fee29a5c2c26542cd4cac2003bd37e7207e0ec1`). En prueba son cinco de una sola emisión (`f59f2cee7d106af059079dab3c747857d46cb7abedce9f2ea2d8bbc2c0e8ec86`). Se excluyeron los emparejamientos originales.

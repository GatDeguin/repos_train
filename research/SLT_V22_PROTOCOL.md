# V22 · De la estabilidad del movimiento a la traducción

Sólo TRAIN de V21. Una persona visible por toma según los filtros archivados.
La identidad entre tomas no se da por comprobada. DEV, TEST y evaluación humana
quedan fuera. Se conservan los cinco pliegues, separados por grupo y emisión.

## Orden de ejecución

1. Fijar los paneles antes de entrenar. Mantener los 94 pares de negación y 49
   de pregunta, medir los límites del vocabulario por pliegue y congelar por
   separado 24 contrastes exploratorios y cuatro controles de equivalencia.
   El panel exploratorio fue construido con los subtítulos. No valida causalidad.
2. Cruzar dos lecturas de cada una de 122 tomas de los 44 grupos. Una usa
   seguimiento en video nativo antes del muestreo. Las 50 incorporaciones
   se eligieron por grupo y largo, diez por pliegue, sin texto. Usar ventanas de
   24 muestras a 16 Hz cada cuatro muestras y la última. Buscar en todos los
   inicios posibles de la segunda lectura de la misma toma por distancia
   cuadrática, desempate por primer índice. Sin reloj, texto ni contexto
   exterior en el descriptor. Ajustar escalas con archivo del ajuste y pesos
   no negativos de bloques con las parejas de ajuste sin alerta. Una advertencia
   previa cuenta como fallo en todos los métodos. Incluir perturbación secundaria
   de velocidad con extremos fijos en la consulta, desplazamiento sinusoidal de
   dos muestras y vecino más cercano. Mantener intacta la galería.
3. Métrica principal de inicio exacto, promedio por toma y luego por grupo.
   Medir también tolerancia de una muestra. Intervalos descriptivos por remuestreo
   pareado de grupos. Exigir ventaja con límite inferior de 95 % sobre medidas
   estables V17 a igual reloj, ventaja puntual sobre postura, energía, máscaras
   e inversión, y diez puntos sobre mezcla. Comparar también con bloques
   iguales. Atribuir ventaja al aprendizaje de pesos sólo con límite inferior
   positivo en esta última comparación. Estas pruebas miden sincronía de dos
   lecturas del mismo video. No miden equivalencia entre enunciados.
4. Si pasa la prueba visual, congelar representación. Entrenar dos generadores
   del mismo tamaño oculto, doce épocas, semilla 2203, mismas secuencias,
   proyección aleatoria fija de 160 dimensiones. Comparar palabras y subpalabras
   con soporte de bytes. Los vocabularios y topes de longitud salen sólo del
   ajuste. Guardar por pliegue el español libre real y los controles antes
   de puntuar. Reutilizar la referencia de duración de V21. Inversión adicional
   como diagnóstico. Sólo después suministrar la bolsa de tokens de referencia
   en una prueba asistida aislada. No usarla para elegir o desplegar.
5. Aplicar el freno V21 sin relajar denominadores. Sobre frases nuevas, en al
   menos cuatro pliegues exigir cobertura completa, WER menor que duración y
   F1 de contenido superior a duración, mezcla, blanco, estático y rotación
   dentro de emisión. Además, ninguna salida vacía y por lo menos un par
   bilateral por eje histórico. Comparar con V21 en idénticas tomas. Si falla,
   detener el reajuste y conservar los fallos. Ninguna rama se publica para uso
   en vivo. El protocolo no asigna una probabilidad de comprensión lingüística.

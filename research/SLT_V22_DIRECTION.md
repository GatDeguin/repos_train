# V22 · Diagnóstico posterior de dirección

Los dos generadores originales fallaron el filtro y la predicción léxica no
mejoró con la geometría aprendida. Mantener ese dictamen. Explorar una sola
hipótesis adicional con las mismas tomas ya expuestas de TRAIN. ¿Se puede
puntuar qué lado de un par lleva la marca de negación o pregunta del subtítulo,
antes de exigir su traducción y el vínculo con su tema?

- Usar los 94 pares negativos y 49 interrogativos históricos. Mismo pliegue y
  misma emisión dentro del par. No son pares mínimos anotados en LSA.
- Una regresión de diferencias por eje con regularización unitaria. El kernel
  gaussiano de la toma combina media, dispersión, extremos y cambio entre
  inicio y final de las ventanas de cabeza y rostro, medidas estables V17,
  brazos y manos. Normalizar con las tomas del ajuste. La puntuación de cada
  video se calcula sola, sin referencia ni otra toma en inferencia.
- Reservar el pliegue completo. Comparar por separado con la misma regresión
  sobre duración, postura sin orden, máscaras, energía, sólo cara y cabeza,
  y mezcla de cuadros previa a extraer rasgos. Evaluar también inversión
  temporal sin reentrenar. Sellar puntajes antes del recuento.
- Métrica primaria por eje, preferencia correcta con medio punto para empates,
  primero por grupo y luego media de grupos. Informar además recuento bruto.
  Exigir límite inferior positivo con 10.000 remuestras pareadas de grupos,
  semilla 2233, frente a azar y cada control de duración, postura, máscaras,
  energía y mezcla para recomendar un estudio de localización. No cambiar
  el criterio por eje. No habilita inferencia de texto, atribución ni despliegue.

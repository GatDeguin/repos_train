# SLT-LSA V24 · Del gesto al número escrito

**Resultado del 22 de diciembre de 2026.** El lector de manos aportó la cantidad esperada al generador en tres de cuatro tomas reales en ambas extracciones. Con la conexión filtrada, dos de esas cuatro tomas conservaron el valor una sola vez y sin otras cifras en ambas extracciones. Ninguna conservó la relación esperada. El sistema sigue sin traducir fielmente estas oraciones. Subtitulado automático y validación con personas desactivados.

## Qué se probó

Se buscó «cuatro» frente a «seis» en series de códigos de reciclaje y de horas de sol. En la segunda serie el modelo localizó los dos valores dentro de intervalos tentativos. En la primera se abstuvo para cuatro y acertó seis. También cambia la sigla o el cultivo. No son pares mínimos. Los textos eran conocidos al elegir los ejemplos. Las posiciones de referencia fueron propuestas por inspección visual asistida por subtítulos antes de la inferencia. No constituyen anotaciones lingüísticas verificadas.

Todo el material es de TRAIN. Se apartaron ambas emisiones completas de los ajustes, incluido el vocabulario. Se usaron 41 tomas en el lector, nueve positivas de ocho grupos y 32 de fondo, y 478 en el generador libre de V23 reajustado. El panel de 69 tomas contiene las cuatro primarias, 64 sin mención literal de los valores y una con varios números excluida del recuento binario. Trece tienen una segunda extracción de poses del mismo MP4. Los modelos reciben posiciones y máscaras, sin el texto, el tiempo anotado, el compañero del par ni los píxeles con rótulos. Los rótulos podrían afectar el seguimiento.

La admisión exige una sola persona visible por toma según control visual, continuidad y metadatos. No se identifica a las personas entre grabaciones. El conjunto está expuesto y se reutiliza en los análisis posteriores. Dos emisiones no permiten estimar la generalización. No se usaron DEV ni TEST.

## Lectura de poses

| Representación | Aciertos sobre 4, archivo | Segunda extracción | Alarmas en 64 controles de archivo |
|---|---:|---:|---:|
| V17 adaptada | 3 | 3 | 2 |
| V23 adaptada | 2 | 3 | 1 |
| M, manos | 3 | 3 | 4 |
| C, manos y contexto | 3 | 3 | 2 |
| Máximo de posturas congeladas de M, posterior | 3 | 3 | 12 |
| Mediana móvil de cinco posturas, posterior | 3 | 3 | 2 |

Las dos primeras filas son representaciones reajustadas a esta tarea local. No equivalen a medir sus traductores originales. M y C recuperaron los nueve positivos de ajuste. Ambos acertaron un par de dos según el [protocolo](SLT_V24_PROTOCOL.md). La elección forzada entre dos clases daría cuatro de cuatro, pero en la toma rechazada el máximo no alcanza el umbral y cae fuera del intervalo tentativo. Con elección forzada, la duración dio uno y la postura global dio tres de cuatro en ambas lecturas. No se demostró superioridad frente a V17.

En los ocho reajustes que retiraron por turno un grupo con ejemplos positivos se conservaron los tres aciertos y el rechazo. También persistió una alarma en ambos lectores. La mediana de cinco posturas añadió una confusión con el cinco de la propia serie. Los subtítulos pueden omitir información visual, por lo que las alarmas se definen frente al texto.

## ¿Hace falta el movimiento?

La inversión de M conserva los máximos por construcción. Al mezclar localmente en bloques de nueve muestras se conservaron tres aciertos en las diez permutaciones. Al mezclar la toma completa quedaron 1,5 en promedio. Congelar sólo la postura del centro de la toma da cero, pero recorrer las posturas congeladas de una en una reproduce los tres aciertos. La persistencia local parece reducir alarmas. No se ha identificado una dirección de movimiento necesaria para expresar el valor.

Ocultar nueve muestras redujo el margen más que el control, pero las tres respuestas se recuperaron cerca. En un acierto el propio control coincidía con la ventana tentativa. La [extensión posterior](SLT_V24_FOLLOWUP.md) agrupó los centros positivos y buscó un control externo. Ocultar los dedos en el grupo dominante suprimió dos de las tres respuestas del lector en ambas extracciones. En una quedaron activaciones secundarias. Reemplazar por interpolación sólo eliminó una lectura con control estable. También se suprimieron alarmas al intervenir sus tramos. Estas pruebas de sensibilidad modifican la entrada del modelo y no crean nuevas frases en LSA.

## Conexión al español

Tras el fallo de la generación inicial se aprendió una [corrección al vocabulario completo](SLT_V24_TRANSFER.md) usando activaciones del lector y residuos de presencia de palabras en las 41 tomas. No se forzó la copia del número. El [filtro posterior](SLT_V24_STABILITY.md) conservó asociaciones positivas respaldadas por al menos tres grupos con activación y de signo consistente al retirar cada grupo. Se reutilizaron estos mismos ejemplos para aprender el lector. Una falsa activación de ajuste puede contribuir a retener una asociación temática.

| Resultado | Generador solo | Conexión inicial | Con filtro |
|---|---:|---:|---:|
| Mención esperada sin su rival en ambas extracciones | 0/4 | 3/4 | 3/4 |
| Una sola mención, sin otras cantidades en ambas | 0/4 | 0/4 | 2/4 |
| Cantidad seguida de horas, archivo | 0/2 | 0/2 | 0/2 |
| Símbolo seguido del valor, archivo | 0/2 | 0/2 | 0/2 |
| Alarmas textuales de cuatro o seis, archivo | 0/64 | 1/64 | 0/64 |
| Oraciones exactas, archivo | 0/69 | 0/69 | 0/69 |
| Ediciones sobre 682 palabras | 850 | 849 | 849 |
| F1 medio de contenido | 5,66 % | 6,22 % | 6,02 % |

La primera fila admite repeticiones y otras cifras. La regla más estricta contó cifras enteras y cardinales pequeños, con un recuento independiente ampliado hasta veinte. Sobre cuatro casos, la conexión filtrada dio tres cantidades únicas en la primera ruta y dos en la segunda. Persistió la repetición de un seis. Respecto de la conexión inicial, el filtro redujo de 29 a 14 las ediciones del resto del texto frente a la base de archivo, pero aumentó de 47 a 48 las ediciones totales frente a las 26 palabras de referencia principales. La WER de 124,49 % sobre 69 sigue siendo muy alta. La mayor parte del vocabulario específico del tema quedó fuera del generador. Ambas palabras numéricas estaban disponibles. No hay evidencia de mejora global de traducción.

## Qué explica la aparición del número

La permutación de los canales hizo caer a cero las menciones correctas de ambas conexiones. La entrada vacía tampoco produjo esos valores. En las tres tomas positivas, al enmascarar el tramo extendido en las dos ramas desapareció la cantidad del español. Al enmascarar el control, el filtro mantuvo dos menciones en archivo y tres en la segunda extracción.

El [análisis por rama](SLT_V24_PATHS.md) conservó el resto de las entradas y cambió por separado lo que recibió el lector o el generador. En ambas extracciones, sólo en una toma filtrada bastó alterar el lector para perder la mención mientras se mantenía al alterar únicamente el generador y en todos los controles. Corresponde a seis en la huerta. Ese caso también admite una explicación por postura congelada y repite la cantidad en una ruta. Con la conexión inicial se cumplió en dos tomas, pero una alarma también pasó el mismo control en la única ruta disponible. El efecto sobre una palabra se puede medir. Su interpretación lingüística sigue abierta.

## Rectificación de V23 y siguiente prueba

Una de las tres reservas de V23 había pasado el control visual con un valor de metadatos sustituido por cero. El registro original tiene valor dos. Se la vetó por precaución. No formaba parte del ajuste. Los 568 registros de base y los 26 breves pasan el control de metadatos. Sobre la reserva corregida hay 0/2 exactas, 55 ediciones sobre 51 palabras y F1 de contenido de 2,78 %. Se conserva el resultado histórico de tres. De otras 199 fichas en las emisiones pendientes, se examinaron 177 videos y sólo dos tomas superaron ambos filtros. Son vecinas de una toma expuesta y no aportan confirmación independiente.

La siguiente evaluación debe mantener fijo el referente, variar el valor, cambiar la expresión sin alterar el significado y exigir cantidad, unidad y relación correctas sin repeticiones en otra grabación. Añadir controles del mismo tema y entrenar la asociación entre cantidad y unidad sin usar etiquetas de las dos emisiones evaluadas. Si no existe ese material, conservar la abstención. Este ensayo no acredita preguntas, negaciones, operación en vivo ni identidad compartida entre tomas.

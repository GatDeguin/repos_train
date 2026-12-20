# SLT-LSA · Localización temporal e intervención

## Hipótesis y comparación

Se investiga si una red puede atribuir una palabra a una parte de la secuencia visual de modo que otra red, al perder esa parte, pierda evidencia específicamente de esa palabra. La localización propuesta no se toma como una anotación lingüística. No se dispone de límites temporales verificados por señantes de LSA.

Se mantienen las 2.474 secuencias de ajuste anteriores, las 50 grabaciones, las 678 entradas con video y los 1.796 ejemplos de puntos. Se entrenan desde cero dos traductores con semilla 201226 durante 32 épocas. Ambos usan la misma tokenización y una conexión aprendida entre evidencia léxica local y generación libre. El principal incorpora CTC con peso 0,2 para dar una preferencia débil al orden de las palabras del subtítulo. El control omite esa pérdida. Las 458 palabras tienen al menos tres caracteres y aparecen en entre 8 y el 10 % de los ejemplos TRAIN. La secuencia CTC ignora los términos fuera del conjunto y los casos vacíos o demasiado largos. La generación conserva el vocabulario completo de subpalabras.

El verificador es plus3, entrenado anteriormente, con sus pesos congelados y otro objetivo. Comparte el corpus, los codificadores de entrada y parte de la arquitectura. Se trata de independencia respecto del ajuste actual, no de una certificación externa. El orden en español puede ser incompatible con la expresión en LSA.

## Panel reservado

Se excluyen los paneles históricos, los ejemplos de Agua inspeccionados previamente y los 100 clips de la tercera serie. El nuevo panel tiene 100 clips de las mismas cinco grabaciones TEST ajenas al ajuste. Se seleccionan 32, 26, 22, 16 y 4 clips, respectivamente según la disponibilidad restante, por orden de hash sin buscar palabras concretas. La lista ordenada por grabación y duración da la huella SHA-256 `aeaf6068ecce6a9b4a402600d54a3428c261c342a8e977f6f689c17b825c8e78`. Se unen resultados por clave y se guardan las hipótesis antes de puntuarlas. Se informan los aciertos completos, F1 de palabras, WER, negaciones y cifras junto con controles de intercambio por duración dentro de la grabación, inversión, señal vacía, imagen fija y eliminación de la rama transferida.

## Intervención principal

Se calcula para cada palabra el segmento con mayor puntuación local respecto del blanco, sin consultar el texto. Los cuatro intervalos no se superponen y tienen el mismo número de pasos dentro de un clip, en múltiplos de cuatro para sincronizar pose y RGB. Puede quedar una fracción sin intervenir. Se anulan puntos, máscaras, postura, desplazamientos del corte y recortes RGB del intervalo. Se vuelve a ejecutar el codificador temporal antes de pedir una traducción.

Las consultas se definen por palabras del conjunto de 458 que aparezcan exactamente una vez en la referencia. El diagnóstico con prefijo utiliza el costo medio por subpalabra de esa palabra en plus3, dado el prefijo real. Una diferencia positiva indica mayor costo al ocultar el tramo propuesto que al ocultar cualquiera de los otros tres en promedio. La medida principal de especificidad resta el efecto de la misma intervención sobre las demás palabras elegibles del clip. Se excluyen de esta medida los clips con menos de dos palabras elegibles. Se promedian primero las palabras dentro de cada clip, luego los clips por grabación y finalmente las grabaciones con el mismo peso. Se informan también los resultados del control entrenado sin CTC. Los conteos de palabras dependientes dentro de un clip no equivalen a observaciones independientes.

El control en generación libre exige que el verificador emita la palabra en la salida original, la omita al ocultar el tramo propuesto y la conserve al ocultar cada uno de los otros tres. Se cuenta también cuántas veces se localiza así un tramo distinto. Este criterio no comprueba el significado de la oración completa.

## Diagnóstico de sustitución

Se agrupan clips de duración contigua por grabación. Para cada lado se elige entre las palabras elegibles de al menos cuatro caracteres ausentes del otro lado la de menor frecuencia de entrenamiento, desempatando alfabéticamente. Se omiten pares sin alternativa en ambos lados. Se reemplaza la ventana seleccionada por la del donante, con remuestreo al largo del receptor. El control usa la ventana opuesta del donante. La condición estricta en texto libre exige ambos marcadores originales correctos y el cambio en las dos direcciones tras el intercambio sin conservar el marcador opuesto. Los empalmes son intervenciones artificiales y no constituyen grabaciones naturales de LSA. Ningún diagnóstico aislado habilita subtítulos en producción.

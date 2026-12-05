# Reproducir la evaluación congelada T52

El directorio de entrada pertenece al propietario y debe contener los ZIP identificados en `EXPECTED` de `evaluar_T52.py`. Se leen por nombre y se verifican por SHA-256. El evaluador extrae temporalmente tres módulos específicos del ZIP T102 de confianza. Los videos y los pesos T52 se mantienen en privado.

En un entorno aislado se necesitan NumPy, SciPy y sacrebleu==2.5.1. Para BERTScore se usaron bert-score==0.3.13, transformers==4.46.3, torch==2.5.1+cpu y los archivos oficiales del modelo que se identifica en `bert_T52.py`. Los scripts y los tres protocolos deben estar en un mismo directorio. Se fija un hilo BLAS para inferencia T52.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
SLT_PRIVATE_BERT_INPUT="$PRIVADO/historia_bert.private.json" python evaluar_T52.py "$ZIPS" medido_T52.json
python evaluar_educar_T52.py "$ZIPS" "$GEOMETRIA_PRIVADA" "$UNIDADES_PRIVADAS" 11bdb30bc3dbc2fe36f9ee3e0d26dfdc6fd0062dd5a040b0c8e05f0c66c61328 "$PRIVADO" medido_educar_T52.json
python evaluar_T52_T122.py "$ZIPS" "$RESERVA_T122_PRIVADA" "$PRIVADO/t122" medido_T52_T122.json
python bert_T52.py "$MBERT" medido_BERT_T52.json "$PRIVADO/educar_bert_input.private.json" "$PRIVADO/historia_bert.private.json"
python bert_T52.py "$MBERT" medido_BERT_T52_T122.json "$PRIVADO/t122/t122_bert_input.private.json"
```

Cada ejecución que guarda texto privado requiere una salida nueva y exclusiva. El entorno de medición publica por separado la latencia del decodificador sobre secuencias preparadas y el tiempo total incluyendo adquisiciones. El puntaje de BERTScore se promedia por clip y se informa como fracción, BLEU y chrF++ en escala de 0 a 100 y WER/CER como proporciones en los JSON. El denominador WER cuenta palabras separadas por espacios tras normalización NFC y conversión a minúsculas, conservando puntuación. La identidad de las personas que señan es desconocida.

El panel DEV se reconstruye con `t122_pair_first_transfer.choose` del commit c2d78f5c9d9a22e100259b181d433558008c63a3 de GatDeguin/repos_train sobre el catálogo privado, filtrando TRAIN y DEV antes de resolver insumos. Su JSON privado contiene una lista de tres elementos con claves `group` y `pairs`. Cada par conserva las dos filas en el orden original de `RESERVED`, con id, split, video_ref, text y pose_url. El script verifica la huella del orden antes de adquirir las poses. La referencia externa de Educ.ar contiene la lista congelada de 29 unidades con id, start, end y text, y los tiempos se expresan en segundos absolutos del video. El archivo temporal de geometría contiene las matrices xy y mask y el reloj t. Para la reconstrucción exacta de la selección y el recorte se requieren los otros scripts de esta entrega.

Los agregados de marcadores de número y polaridad son indicadores de superficie. La omisión de un valor se computa por aparición en una unidad, después de equiparar cardinales simples de cero o dos a noventa y nueve, dentro de las limitaciones del detector. Las formas complejas y el alcance sintáctico requieren adjudicación. La comparación de lecturas en español entre hipótesis y referencias no valida directamente los límites ni los hechos en la LSA del original. La rúbrica de adjudicación de hechos independientes se registra por separado.

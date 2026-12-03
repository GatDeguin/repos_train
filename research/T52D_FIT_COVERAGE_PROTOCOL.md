# T52D: recibos de las612 fuentes FIT pendientes

Estado: preparado para revisión, sin publicación ni ejecución externa. Esta
extensión es independiente del entrenamiento T52. Base de código:
`f6ac4f77c818da69fb68bcd699393ca5be1e84cb`; rama propuesta
`lsat-t52d-fit-coverage`. No cambia T50D, T52, main, V6.2 ni dependencias de
producción.

## Denominador fijo y exclusiones

Se copia sin cambios el manifiesto ya fijado
`NEXT_FIT_612_METADATA_MANIFEST.json`, SHA256
`498fa20d562e224e24e9449dfc0e029d13914428e1e7e6b74e202e113cd957fb`.
Contiene612 IDs TRAIN de43 grabaciones, con423.585 frames según catálogo.

Antes de cualquier request se verifican los bytes del manifiesto, catálogo,
configuración y selección T51. Se comparan todos los campos de identidad,
split, ruta, frames y reloj contra el catálogo versionado, SHA256
`7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc`.
Las612 fuentes no se solapan con los4.150 FIT ni144 CAL T51. Se excluyen además
todas las fuentes de las seis grabaciones CAL históricas. No se descargan
anotaciones CSV, captions, fuentes DEV/TEST ni los datos del entrenamiento activo.
El catálogo local contiene metadata de todos los splits; su lectura se declara.

Se preservan todos los estratos:510 clips mayores de20s,96 entre1,3–20s y seis
menores de1,3s. No se filtra por duración, manos visibles, calidad o resultados.
Las grabaciones ya fueron expuestas en el proyecto; no son una reserva ciega ni
nuevos señantes. El historial anterior es incompleto y no hay IDs de señante
verificados.

## Tamaño: lo medido y lo proyectado

Los233 recibos reales T50D, SHA256
`3225ead5736e15031751f1fc024f4baa498dad4918cc5cd919ecf40157242825`, cumplen
exactamente `bytes = 14.213 + 8.688 × frames`, con residual cero. Esas fuentes
proceden de tres grabaciones; la fórmula no es un tamaño observado de los612
archivos nuevos. El catálogo no proporciona Content-Length.

Al aplicar esa relación a la metadata fijada:

| Magnitud | Resultado |
|---|---:|
| Total de frames de catálogo |423.585|
| Mayor fuente |2.695 frames,89,833s|
| Mediana de duración |23,807s|
| Percentil99 de duración |56,006s|
| Total de bytes proyectado |3.688.804.836 bytes,3,435 GiB|
| Mayor fuente proyectada |23.428.373 bytes,22,343 MiB|
| Techo por fuente |33.554.432 bytes,32 MiB|

El techo32 MiB tiene43,22% de margen sobre el máximo proyectado. No se fuerza
que los nuevos bytes obedezcan la fórmula: el decoder real comprueba estructura,
frames y FPS. Los tamaños efectivos y sus SHA se registran cuando se reciban.
El análisis reproducible de metadata se conserva en
`research/t52d_bounds_analysis.json`; no abrió arrays ni fuentes nuevas.

## Presupuesto de recursos

Dos workers comparten el PacedDownloader ya probado de T41/T50D. Su límite es
dos **inicios de intento de descarga de fuente** por segundo, con cuatro intentos
como máximo, timeout de socket45s y ventana180s por fuente. Los redirects que
gestiona urllib no representan nuevos intentos en ese contador. Se respeta el
cooldown compartido y Retry-After del proveedor.

Un wrapper del opener fija un techo compartido de **8.000.000.000 bytes para las
lecturas de cuerpos finales de fuente que atraviesan ese wrapper**. Cada lectura
reserva como máximo1 MiB antes de pedir bytes. Al terminar, libera la reserva
no usada; un éxito consume exactamente sus bytes devueltos. En un read que falla
se conserva su reserva, porque el transporte puede haber consumido una parte
desconocida internamente. Esa reserva se informa por separado. No se reservan
32 MiB por cada éxito:612 éxitos con el tamaño proyectado consumen unos3,69 GB,
no20,5 GB.

Este contador incluye reads parciales de intentos fallidos y reservas
conservadoras, pero **no es una cota de tráfico total de red**. No mide cabeceras,
TLS, buffers internos ni cuerpos de redirect/error que urllib pueda gestionar
fuera del wrapper. El resumen publica bytes devueltos, reservas de reads fallidos,
cargo y saldo; los recibos exitosos no sustituyen esa contabilidad de transporte.

El proceso Linux tiene RLIMIT_AS de2 GiB, con OMP/MKL/OpenBLAS fijados a un hilo.
Es un límite de espacio virtual, no una medición de RSS. Para dos fuentes máximas,
el backing retenido de las arrays finales se estima en59.958.376 bytes a partir
del código; todavía deben añadirse raw, parser, temporales, copias y runtime.
El margen no se presenta como RSS garantizado: se registra el máximo real y un
fallo de asignación queda explícito. La prueba local verificó que el kernel
acepta el límite en un subproceso efímero, sin adquirir datos.

Cada archivo transitorio se borra en `finally` al terminar su diagnóstico. No se
acumulan3,69 GB en disco; como máximo hay dos fuentes activas, cada una dentro
del techo32 MiB. Las arrays se liberan al terminar cada tarea y nunca se guardan
como NPZ. Un fallo de limpieza se registra y evita declarar esa fuente validada.
El directorio privado completo se elimina antes del resumen final.

La ventana para iniciar tareas es1.200s. Las tareas ya activas pueden usar su
ventana restante180s, más decode y limpieza. El workflow estándar público
ubuntu-24.04/Python3.13 tiene timeout30min; no solicita hardware de pago. Solo se
instalan `numpy==2.3.5` y `pose-format==0.15.0`, igual que T50D. No hay entrenamiento
ni inferencia. El mínimo teórico por pacing es aproximadamente305,5s; no es una
promesa de duración. Cooldowns, ancho de banda y fuentes largas pueden impedir
completar el denominador dentro del presupuesto.

## Recibos y estado final

Se usa el decoder real `lsat_pose_bridge.decode`, con su SHA y los helpers
verificados antes del primer request. Se validan75 puntos de cuerpo/manos y468
de cara, formas, dtypes, finitud, confianza, máscaras, ceros fuera de máscara,
dimensiones, FPS y número de frames. La ausencia de manos es diagnóstico, nunca
un rechazo de calidad. No se inventan observaciones cero ante una descarga fallida:
frames/FPS/hash permanecen null si no pudieron observarse.

Se emite un recibo por cada ID, incluso si no se intentó por presupuesto, falló
transporte, decode o reloj. Las salidas son solamente metadata, hashes de bytes y
arrays, estadísticas, recursos y estados; no incluyen coordenadas, captions,
videos ni pesos. Los cuatro JSON finales se autentican por SHA256 y son
reconstruibles desde los tags `T52D_PROTOCOL`, `T52D_RECEIPT`, `T52D_SUMMARY` y
`T52D_HASHES`, más los eventos/progresos del transporte.

No se suben artifacts ni caches de Actions. Los datos fuente y arrays quedan
**NO persistentes**; obtener612 recibos no crea un cache reutilizable ni nuevas
admisiones de entrenamiento. La devolución de éxito requiere612/612 decodificados
y concordantes con metadata. Cualquier resto mantiene su denominador explícito
y termina con código2. La ejecución no reintenta automáticamente el workflow.

Si se recibieran y validaran los612, la cobertura histórica conocida del FIT
permitido podría alcanzar5.949/5.949 y la de TRAIN6.143/6.747. Permanecerían604
fuentes TRAIN sin recibo en las grabaciones CAL excluidas. Son consecuencias
condicionales del ledger, **no resultados de esta preparación**, y tampoco
significan cobertura completa de DEV/TEST ni corpus persistido.

## Validación local y siguiente paso

Pasaron25 pruebas de software con fixtures explícitas: cohortes/exclusiones,
hashes modificados, fuente larga sin rechazo de duración, ausencia de manos,
fallos con observaciones null, limpieza por fuente, máscaras y exportación sin
arrays. El contador compartido se prueba con dos workers,612 éxitos que pagan
solo sus bytes reales y el PacedDownloader real con un read interrumpido seguido
de retry. No hubo llamadas de red ni decode de fuentes nuevas.

Los scripts, configuración, protocolo y workflow quedan para revisión de root
antes de publicar o lanzar. Completar recibos ampliaría la evidencia de datos;
**no cuenta como mejora semántica, traducción fiel o prueba de cámara**.

# T41 — Tercera semilla de réplica

Esta ejecución agrega la semilla 411204 a las semillas 411202 y 411203 del run 46996035305, antes de conocer sus resultados DEV. Mantiene los mismos datos previstos, comparadores, modelo, pesos iniciales T34, pérdidas, seis épocas, lotes y selección CAL.

El cambio de código permite pasar T41_SEEDS por entorno; el valor predeterminado conserva las dos semillas originales. El workflow de réplica selecciona únicamente 411204. No reutiliza ni reajusta los pesos finales de las otras semillas.

La comparación es la primera prueba física del plan T41: fixed48 frente a physical16 (16 Hz); no se ejecuta todavía un brazo nativo de 30 fps. La arquitectura conserva sus convoluciones por índice, por lo que sus campos receptivos físicos difieren entre las vistas.

La cohorte efectivamente recuperada, sus hashes, los priors y las agendas deben contrastarse entre los dos runs antes de agregar resultados como tres réplicas del mismo experimento. Cualquier diferencia de recuperación debe declararse y no atribuirse solamente a la semilla.

Artefacto de réplica: t41-third-seed-audit. El protocolo completo efectivo y los recibos quedan dentro de ese artefacto. No se exportan poses fuente, videos, subtítulos completos ni cache privado.

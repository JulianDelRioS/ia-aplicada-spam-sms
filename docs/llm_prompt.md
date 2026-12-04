# Comparación mínima con un LLM (zero-shot) · instrucción fija

Fijada el 4 de diciembre, **antes** de leer los mensajes del test. No se modificó después.

- **Modelo:** Claude (Anthropic), usado a través del asistente, sin ejemplos (zero-shot), sin acceso a las etiquetas ni a los datos de entrenamiento.
- **Entrada:** solo el texto de cada SMS del test congelado (776 mensajes), en lotes, con su id.
- **Instrucción:**

> Eres un filtro de un operador móvil. Para cada SMS, responde `1` si es spam (publicidad no solicitada, premios, concursos, servicios de pago por SMS, suscripciones, citas o contenido para adultos ofrecido comercialmente, o intento de fraude o de obtener datos) y `0` si es un mensaje legítimo entre personas o de un servicio que el destinatario espera. Si dudas, decide por lo más probable. Responde solo con el id y el dígito.

- **Salida:** `results/llm_zeroshot_pred.csv` (id, pred). Las métricas se calculan con `src/llm_eval.py`.

## Límites declarados
1. **Posible contaminación:** el dataset es público desde 2011 y pudo estar en los datos de entrenamiento del LLM; además, el autor del análisis (el mismo asistente) ya había visto los 9 errores de M1 en test con sus etiquetas. El resultado puede estar inflado.
2. **No reproducible por script:** las predicciones se generaron en una sesión del asistente, no por API; se guardan como archivo para que las métricas sí se puedan recalcular.
3. **Sin probabilidad:** el LLM da una decisión binaria, así que no hay PR-AUC ni se puede fijar el umbral para FPR ≤ 1 %; se reporta su recall y FPR en su propia decisión.
4. **Latencia y costo:** no se midieron de forma comparable. Un LLM grande corre en servidores externos (enviar SMS de clientes a terceros es un riesgo de privacidad) y tiene costo por mensaje; M1 corre local en ~3 ms y sin costo.

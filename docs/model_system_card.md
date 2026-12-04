# Model / system card · Filtro de spam y smishing en SMS

**Proyecto:** IA Aplicada, Módulo 4 · Ruta A (ML y embeddings) · Julian Del Rio Suarez
**Versión congelada:** sistema M1 con abstención, evaluado una sola vez en el test (`src/final_eval.py`).

## 1. Propósito y usuario
- **Usuario:** equipo antifraude de un operador móvil (escenario supuesto) que revisa SMS entrantes. **Beneficiario final:** sus clientes.
- **Decisión que apoya:** para cada SMS, recomendar **entregar**, **marcar como spam** o **derivar a revisión humana**. No borra mensajes por su cuenta.
- **Costo del error:** un spam entregado expone al cliente a fraude; un legítimo bloqueado le hace perder códigos, avisos del banco o citas. Por eso se fija un tope de **1 % de falsos positivos** y, dentro de él, se maximiza el spam detectado.

## 2. Cuándo NO usarlo
- Con SMS en **español** u otros idiomas sin validación previa: en la prueba fuera de distribución falla en ambos sentidos (ver §6).
- Como **bloqueo automático sin apelación**.
- Para mensajes multimedia o que solo traen un enlace: el riesgo depende del destino del enlace, no del texto.
- Como evidencia para sancionar a un remitente.

## 3. Arquitectura
Aprendizaje supervisado: clasificador binario de texto.

`texto → normalización (minúsculas; números → <número>; URL → <enlace>) → TF-IDF de palabras (1–2 gramas) + TF-IDF de caracteres (2–5 gramas) → regresión logística (C = 10, clases balanceadas) → probabilidad de spam → política de decisión con dos umbrales → JSON con explicación`

| Componente | Detalle |
|---|---|
| Umbral de spam | 0,287: fijado con probabilidades out-of-fold (CV 5-fold) en train+val para FPR ≤ 1 % |
| Umbral de revisión | 0,041: deja ≥ 99 % del spam out-of-fold sobre él, con ≤ 10 % de mensajes en revisión (8,9 % out-of-fold) |
| Explicación (RF3) | Las 5 palabras o pares de palabras con mayor aporte (peso × valor TF-IDF) |
| Entrenamiento final | train + validación (4.395 mensajes); el test no participa |

**Alternativas comparadas:** B0 (clase mayoritaria) y B1 (TF-IDF de palabras + Naive Bayes, el baseline de la propuesta), en el mismo split y con la misma métrica.
**LLM zero-shot:** probado como referencia en el test (§4b), descartado para operar por costo, latencia, privacidad y reproducibilidad.
**Descartadas:** agente (el problema es clasificar, no generar); fine-tuning de un Transformer (M1 ya cumple con 3,8 ms y ~1 MB); M2 con embeddings de oraciones (planificado; no se implementó porque el entorno no tenía acceso al modelo preentrenado y M1 ya cumplía el criterio en validación; queda como trabajo futuro, idealmente multilingüe para el español).

## 4. Evaluación
**Protocolo:** métrica primaria = recall de spam con FPR ≤ 1 % (umbral fijado sin mirar el test); secundarias = PR-AUC de spam y F1 macro; operación = latencia p95 y tamaño. Variabilidad con 5 particiones train/val; IC 95 % por bootstrap (2.000 remuestreos) en test.

### Test congelado (776 mensajes, 98 spam) · evaluación única
| Modelo | Recall @ umbral | FPR | PR-AUC | F1 macro | Spam detectado | Legítimos marcados |
|---|---|---|---|---|---|---|
| B0 clase mayoritaria | 0,000 | 0,0 % | 0,126 | 0,466 | 0 / 98 | 0 / 678 |
| B1 TF-IDF + Naive Bayes | 0,888 | 1,6 % | 0,944 | 0,936 | 87 / 98 | 11 / 678 |
| **M1 (sistema)** | **0,980** | **1,03 %** | **0,990** | **0,974** | **96 / 98** | **7 / 678** |

- **IC 95 % del recall:** B1 [0,828; 0,948] · M1 [0,949; 1,000].
- **Diferencia M1 − B1:** +0,09, IC 95 % [+0,039; +0,149]: **excluye el cero**.
- **FPR de M1 en test: 1,03 %**, un mensaje sobre el tope (7 de 678; el tope permitía 6). El umbral se fijó antes de ver el test y no se reajustó. Se reporta tal cual: está dentro de la variación esperable con 678 legítimos, pero muestra que el tope de 1 % no está garantizado.
- **Sin casi-duplicados** (21 mensajes del test parecidos a train): recall M1 0,975 y B1 0,888. La fuga por plantillas casi no cambia el resultado.
- **Validación (hito 2) y variabilidad:** M1 0,959 en validación; con 5 particiones, M1 0,967 ± 0,015 frente a B1 0,863 ± 0,030, y M1 gana en las 5.

### Criterio de éxito de la propuesta
| Criterio | Resultado | ¿Cumple? |
|---|---|---|
| Recall ≥ 0,90 con FPR ≤ 1 % en test | 0,980 con FPR 1,03 % | Recall sí; FPR al límite (+1 mensaje) |
| Supera a B1 con IC 95 % que excluye el cero | +0,09 [0,039; 0,149] | Sí |
| Latencia p95 ≤ 50 ms | 3,8 ms (con explicación) | Sí |


### 4b. Comparación mínima con un LLM zero-shot (sugerida en la presentación intermedia)
Instrucción fija en `docs/llm_prompt.md`, escrita antes de leer el test; Claude (Anthropic) clasificó los 776 SMS sin ejemplos y sin ver etiquetas. Métricas con `src/llm_eval.py`.

| Modelo | Recall spam | FPR | F1 macro | Spam detectado | Legítimos marcados |
|---|---|---|---|---|---|
| M1 (sistema) | 0,980 | 1,03 % | 0,974 | 96 / 98 | 7 / 678 |
| LLM zero-shot | 0,980 | 0,29 % | 0,988 | 96 / 98 | 2 / 678 |

- **Recall igual:** la diferencia M1 − LLM tiene IC 95 % [−0,029; +0,031], incluye el cero.
- **El LLM marca menos legítimos (2 frente a 7):** entiende mejor la intención, por ejemplo la alerta de seguridad del banco.
- **Errores del LLM:** 2 FP (una encuesta automatizada y «Your daily text from me», ambos con etiqueta discutible) y 2 FN (un mensaje críptico y el titular «Latest News!»).
- **Límites:** (1) posible contaminación: el dataset es público desde 2011 y el mismo asistente había visto los 9 errores de M1; (2) no reproducible por script (las predicciones quedan guardadas en `results/llm_zeroshot_pred.csv`); (3) sin probabilidad, así que no permite fijar el umbral ni la abstención; (4) latencia y costo no medidos de forma comparable; un LLM externo implica enviar SMS de clientes a terceros.
- **Conclusión:** el LLM no mejora la detección y reduce los falsos positivos, pero a un costo operativo mucho mayor. Uso razonable: **segundo nivel solo para el 8 % de mensajes en revisión**, no para todo el tráfico.

### Sistema con abstención (test)
- Deriva a revisión el **8,2 %** de los mensajes (≤ 10 %, cumple RF2): 63 legítimos y 1 spam.
- Spam entregado al cliente: **1 de 98** (1,0 %), frente a 2 sin la zona de revisión.
- **Limitación observada:** la zona de revisión quedó por debajo del umbral de spam, así que atrapa spam dudoso pero **no** evita los 7 legítimos marcados como spam (todos con p entre 0,31 y 0,57). Trabajo futuro: una zona de revisión a ambos lados del umbral de spam.

## 5. Análisis de errores (test, M1: 2 FN y 7 FP)
| # | Tipo | p | Mensaje (resumido) | Interpretación |
|---|---|---|---|---|
| 1 | FP | 0,38 | «Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords, ATM/SMS PIN…» | **Error más relevante:** una alerta de seguridad legítima de un banco se marca como spam por usar el vocabulario del fraude («PIN», «password», «sensitive»). Afecta al cliente y al banco justo cuando el mensaje busca protegerlo. Se repite en la prueba fuera de distribución. |
| 2 | FN | 0,04 | «Would you like to see my XXX pics they are so hot…» | Spam sin enlace, premio ni número: el modelo depende de marcadores superficiales. Se entrega al cliente. |
| 3 | FN | 0,07 | «Latest News! Police station toilet stolen…» | Spam que no parece fraude (un titular gracioso, sin premio ni enlace). La abstención lo deriva a revisión: el control funciona. |
| 4 | FP | 0,36 | «Hi! You just spoke to MANEESHA V… Reply Toll Free with Yes or No.» | Etiqueta discutible: parece una encuesta comercial automatizada. Parte del «error» es de la verdad de terreno. |
| 5 | FP | 0,33 | «Sir, i am waiting for your call, once free please call me.» | «free» y «call» pesan hacia spam aunque el sentido sea cotidiano. |
| 6 | FP | 0,57 | «26th OF JULY» | Mensaje casi vacío dominado por un número: poca evidencia y alta incertidumbre. |
| 7 | FP | 0,53 | «ow u dey.i paid 60,400thousad.i told u would call» | Jerga informal y cifras: sesgo de dominio. |

**Patrón común:** M1 aprende marcadores superficiales (cifras, «free», «call», vocabulario de seguridad) y no la intención. Los errores caros (FP) se concentran en mensajes cortos o informales y en avisos de seguridad.

## 6. Prueba fuera de distribución y adversarial (cualitativa, 24 mensajes sintéticos)
| Categoría | Acierto automático | A revisión | Error automático |
|---|---|---|---|
| Spam ofuscado en inglés («C0NGRATULATI0NS», «F R E E») | 5 | 1 | 0 |
| Legítimos en inglés actuales (código de verificación, cita médica) | 1 | 4 | 1 (alerta del banco → spam) |
| Smishing en español | 2 | 2 | 2 (multa de tránsito y «soporte» que pide datos → entregados) |
| Legítimos en español | 2 | 2 | 2 (recordatorio médico p = 0,89 → spam) |

- Los n-gramas de caracteres resisten bien la ofuscación.
- En español el modelo casi no reconoce palabras (la explicación muestra pocos rasgos) y falla en ambos sentidos. Confirma la restricción de uso.
- La abstención atrapa buena parte de lo fuera de distribución, pero no todo.

## 7. Operación
| Requisito | Medición | Verificación |
|---|---|---|
| RF1 formato JSON fijo | 50 / 50 salidas válidas | `python src/test_rf1.py` |
| RF2 abstención ≤ 10 % | 8,9 % out-of-fold; 8,2 % en test | `src/final_eval.py` |
| RF3 explicación top-5 | 100 % de las salidas | `src/test_rf1.py` |
| RO1 latencia p95 ≤ 50 ms | 3,8 ms por mensaje en CPU, con explicación (p50 2,4 ms) | `src/final_eval.py` |
| RO2 costo | Sin APIs pagadas; entrenamiento final 0,5 s; todo el experimento < 30 s en CPU | `results/final_log.txt` |
| RO3 memoria | Modelo serializado 1,1 MB; sin GPU | `src/final_eval.py` |
| RO4 privacidad | La demo no escribe el texto en archivos ni logs | Revisión de `src/demo.py` |
| RO5 reproducibilidad | Semilla 42, índices versionados; resultados del hito 2 reproducidos exactos | `python src/baselines.py` |

## 8. Riesgos y controles
| Riesgo | Control |
|---|---|
| Deriva de datos (2011, inglés vs. smishing actual en español) | Restricción de uso; zona de revisión; reentrenar con datos recientes y etiquetados antes de producción |
| Bloquear alertas legítimas de seguridad | Recomendación, no bloqueo; lista de remitentes verificados (trabajo futuro); revisión humana |
| Evasión adversarial | N-gramas de caracteres (resiste ofuscación); monitoreo de spam entregado reportado por clientes |
| Sesgo de dominio (jerga) | Análisis de FP por tipo de mensaje; datos locales antes de desplegar |
| Privacidad | No se guarda el texto en la demo; en producción, solo métricas agregadas |

**Mantenimiento:** reentrenar cuando el spam reportado por clientes o la tasa de revisión suban de forma sostenida; mantener el test congelado de cada versión.
**¿Qué eliminar para reducir costo o complejidad a la mitad?** La parte de caracteres de TF-IDF reduciría tamaño y latencia, a costa de robustez frente a la ofuscación; la explicación top-5 también puede apagarse en producción masiva.

## 9. Trabajo futuro
0. LLM como revisor de segundo nivel solo para la zona de revisión, medido por API (latencia, costo) y con datos no contaminados.
1. M2 con embeddings **multilingües** para medir y mejorar el desempeño en español.
2. Zona de revisión a ambos lados del umbral de spam.
3. Datos recientes de smishing en Chile, con permiso y anonimización.
4. Lista de remitentes verificados para no marcar alertas legítimas.

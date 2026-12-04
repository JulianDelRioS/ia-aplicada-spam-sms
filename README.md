# Detección de spam y smishing en SMS

Proyecto capstone · IA Aplicada, Módulo 4 · **Julian Del Rio Suarez** · Ruta A (ML y embeddings)

## Problema
Un equipo antifraude de un operador móvil necesita filtrar SMS fraudulentos antes de que lleguen a sus clientes.
El sistema **recomienda** para cada SMS: **entregar**, **marcar como spam** o **derivar a revisión humana** (abstención).
Tope de diseño: como máximo **1 % de mensajes legítimos marcados**; dentro de ese tope, detectar la mayor cantidad de spam.
**No usar** en SMS en español sin validarlo, ni como bloqueo automático sin apelación.

## Resultado principal (test congelado, evaluación única · 776 SMS, 98 spam)
| Modelo | Recall spam @ FPR ≤ 1 % | FPR | PR-AUC | F1 macro |
|---|---|---|---|---|
| B0 clase mayoritaria | 0,000 | 0,0 % | 0,126 | 0,466 |
| B1 TF-IDF + Naive Bayes (baseline) | 0,888 | 1,6 % | 0,944 | 0,936 |
| **M1 TF-IDF palabras + caracteres + reg. logística** | **0,980** | 1,03 % | **0,990** | **0,974** |

- Diferencia M1 − B1 en recall: **+0,09, IC 95 % [0,039; 0,149]** (bootstrap, 2.000 remuestreos).
- Con abstención: 8,2 % de los mensajes a revisión; spam entregado al cliente: 1 de 98.
- Latencia p95: 3,8 ms por mensaje en CPU, con explicación; modelo de 1,1 MB.
- El FPR quedó en 1,03 %, un mensaje sobre el tope: se reporta sin reajustar el umbral.
- **Referencia LLM zero-shot (Claude):** recall 0,980 y FPR 0,29 %; mismo recall que M1 (IC de la diferencia incluye el cero) y menos falsos positivos, pero con posible contaminación y mayor costo. Ver `docs/llm_prompt.md` y `src/llm_eval.py`.

Detalle, errores y límites: `docs/model_system_card.md`. Datos: `docs/data_card.md`.

## Instalación
```bash
pip install -r requirements.txt   # pandas, scikit-learn, numpy, pyyaml
```

## Reproducir (en orden; todo corre en CPU en menos de 1 minuto)
```bash
python src/data.py          # valida el dataset, elimina 403 duplicados, genera el split 70/15/15 (semilla 42)
python src/baselines.py     # hito 2: B0, B1 y M1 en validación + variabilidad con 5 particiones
python src/final_eval.py    # evaluación ÚNICA en test: umbrales, IC bootstrap, abstención, errores, operación
python src/ood_eval.py      # prueba cualitativa fuera de distribución y adversarial (24 mensajes sintéticos)
python src/test_rf1.py      # verifica el formato JSON y la explicación en 50 mensajes
python src/llm_eval.py      # métricas de la comparación con un LLM zero-shot (predicciones ya guardadas)
```

## Demo en vivo
```bash
python src/demo.py --casos            # caso exitoso, caso límite, fallos conocidos y uno en español
python src/demo.py "texto del SMS"    # un mensaje
python src/demo.py                    # modo interactivo
```
Salida (JSON): etiqueta, probabilidad de spam, decisión (`entregar` / `revisar` / `spam`), umbrales y las 5 palabras que más pesaron.
El texto ingresado no se guarda.

## Estructura
- `config.yaml`: semillas, proporciones del split y métricas
- `data/raw/`: datos originales (no se modifican) · `data/splits/`: índices congelados · `data/ood/`: set sintético fuera de distribución
- `src/data.py`, `src/baselines.py`, `src/system.py`, `src/final_eval.py`, `src/ood_eval.py`, `src/demo.py`, `src/test_rf1.py`
- `results/`: métricas, errores, umbrales y logs de cada corrida
- `docs/`: propuesta, data card, model/system card y diapositivas
- `BITACORA.md`: evidencias por sesión

## Uso de asistentes de IA
Se usó **Claude (Anthropic)** como asistente en:
- la estructura y redacción de la propuesta (hito 1);
- la escritura del código de `src/` (carga, partición, baselines, sistema final, evaluación, demo y pruebas);
- la redacción de los 24 mensajes sintéticos de `data/ood/adversarial_ood.csv`;
- **como modelo evaluado:** Claude clasificó el test en la comparación con un LLM zero-shot (`results/llm_zeroshot_pred.csv`);
- la redacción de la data card, la model/system card y las diapositivas.

El autor revisó los resultados y es responsable de las decisiones del proyecto. Los resultados se generan con los scripts de este repositorio y se pueden reproducir con los comandos de arriba.

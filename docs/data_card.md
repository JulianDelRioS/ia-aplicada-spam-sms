# Data card · SMS Spam Collection (uso en el proyecto)

**Proyecto:** Detección de spam y smishing en SMS · IA Aplicada, Módulo 4 · Julian Del Rio Suarez

## 1. Procedencia y licencia
| Campo | Detalle |
|---|---|
| Nombre | SMS Spam Collection v.1 |
| Autores | Tiago A. Almeida, José María Gómez Hidalgo y Akebo Yamakami (2011) |
| Fuente | UCI Machine Learning Repository, dataset 228 (archivo original, no la copia de Kaggle) |
| Licencia | Creative Commons Attribution 4.0 (CC BY 4.0); se cita a los autores |
| Archivo | `data/raw/SMSSpamCollection` (texto separado por tabulación: etiqueta, mensaje) |
| Integridad | `src/data.py` imprime el hash SHA-256 del archivo y verifica 5.574 filas |

## 2. Contenido
- **Unidad de análisis:** un mensaje SMS (texto crudo, en inglés).
- **Variable objetivo:** etiqueta binaria `ham` (legítimo) / `spam`.
- **Tamaño original:** 5.574 mensajes: 4.827 legítimos (86,6 %) y 747 spam (13,4 %).
- **Origen de los mensajes (según el `readme` de los autores):** 425 spam extraídos a mano del foro británico Grumbletext; 3.375 legítimos del NUS SMS Corpus (voluntarios, en su mayoría estudiantes de la Universidad Nacional de Singapur, que sabían que sus mensajes serían públicos); 450 legítimos de la tesis doctoral de Caroline Tagg; y 1.002 legítimos y 322 spam del SMS Spam Corpus v.0.1 Big. Periodo: hasta 2011.

## 3. Auditoría de calidad (resultados de `src/data.py` y `src/baselines.py`)
| Hallazgo | Cifra | Tratamiento |
|---|---|---|
| Duplicados exactos (texto idéntico) | 403 | Eliminados **antes** de particionar → 5.171 mensajes únicos (12,6 % spam) |
| Casi-duplicados validación ↔ train (minúsculas, números y URL enmascarados) | 17 (11 spam) | Se reportan aparte; efecto en recall de M1: 0,959 → 0,954 |
| Casi-duplicados test ↔ train+val | 21 (18 spam) | Se reportan aparte; efecto en recall de M1 en test: 0,980 → 0,975 |
| Etiquetas discutibles | p. ej. «I (Career Tel) have added u as a contact… FREE SMS» etiquetado `ham`; «Hi! You just spoke to MANEESHA V… Reply Toll Free» etiquetado `ham` | Se documentan en el análisis de errores; no se re-etiquetan para no tocar la verdad de terreno |

Los casi-duplicados son plantillas de spam que solo cambian el número de teléfono o el código. Son una forma de fuga leve: el modelo ve la plantilla en entrenamiento. Su efecto medido es pequeño (≤ 0,5 puntos de recall).

## 4. Partición
- Deduplicación → partición **estratificada 70 / 15 / 15**, semilla 42 (`config.yaml`).
- Tamaños: **3.619 train · 776 validación · 776 test**, cada una con 12,6 % de spam.
- Los índices quedan versionados en `data/splits/{train,val,test}_ids.csv`.
- Se verifica que ningún texto exacto aparezca en dos particiones.
- **El test se usó una sola vez** (`src/final_eval.py`), después de fijar modelo y umbrales con train y validación.

## 5. Conjunto complementario fuera de distribución (`data/ood/adversarial_ood.csv`)
- 24 mensajes **sintéticos**, escritos por el autor con apoyo de un asistente de IA: 6 spam ofuscado en inglés, 6 legítimos en inglés, 6 smishing en español y 6 legítimos en español.
- Uso exclusivamente cualitativo (análisis de robustez y de datos fuera de distribución). **No** entra en ninguna métrica principal.
- No contiene datos personales reales; los números, montos y enlaces son inventados.

## 6. Limitaciones conocidas
- **Idioma y época:** inglés, alrededor de 2011. No refleja el smishing actual (enlaces acortados, suplantación de bancos y couriers, español de Chile).
- **Sesgo de dominio:** los legítimos vienen en buena parte de estudiantes de Singapur, con jerga y abreviaturas propias; mensajes informales de otros contextos pueden verse distintos.
- **Desbalance:** 1 de cada 8 mensajes es spam; por eso se usan métricas para clases desbalanceadas (recall con FPR fijo, PR-AUC).
- **Tamaño:** 98 spam en test; los intervalos de confianza son anchos (ver model card).

## 7. Privacidad y uso responsable
- Datos públicos, ya publicados por los autores para investigación.
- Algunos mensajes contienen números de teléfono de servicios de spam; no se republican ejemplos con datos que identifiquen a personas.
- La demo no guarda el texto ingresado (ver system card, RO4).
- No se usaron datos privados ni sensibles de usuarios reales.

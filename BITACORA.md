# Bitácora de evidencias

| Fecha | Sesión / hito | Evidencia | Responsable |
|---|---|---|---|
| 6 nov | 1 · Ficha de problema | Borrador de ficha de problema | [Julian Del Rio] |
| 7 nov | 2 · Equipo y auditoría | Equipo conformado; auditoría inicial de datos y protocolo | [Julian Del Rio ] |
| 14 nov | 3 · Propuesta | `docs/Propuesta_Hito1_JulianDelRio.pdf`; dataset en `data/raw/` (SHA-256 7d039a24…c239d) | [Julian Del Rio ] |
| 20 nov | 5 · Plan de adaptación y baselines | Auditoría: 5.574 filas, 403 duplicados exactos eliminados → 5.171; split 70/15/15 congelado. `src/baselines.py`: B0, B1, M1 en validación (`results/hito2_*.csv`); 8 errores de M1 revisados; 17 casi-duplicados val↔train detectados | Julian Del Rio |
| 21 nov | 6 · Benchmark de selección | Selección de M1 sobre B1 con 5 particiones train/val (`results/hito2_variabilidad*.csv`); justificación de no adaptar un Transformer: M1 cumple el criterio con 2 ms y ~1 MB | Julian Del Rio |
| 27 – 28 nov | 7–8 · Presentación intermedia | Diapositivas con los 5 puntos; M1 elegido; M2 con embeddings no implementado (sin acceso al modelo preentrenado), queda como trabajo futuro | Julian Del Rio |
| dic | Congelamiento y evaluación única | Umbrales fijados con CV en train+val; evaluación única en test (`src/final_eval.py`, `results/final_*`); set adversarial y en español de 24 mensajes (`src/ood_eval.py`). Red-team de otro equipo: [completar si se realizó] | Julian Del Rio |
| 4 dic | Comparación LLM (sugerencia de la intermedia) | LLM zero-shot en test con instrucción fija: recall 0,980, FPR 0,29 % (`src/llm_eval.py`, `docs/llm_prompt.md`) | Julian Del Rio |
| 4 dic | Entrega final | Data card, model/system card, demo CLI, prueba RF1 (50/50), README con declaración de IA, diapositivas | Julian Del Rio |

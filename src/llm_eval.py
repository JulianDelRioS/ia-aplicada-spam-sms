"""Comparación mínima con un LLM zero-shot (Claude) sobre el test congelado.

Las predicciones (results/llm_zeroshot_pred.csv) se generaron con la instrucción fija de
docs/llm_prompt.md, sin ver las etiquetas. Este script solo calcula las métricas y las compara con M1.
Uso:  python src/llm_eval.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from baselines import OUT, SPLITS  # noqa: E402


def main():
    df = pd.read_csv(SPLITS / "dataset_dedup.csv", index_col="id")
    pred = pd.read_csv(OUT / "llm_zeroshot_pred.csv").set_index("id")["pred"]
    y = (df.loc[pred.index, "label"] == "spam").astype(int).values
    p = pred.values
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    res = {"modelo": "LLM_zeroshot_Claude", "recall_spam": round(tp / (tp + fn), 4), "fpr": round(fp / (fp + tn), 4),
           "f1_macro": round(f1_score(y, p, average="macro"), 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    # IC 95 % bootstrap del recall y de la diferencia con M1 (mismos remuestreos)
    m1 = pd.read_csv(OUT / "final_errores_test.csv", index_col=0)
    th = json.loads((OUT / "final_umbrales.json").read_text())
    rng = np.random.default_rng(42)
    # Decisiones de M1 en test: iguales a la etiqueta salvo en sus errores listados (FN -> 0, FP -> 1)
    m1_pred = pd.Series(y, index=pred.index)
    for i, r in m1.iterrows():
        m1_pred[i] = 0 if r["tipo"] == "FN" else 1
    m1_pred = m1_pred.values
    rl, rm = [], []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y)); yy = y[i]
        rl.append(((p[i] == 1) & (yy == 1)).sum() / yy.sum()); rm.append(((m1_pred[i] == 1) & (yy == 1)).sum() / yy.sum())
    rl, rm = np.array(rl), np.array(rm)
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    res.update({"recall_IC95": ci(rl), "dif_M1_menos_LLM_IC95": ci(rm - rl), "umbral_M1": th["M1"]["t_spam"]})
    (OUT / "llm_zeroshot_resultado.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    errs = df.loc[pred.index].assign(pred=p, y=y)
    errs = errs[errs.pred != errs.y]
    errs.assign(tipo=np.where(errs.y == 1, "FN", "FP"))[["tipo", "label", "text"]].to_csv(OUT / "llm_zeroshot_errores.csv")
    print(f"\nErrores del LLM: {len(errs)}")
    for i, r in errs.iterrows():
        print(f"[{'FN' if r.y == 1 else 'FP'}] {r.text[:120]}")


if __name__ == "__main__":
    main()

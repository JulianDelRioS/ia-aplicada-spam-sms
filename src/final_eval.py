"""Evaluación final ÚNICA sobre el test congelado.

Protocolo (fijado antes de mirar el test):
  1. Pool = train + validación. Probabilidades out-of-fold (CV 5-fold) para B1 y M1.
  2. Umbral de spam: FPR <= 1 % sobre las probabilidades out-of-fold.
  3. Umbral de revisión (solo M1): el que deja >= 99 % del spam out-of-fold sobre él,
     con la restricción de derivar a revisión <= 10 % de los mensajes (RF2).
  4. Se entrena B1 y M1 con todo el pool y se evalúa UNA vez en test.
  5. IC 95 % por bootstrap (2.000 remuestreos) del recall y de la diferencia M1 - B1.
Uso:  python src/final_eval.py
"""
import json
import pathlib
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from baselines import CFG, OUT, SPLITS, build, evaluate, normalize, threshold_at_fpr  # noqa: E402
from system import THRESHOLDS, SpamSystem  # noqa: E402

N_BOOT = 2000
MAX_REVIEW = 0.10


def review_threshold(y, p, t_spam):
    t = float(np.quantile(p[y == 1], 0.01))  # 99 % del spam queda sobre t
    t = min(t, t_spam)
    below = np.sort(p[p < t_spam])[::-1]  # candidatos a revisión, de mayor a menor
    k = int(np.floor(MAX_REVIEW * len(p)))  # máximo de mensajes que se pueden derivar
    if k < len(below) and t <= below[k]:
        t = float(np.nextafter(below[k], 1.0))  # deja como máximo k mensajes en revisión
    return t


def bootstrap(y, pb, tb, pm, tm, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    rb, rm = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        yy = y[i]
        if yy.sum() == 0:
            continue
        rb.append(((pb[i] >= tb) & (yy == 1)).sum() / yy.sum())
        rm.append(((pm[i] >= tm) & (yy == 1)).sum() / yy.sum())
    rb, rm = np.array(rb), np.array(rm)
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"B1_recall_IC95": ci(rb), "M1_recall_IC95": ci(rm), "dif_M1_B1_IC95": ci(rm - rb),
            "dif_M1_B1_media": round(float((rm - rb).mean()), 4)}


def main():
    seed = CFG["seed"]
    df = pd.read_csv(SPLITS / "dataset_dedup.csv", index_col="id")
    df["y"] = (df.label == "spam").astype(int)
    ids = {k: pd.read_csv(SPLITS / f"{k}_ids.csv")["id"].values for k in ("train", "val", "test")}
    pool = df.loc[np.concatenate([ids["train"], ids["val"]])]
    test = df.loc[ids["test"]]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    # 1-3) Umbrales con out-of-fold en el pool (el test no participa)
    th = {}
    for name in ["B1_tfidf_nb", "M1_tfidf_wc_logreg"]:
        oof = cross_val_predict(build(name, seed), pool.text, pool.y, cv=cv, method="predict_proba")[:, 1]
        t_spam = threshold_at_fpr(pool.y.values, oof)
        th[name] = {"t_spam": t_spam}
        if name.startswith("M1"):
            t_rev = review_threshold(pool.y.values, oof, t_spam)
            th[name]["t_review"] = t_rev
            th[name]["oof_revision_pct"] = round(float(((oof >= t_rev) & (oof < t_spam)).mean()), 4)
    THRESHOLDS.write_text(json.dumps({"B1": th["B1_tfidf_nb"], "M1": th["M1_tfidf_wc_logreg"]}, indent=2))

    # 4) Entrenamiento final y evaluación única en test
    t0 = time.perf_counter()
    m1 = build("M1_tfidf_wc_logreg", seed).fit(pool.text, pool.y)
    train_s = time.perf_counter() - t0
    b1 = build("B1_tfidf_nb", seed).fit(pool.text, pool.y)
    b0 = build("B0_mayoritaria", seed).fit(pool.text, pool.y)
    y = test.y.values
    pm, pb, p0 = (m.predict_proba(test.text)[:, 1] for m in (m1, b1, b0))
    tm, tb = th["M1_tfidf_wc_logreg"]["t_spam"], th["B1_tfidf_nb"]["t_spam"]
    rows = [{"modelo": "B0_mayoritaria", **evaluate(y, p0, 0.5)},
            {"modelo": "B1_tfidf_nb", **evaluate(y, pb, tb)},
            {"modelo": "M1_tfidf_wc_logreg", **evaluate(y, pm, tm)}]
    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "final_test.csv", index=False)
    print("=== TEST congelado (evaluación única) ===")
    print(res.to_string(index=False))

    boot = bootstrap(y, pb, tb, pm, tm, seed)
    print("\n=== Bootstrap IC 95 % ===\n", json.dumps(boot, indent=2))

    # Sistema con abstención
    sysm = SpamSystem(m1, tm, th["M1_tfidf_wc_logreg"]["t_review"])
    dec = np.array([sysm.decide(p) for p in pm])
    auto = dec != "revisar"
    abst = {
        "revision_pct": round(float((dec == "revisar").mean()), 4),
        "spam_entregado_pct_del_spam": round(float(((dec == "entregar") & (y == 1)).sum() / y.sum()), 4),
        "legitimos_marcados_spam_pct": round(float(((dec == "spam") & (y == 0)).sum() / (y == 0).sum()), 4),
        "spam_en_revision": int(((dec == "revisar") & (y == 1)).sum()),
        "legitimos_en_revision": int(((dec == "revisar") & (y == 0)).sum()),
        "errores_fuera_de_revision": int((auto & (((dec == "spam") & (y == 0)) | ((dec == "entregar") & (y == 1)))).sum()),
        "errores_sin_abstencion": int((((pm >= tm).astype(int)) != y).sum()),
    }
    print("\n=== Sistema con abstención (M1) ===\n", json.dumps(abst, indent=2))

    # Casi-duplicados test vs pool
    norm = df.text.map(lambda t: re.sub(r"\W+", " ", normalize(t)).strip())
    leak = norm.loc[ids["test"]].isin(set(norm.loc[pool.index])).values
    nd = {"casi_duplicados_test": int(leak.sum()), "casi_duplicados_test_spam": int((leak & (y == 1)).sum()),
          "M1_recall_test_sin_casi_dup": round(evaluate(y[~leak], pm[~leak], tm)["recall_spam_fpr1"], 4),
          "B1_recall_test_sin_casi_dup": round(evaluate(y[~leak], pb[~leak], tb)["recall_spam_fpr1"], 4)}
    print("\n=== Test sin casi-duplicados ===\n", json.dumps(nd, indent=2))

    # Operación (RO1, RO2, RO3)
    lat = []
    for s in list(test.text)[:1000]:
        t1 = time.perf_counter(); sysm.predict(s); lat.append((time.perf_counter() - t1) * 1000)
    ops = {"lat_p50_ms_con_explicacion": round(float(np.percentile(lat, 50)), 3),
           "lat_p95_ms_con_explicacion": round(float(np.percentile(lat, 95)), 3),
           "tam_modelo_mb": round(len(pickle.dumps(m1)) / 1e6, 2), "entrenamiento_s": round(train_s, 2)}
    print("\n=== Operación ===\n", json.dumps(ops, indent=2))

    # Errores de M1 en test (para el análisis)
    err = test.assign(p_spam=pm, decision=dec, pred=(pm >= tm).astype(int), casi_dup=leak)
    err = err[(err.pred != err.y)].copy()
    err["tipo"] = np.where(err.y == 1, "FN", "FP")
    err.sort_values("p_spam")[["tipo", "label", "p_spam", "decision", "casi_dup", "text"]].to_csv(OUT / "final_errores_test.csv")
    print(f"\n=== Errores M1 en test: {len(err)} ===")
    for _, r in err.sort_values("p_spam").iterrows():
        print(f"[{r.tipo}] p={r.p_spam:.3f} decision={r.decision} | {r.text[:140]}")

    (OUT / "final_resumen.json").write_text(json.dumps(
        {"umbrales": th, "bootstrap": boot, "abstencion": abst, "casi_duplicados": nd, "operacion": ops}, indent=2))


if __name__ == "__main__":
    main()

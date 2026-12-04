"""Hito 2 (presentación intermedia): baselines B0, B1 y modelo M1 evaluados en VALIDACIÓN.

El conjunto de test NO se usa aquí (queda congelado para la evaluación final).
Protocolo:
  - El umbral de decisión se fija con probabilidades out-of-fold (5-fold CV) sobre train,
    buscando FPR <= 1 %; luego se aplica tal cual sobre validación.
  - Métrica primaria: recall de spam con FPR <= 1 %.
  - Secundarias: PR-AUC (average precision) de spam y F1 macro.
  - Operación: latencia p50/p95 por mensaje (CPU) y tamaño del modelo serializado.
  - Variabilidad: 5 particiones train/val distintas del pool train+val (test intacto).
Uso:  python src/baselines.py
"""
import json
import pathlib
import pickle
import re
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
SPLITS = ROOT / CFG["data"]["splits_dir"]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
MAX_FPR = 0.01


def normalize(t: str) -> str:
    t = t.lower()
    t = re.sub(r"(https?://\S+|www\.\S+)", " _url_ ", t)
    t = re.sub(r"\d+", " _num_ ", t)
    return t


def build(name: str, seed: int):
    if name == "B0_mayoritaria":
        return DummyClassifier(strategy="prior")
    if name == "B1_tfidf_nb":
        return make_pipeline(TfidfVectorizer(), MultinomialNB())
    if name == "M1_tfidf_wc_logreg":
        feats = FeatureUnion([
            ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ])
        return make_pipeline(feats, LogisticRegression(C=10, class_weight="balanced", max_iter=2000, random_state=seed))
    raise ValueError(name)


MODELS = ["B0_mayoritaria", "B1_tfidf_nb", "M1_tfidf_wc_logreg"]


def threshold_at_fpr(y, p, max_fpr=MAX_FPR):
    """Menor umbral cuyo FPR sobre ham sea <= max_fpr (máximo recall con ese tope)."""
    ham = np.sort(p[y == 0])[::-1]
    k = int(np.floor(max_fpr * len(ham)))  # nº de ham que se permite superar el umbral
    thr = ham[k] if k < len(ham) else 0.0
    return float(np.nextafter(thr, 1.0))  # estrictamente mayor que el ham k-ésimo


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall_spam_fpr1": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "pr_auc": average_precision_score(y, p),
        "f1_macro": f1_score(y, pred, average="macro"),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def fit_eval(name, Xtr, ytr, Xva, yva, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(build(name, seed), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    thr = threshold_at_fpr(ytr, oof)
    model = build(name, seed).fit(Xtr, ytr)
    p = model.predict_proba(Xva)[:, 1]
    return model, thr, p, evaluate(yva, p, thr)


def latency_ms(model, texts, n=1000):
    texts = list(texts)[:n]
    model.predict_proba(texts[:5])  # calentamiento
    t = []
    for s in texts:
        t0 = time.perf_counter(); model.predict_proba([s]); t.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(t, 50)), float(np.percentile(t, 95))


def main():
    seed = CFG["seed"]
    df = pd.read_csv(SPLITS / "dataset_dedup.csv", index_col="id")
    df["y"] = (df["label"] == "spam").astype(int)
    ids = {k: pd.read_csv(SPLITS / f"{k}_ids.csv")["id"].values for k in ("train", "val", "test")}
    tr, va = df.loc[ids["train"]], df.loc[ids["val"]]

    # ---------- 1) Resultado principal en el split congelado (semilla 42) ----------
    rows, preds = [], {}
    for name in MODELS:
        model, thr, p, m = fit_eval(name, tr.text, tr.y, va.text, va.y, seed)
        p50, p95 = latency_ms(model, va.text)
        size_mb = len(pickle.dumps(model)) / 1e6
        rows.append({"modelo": name, "umbral": round(thr, 4), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
                     "lat_p50_ms": round(p50, 3), "lat_p95_ms": round(p95, 3), "tam_mb": round(size_mb, 2)})
        preds[name] = (p, thr)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "hito2_validacion.csv", index=False)
    print("\n=== Validación (split congelado, semilla 42) ===")
    print(res.to_string(index=False))

    # ---------- 2) Variabilidad: 5 particiones del pool train+val (test intacto) ----------
    pool = pd.concat([tr, va])
    var_rows = []
    for s in CFG["variability_seeds"]:
        a, b = train_test_split(pool, test_size=len(va), stratify=pool.y, random_state=s)
        for name in MODELS[1:]:
            _, _, _, m = fit_eval(name, a.text, a.y, b.text, b.y, s)
            var_rows.append({"semilla": s, "modelo": name, **m})
    var = pd.DataFrame(var_rows)
    var.to_csv(OUT / "hito2_variabilidad.csv", index=False)
    summ = var.groupby("modelo")[["recall_spam_fpr1", "fpr", "pr_auc", "f1_macro"]].agg(["mean", "std"]).round(4)
    summ.to_csv(OUT / "hito2_variabilidad_resumen.csv")
    print("\n=== Variabilidad (5 particiones train/val) ===")
    print(summ.to_string())
    d = var.pivot(index="semilla", columns="modelo", values="recall_spam_fpr1")
    diff = d["M1_tfidf_wc_logreg"] - d["B1_tfidf_nb"]
    print(f"\nDiferencia M1 - B1 en recall@FPR1%: media {diff.mean():.4f}, min {diff.min():.4f}, max {diff.max():.4f}")

    # ---------- 3) Errores de M1 en validación ----------
    p, thr = preds["M1_tfidf_wc_logreg"]
    pb, thrb = preds["B1_tfidf_nb"]
    err = va.assign(p_spam=p, pred=(p >= thr).astype(int), p_spam_B1=pb, pred_B1=(pb >= thrb).astype(int))
    err = err[err.pred != err.y].copy()
    err["tipo"] = np.where(err.y == 1, "FN (spam no detectado)", "FP (legítimo marcado)")
    err.sort_values("p_spam")[["tipo", "label", "p_spam", "pred_B1", "text"]].to_csv(OUT / "hito2_errores_M1.csv")
    print(f"\n=== Errores de M1 en validación: {len(err)} ===")
    for _, r in err.sort_values("p_spam").iterrows():
        print(f"[{r.tipo}] p={r.p_spam:.3f} B1_pred={r.pred_B1} | {r.text[:150]}")

    # ---------- 4) Fuga por casi-duplicados (texto normalizado) ----------
    norm = df.text.map(lambda t: re.sub(r"\W+", " ", normalize(t)).strip())
    ntr = set(norm.loc[ids["train"]])
    leak_val = norm.loc[ids["val"]].isin(ntr)
    leak_test = norm.loc[ids["test"]].isin(ntr)
    info = {
        "casi_duplicados_val_en_train": int(leak_val.sum()),
        "casi_duplicados_val_spam": int((leak_val & (va.y == 1)).sum()),
        "casi_duplicados_test_en_train": int(leak_test.sum()),
    }
    # recall de M1 en val sin los casi-duplicados
    mask = ~leak_val.values
    info["M1_recall_val_sin_casi_dup"] = round(evaluate(va.y.values[mask], p[mask], thr)["recall_spam_fpr1"], 4)
    info["B1_recall_val_sin_casi_dup"] = round(evaluate(va.y.values[mask], pb[mask], thrb)["recall_spam_fpr1"], 4)
    (OUT / "hito2_fuga_casi_duplicados.json").write_text(json.dumps(info, indent=2))
    print("\n=== Casi-duplicados (minúsculas, números y URLs enmascarados) ===")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

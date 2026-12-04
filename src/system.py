"""Sistema final: M1 (TF-IDF palabras + caracteres + regresión logística) con abstención y explicación.

Decisión por mensaje (RF1):
  p_spam >= umbral_spam            -> "spam"      (marcar como spam)
  umbral_revision <= p_spam < umbral_spam -> "revisar"  (derivar a revisión humana, RF2)
  p_spam <  umbral_revision        -> "entregar"
Explicación (RF3): los 5 rasgos (palabras o fragmentos) que más empujaron hacia la decisión.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from baselines import build  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
THRESHOLDS = ROOT / "results" / "final_umbrales.json"


class SpamSystem:
    def __init__(self, model, t_spam: float, t_review: float):
        self.model, self.t_spam, self.t_review = model, t_spam, t_review
        feats = model.steps[0][1]
        full = feats.get_feature_names_out()
        # Para la explicación se muestran solo rasgos de palabras (más legibles que los fragmentos de letras)
        self.is_word = np.array([n.startswith("word__") for n in full])
        self.names = np.array([n.split("__", 1)[1].replace("_num_", "<número>").replace("_url_", "<enlace>")
                               for n in full])
        self.coef = model.steps[-1][1].coef_[0]

    @classmethod
    def train(cls, texts, y, t_spam, t_review, seed=42):
        return cls(build("M1_tfidf_wc_logreg", seed).fit(texts, y), t_spam, t_review)

    def decide(self, p: float) -> str:
        if p >= self.t_spam:
            return "spam"
        if p >= self.t_review:
            return "revisar"
        return "entregar"

    def explain(self, text: str, k: int = 5):
        x = self.model.steps[0][1].transform([text])
        keep = self.is_word[x.indices]
        idx, vals = x.indices[keep], (x.data * self.coef[x.indices])[keep]
        order = np.argsort(-np.abs(vals))  # rasgos de palabras con mayor aporte (+ hacia spam, - hacia legítimo)
        out = []
        for i in order[:k]:
            out.append({"rasgo": self.names[idx[i]].strip(), "aporte": round(float(vals[i]), 3)})
        return out

    def predict(self, text: str) -> dict:
        p = float(self.model.predict_proba([text])[0, 1])
        d = self.decide(p)
        return {
            "texto": text,
            "etiqueta": "spam" if p >= self.t_spam else "legitimo",
            "p_spam": round(p, 4),
            "decision": d,
            "umbrales": {"revision": round(self.t_review, 4), "spam": round(self.t_spam, 4)},
            "explicacion_top5": self.explain(text),
        }


def load_system():
    """Entrena el sistema final con train+val y los umbrales guardados (tarda unos segundos)."""
    import pandas as pd
    splits = ROOT / "data" / "splits"
    df = pd.read_csv(splits / "dataset_dedup.csv", index_col="id")
    ids = np.concatenate([pd.read_csv(splits / f"{k}_ids.csv")["id"].values for k in ("train", "val")])
    pool = df.loc[ids]
    th = json.loads(THRESHOLDS.read_text())
    return SpamSystem.train(pool.text, (pool.label == "spam").astype(int), th["M1"]["t_spam"], th["M1"]["t_review"])

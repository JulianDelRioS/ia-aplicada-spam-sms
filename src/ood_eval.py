"""Prueba cualitativa fuera de distribución y adversarial (NO entra en la métrica primaria).

data/ood/adversarial_ood.csv: 24 mensajes escritos por el autor con apoyo de un asistente de IA
(spam ofuscado en inglés, legítimos en inglés, smishing en español, legítimos en español).
Son sintéticos: sirven para observar el comportamiento, no para estimar desempeño.
Uso:  python src/ood_eval.py
"""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from system import ROOT, load_system  # noqa: E402


def main():
    sysm = load_system()
    df = pd.read_csv(ROOT / "data" / "ood" / "adversarial_ood.csv")
    out = []
    for _, r in df.iterrows():
        o = sysm.predict(r.text)
        ok = (o["decision"] == "spam") if r.label == "spam" else (o["decision"] == "entregar")
        out.append({"categoria": r.categoria, "label": r.label, "p_spam": o["p_spam"], "decision": o["decision"],
                    "acierto": ok, "top3": ", ".join(e["rasgo"] for e in o["explicacion_top5"][:3]), "text": r.text})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "results" / "final_ood.csv", index=False)
    res["resultado"] = ["revision" if d == "revisar" else ("acierto" if a else "error_automatico")
                        for d, a in zip(res.decision, res.acierto)]
    summ = res.groupby("categoria").resultado.value_counts().unstack(fill_value=0)
    summ.to_csv(ROOT / "results" / "final_ood_resumen.csv")
    print(summ.to_string())
    print()
    for _, r in res.iterrows():
        print(f"[{r.categoria:17s}] {r.label:4s} p={r.p_spam:.3f} {r.decision:8s} {'OK ' if r.acierto else 'ERR'} | {r.text[:70]}")


if __name__ == "__main__":
    main()

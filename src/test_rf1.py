"""Verificación de RF1, RF2 (formato) y RF3: 50 mensajes del set de validación.

Comprueba que el 100 % de las salidas tenga el esquema JSON fijo y la explicación top-5.
Uso:  python src/test_rf1.py
"""
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from system import ROOT, load_system  # noqa: E402

KEYS = {"texto", "etiqueta", "p_spam", "decision", "umbrales", "explicacion_top5"}


def valid(o):
    return (set(o) == KEYS and o["etiqueta"] in {"spam", "legitimo"} and 0 <= o["p_spam"] <= 1
            and o["decision"] in {"entregar", "revisar", "spam"}
            and 1 <= len(o["explicacion_top5"]) <= 5
            and all({"rasgo", "aporte"} == set(e) for e in o["explicacion_top5"])
            and json.loads(json.dumps(o)) == o)


def main():
    sysm = load_system()
    splits = ROOT / "data" / "splits"
    df = pd.read_csv(splits / "dataset_dedup.csv", index_col="id")
    ids = pd.read_csv(splits / "val_ids.csv")["id"].values[:50]
    ok = sum(valid(sysm.predict(t)) for t in df.loc[ids].text)
    print(f"RF1/RF3: {ok}/50 salidas con formato válido ({ok * 2} %)")
    assert ok == 50


if __name__ == "__main__":
    main()

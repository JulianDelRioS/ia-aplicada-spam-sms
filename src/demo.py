"""Demo en vivo (CLI). Escribe un SMS y el sistema responde con su decisión en JSON.

Uso:
  python src/demo.py                     # modo interactivo (Enter vacío para salir)
  python src/demo.py "texto del SMS"     # un solo mensaje
  python src/demo.py --casos             # los tres casos de la defensa: éxito, límite y fallo
Privacidad (RO4): el texto ingresado no se guarda en ningún archivo ni log.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from system import load_system  # noqa: E402

CASOS = {
    "1. Caso exitoso (spam clásico)": "URGENT! You have won a 1 week FREE membership in our £100,000 prize Jackpot! Txt CLAIM to 81010",
    "2. Caso límite (legítimo con monto y número)": "Dinner was 45 pounds total, so you owe me 15. No rush!",
    "3. Fallo conocido (alerta de seguridad legítima)": "Bank alert: we will never ask for your PIN or password by SMS. Stay safe.",
    "3b. Fallo conocido (spam sin enlace ni premio)": "Would you like to see my pics? They are so hot they were nearly banned!",
    "4. Fuera de distribución (smishing en español)": "Estimado cliente, su cuenta bancaria fue bloqueada. Ingrese a este link para reactivarla.",
}


def show(sysm, text, title=None):
    out = sysm.predict(text)
    if title:
        print(f"\n=== {title} ===")
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    print("Cargando y entrenando el sistema (unos segundos)...", file=sys.stderr)
    sysm = load_system()
    args = sys.argv[1:]
    if args == ["--casos"]:
        for title, text in CASOS.items():
            show(sysm, text, title)
    elif args:
        show(sysm, " ".join(args))
    else:
        while True:
            try:
                text = input("\nSMS> ").strip()
            except EOFError:
                break
            if not text:
                break
            show(sysm, text)


if __name__ == "__main__":
    main()

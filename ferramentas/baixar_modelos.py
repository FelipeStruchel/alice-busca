"""Baixa os modelos de um bloco ``baixar`` conferindo o sha256 de cada arquivo (como o instalador da Alice).

python ferramentas/baixar_modelos.py baixar.json pasta/
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def main() -> None:
    blocos = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    destino = Path(sys.argv[2])
    for b in blocos:
        for a in b["arquivos"]:
            alvo = destino / b["nome"] / a["caminho"]
            alvo.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{b['repo']}/resolve/{b['revisao']}/{a['caminho']}"
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as r, alvo.open("wb") as f:  # noqa: S310
                for pedaco in iter(lambda: r.read(1 << 20), b""):
                    h.update(pedaco)
                    f.write(pedaco)
            if h.hexdigest() != a["sha256"]:
                sys.exit(f"{b['nome']}/{a['caminho']}: hash não confere")
            print(f"{b['nome']}/{a['caminho']}: ok", flush=True)


if __name__ == "__main__":
    main()

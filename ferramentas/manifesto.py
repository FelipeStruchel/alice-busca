"""Escreve o ``peca.json`` do catálogo para um release: o pacote, os locks e os modelos, cada um com sha256.

    python ferramentas/manifesto.py dist/ v1.0.0 FelipeStruchel/alice-busca > dist/peca.json

O ``alice-conectores`` copia este arquivo para ``pecas/busca/peca.json`` num PR, e o catálogo é assinado lá.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    dist, tag, repo = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    versao = tag.removeprefix("v")
    base = f"https://github.com/{repo}/releases/download/{tag}"
    (roda,) = sorted(dist.glob("alice_busca-*.whl"))
    locks = []
    for f in sorted(dist.glob("requisitos-*.txt")):
        _, plat_a, plat_b, variante = f.stem.split("-")
        locks.append(
            {"plataforma": f"{plat_a}-{plat_b}", "variante": variante, "url": f"{base}/{f.name}", "sha256": sha(f)}
        )
    peca = {
        "id": "busca",
        "titulo": "Busca por sentido",
        "versao": versao,
        "contrato": "alice.busca/1",
        "fonte": f"github.com/{repo}",
        "descricao": "Acha lembranças pelo sentido, não só pelas palavras. Roda na placa de vídeo, no chip da "
        "Apple ou no processador; nada sai do computador.",
        "pacotes": [{"plataforma": "todas", "url": f"{base}/{roda.name}", "sha256": sha(roda)}],
        "runtime": {"tipo": "python", "versao": "3.13"},
        "requisitos_python": locks,
        "baixar": json.loads((dist / "baixar.json").read_text(encoding="utf-8")),
        "requisitos": {"placa": "opcional", "disco_gb": 4},
        "portas": {"porta": 8765},
        "execucao": {
            "comando": [
                "{python}",
                "-m",
                "alice_busca",
                "--porta",
                "{porta}",
                "--token-arquivo",
                "{token_arquivo}",
                "--embedding",
                "{modelo.Qwen3-Embedding-0.6B}",
                "--rerank",
                "{modelo.bge-reranker-v2-m3}",
                "--onde",
                "{config.onde}",
            ],  # fmt: skip
            "ambiente": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
        },
        "saude": {"http": "/saude"},
        "espera_segundos": 180,
        "config": {"onde": {"padrao": "auto", "opcoes": ["auto", "placa", "processador"]}},
        "alice_minima": "0.1.0",
    }
    print(json.dumps(peca, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

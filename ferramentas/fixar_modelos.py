"""Monta o bloco ``baixar`` do manifesto: cada modelo numa revisão fixa, arquivo por arquivo, com sha256 e tamanho.

    python ferramentas/fixar_modelos.py > baixar.json

Usa a API do Hugging Face: arquivos grandes (LFS) já vêm com o sha256; os pequenos são baixados e conferidos
aqui. Só entram os arquivos que o transformers usa para carregar o modelo (pesos em safetensors, config e
tokenizador), nunca ONNX, formatos de outros programas nem o README.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request

MODELOS = [
    {"nome": "Qwen3-Embedding-0.6B", "repo": "Qwen/Qwen3-Embedding-0.6B"},
    {"nome": "bge-reranker-v2-m3", "repo": "BAAI/bge-reranker-v2-m3"},
]
USADOS = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "added_tokens.json",
)


def _json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (https fixo do Hugging Face)
        return json.load(r)


def fixar(nome: str, repo: str) -> dict:
    info = _json(f"https://huggingface.co/api/models/{repo}?blobs=true")
    revisao = info["sha"]
    arquivos = []
    for s in info["siblings"]:
        caminho = s["rfilename"]
        if caminho not in USADOS:
            continue
        lfs = s.get("lfs")
        if lfs:
            sha, tamanho = lfs["sha256"], lfs["size"]
        else:
            url = f"https://huggingface.co/{repo}/resolve/{revisao}/{caminho}"
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310
                dados = r.read()
            sha, tamanho = hashlib.sha256(dados).hexdigest(), len(dados)
        arquivos.append({"caminho": caminho, "sha256": sha, "tamanho": tamanho})
    if not any(a["caminho"] == "model.safetensors" for a in arquivos):
        sys.exit(f"{repo}: sem model.safetensors na revisão {revisao}")
    return {"nome": nome, "origem": "huggingface", "repo": repo, "revisao": revisao, "arquivos": arquivos}


def main() -> None:
    print(json.dumps([fixar(**m) for m in MODELOS], indent=2))


if __name__ == "__main__":
    main()

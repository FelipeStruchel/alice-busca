"""Gera os locks com hash de ``requisitos/modelos.in`` para cada sistema e variante, com o ``uv pip compile``.

    python ferramentas/travar.py saida/

Cada lock sai como ``requisitos-<plataforma>-<variante>.txt`` e entra no release; o catálogo aponta para ele
com o sha256, e a Alice instala com ``--require-hashes``. Os nomes de plataforma são os da Alice.

- **placa**: no Linux, o torch do PyPI já traz o CUDA; no Windows, o do índice CUDA do PyTorch; no Mac com chip
  da Apple, o do PyPI, que usa o chip (MPS).
- **processador**: no Linux e no Windows, o do índice só de processador do PyTorch (bem menor); no Mac, o mesmo
  do PyPI.

O Mac Intel não tem torch novo (o PyTorch parou de publicar para ele): lá a busca neste PC não é oferecida, e a
Voyage vem marcada.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CPU = "cpu"
CUDA = "cuda"  # o primeiro destes índices que tiver a versão fixada do torch (RTX 50 pede CUDA 12.8 ou mais novo)
CUDAS = ("cu132", "cu131", "cu130", "cu129", "cu128")

# plataforma da Alice -> (plataforma do uv, {variante: índice extra do torch ou None})
ALVOS = {
    "linux-x64": ("x86_64-manylinux_2_28", {"placa": None, "processador": CPU}),
    "linux-arm64": ("aarch64-manylinux_2_28", {"processador": CPU}),
    "win-x64": ("x86_64-pc-windows-msvc", {"placa": CUDA, "processador": CPU}),
    "darwin-arm64": ("aarch64-apple-darwin", {"placa": None, "processador": None}),
}


def main() -> int:
    saida = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    saida.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv") or sys.exit("preciso do uv")
    for plat, (alvo, variantes) in ALVOS.items():
        for variante, indice in variantes.items():
            arq = saida / f"requisitos-{plat}-{variante}.txt"
            rotulos = CUDAS if indice == CUDA else (("cpu",) if indice else (None,))
            for i, rotulo in enumerate(rotulos):
                if compilar(uv, plat, alvo, variante, rotulo, arq, saida, ultimo=i == len(rotulos) - 1):
                    break
    return 0


def compilar(uv: str, plat: str, alvo: str, variante: str, rotulo: str | None, arq: Path, saida: Path, ultimo: bool):
    """Um lock. Com ``rotulo``, o torch vem do índice do PyTorch com esse build (``+cpu``, ``+cu130``...), para
    nunca cair no do PyPI."""
    entrada = RAIZ / "requisitos" / "modelos.in"
    if rotulo:
        texto = entrada.read_text(encoding="utf-8")
        versao = re.search(r"^torch==([\d.]+)$", texto, re.M).group(1)
        entrada = saida / f"modelos-{rotulo}.in"
        entrada.write_text(texto.replace(f"torch=={versao}", f"torch=={versao}+{rotulo}"), "utf-8")
    cmd = [
        uv, "pip", "compile", str(entrada), "--generate-hashes",
        "--python-version", "3.13", "--python-platform", alvo, "--no-header", "--quiet", "-o", str(arq),
    ]  # fmt: skip
    if rotulo:
        # O torch vem só do índice do PyTorch; o resto, do PyPI. O lock leva os dois endereços
        # (--emit-index-url), porque quem instala (a Alice) só tem o lock.
        cmd += [
            "--emit-index-url",
            "--index",
            f"pytorch=https://download.pytorch.org/whl/{rotulo}",
            "--index-strategy",
            "unsafe-best-match",
        ]
    print(f"{plat} {variante}: {' '.join(cmd[2:])}", flush=True)
    # O torch do Mac é para macOS 14 em diante; o uv parte do 13 se ninguém disser.
    env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "14.0"}
    r = subprocess.run(cmd, env=env, check=False)  # noqa: S603
    if r.returncode != 0 and ultimo:
        sys.exit(f"{plat} {variante}: nenhum índice serviu")
    return r.returncode == 0

    return 0


if __name__ == "__main__":
    sys.exit(main())

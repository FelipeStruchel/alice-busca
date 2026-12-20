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
CPU = "https://download.pytorch.org/whl/cpu"
CUDA = "https://download.pytorch.org/whl/cu130"  # placas RTX 50 (Blackwell) pedem CUDA 12.8 ou mais novo
# O rótulo do build no índice do PyTorch: o lock pede o torch com ele, para nunca cair no do PyPI.
ROTULO = {CPU: "cpu", CUDA: "cu130"}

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
            entrada = RAIZ / "requisitos" / "modelos.in"
            if indice:
                texto = entrada.read_text(encoding="utf-8")
                versao = re.search(r"^torch==([\d.]+)$", texto, re.M).group(1)
                entrada = saida / f"modelos-{ROTULO[indice]}.in"
                entrada.write_text(texto.replace(f"torch=={versao}", f"torch=={versao}+{ROTULO[indice]}"), "utf-8")
            cmd = [
                uv, "pip", "compile", str(entrada), "--generate-hashes",
                "--python-version", "3.13", "--python-platform", alvo, "--no-header", "--quiet", "-o", str(arq),
            ]  # fmt: skip
            if indice:
                # O torch vem só do índice do PyTorch; o resto, do PyPI.
                cmd += ["--index", f"pytorch={indice}", "--index-strategy", "unsafe-best-match"]
            print(f"{plat} {variante}: {' '.join(cmd[2:])}", flush=True)
            # O torch do Mac é para macOS 14 em diante; o uv parte do 13 se ninguém disser.
            env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "14.0"}
            subprocess.run(cmd, check=True, env=env)  # noqa: S603
    return 0


if __name__ == "__main__":
    sys.exit(main())

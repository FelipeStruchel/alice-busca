"""Os motores da busca: o de verdade (Qwen3-Embedding e bge-reranker-v2-m3 pelo transformers) e um falso.

O motor de verdade escolhe onde roda: placa NVIDIA (CUDA, meia precisão), chip da Apple (MPS) ou processador.
No processador, os dois modelos passam para int8 (quantização dinâmica das camadas lineares). O teste da Ariadne
mostrou que o embedding em int8 dá o mesmo resultado do modelo inteiro na placa (cosseno 0,9996); o rerank no
processador é o que pesa, e o servidor limita quantos trechos ele recebe (ver ``servidor.LimitesProcessador``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)


class Motor(Protocol):
    modelo: str
    onde: str  # placa, apple ou processador

    def embed(self, textos: list[str]) -> list[list[float]]: ...

    def rerank(self, pergunta: str, passagens: list[str]) -> list[float]:
        """Uma nota de 0 a 1 por passagem, na mesma ordem."""


def normalizar(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


# --------------------------------------------------------------------------------------------- falso


def _sem_acento(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


def _trigramas(texto: str) -> list[str]:
    grams: list[str] = []
    for p in re.findall(r"\w+", _sem_acento(texto)):
        if len(p) >= 3:
            p = f"#{p}#"
            grams += [p[i : i + 3] for i in range(len(p) - 2)]
    return grams


class MotorFalso:
    """Sem modelo: vetores por trigramas de letras, iguais aos do ``ServicoFalso`` do núcleo. Para testes e para
    o teste de máquina limpa, que não baixa modelo."""

    modelo = "falso-trigramas"
    onde = "processador"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vetor(self, texto: str) -> list[float]:
        v = [0.0] * self.dim
        for g in _trigramas(texto):
            v[int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "big") % self.dim] += 1.0
        return normalizar(v)

    def embed(self, textos: list[str]) -> list[list[float]]:
        return [self._vetor(t) for t in textos]

    def rerank(self, pergunta: str, passagens: list[str]) -> list[float]:
        q = self._vetor(pergunta)
        return [max(0.0, sum(a * b for a, b in zip(q, self._vetor(p), strict=True))) for p in passagens]


# --------------------------------------------------------------------------------------------- de verdade


def dispositivo(onde: str = "auto") -> str:
    """cuda, mps ou cpu. ``processador`` força a cpu; ``placa`` falha se não houver placa nem chip da Apple."""
    import torch

    if onde == "processador":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if onde == "placa":
        raise RuntimeError("pedi a placa de vídeo, mas este computador não tem uma que o PyTorch use")
    return "cpu"


def _quantizar(modelo):  # noqa: ANN001, ANN202
    import torch

    try:
        return torch.ao.quantization.quantize_dynamic(modelo, {torch.nn.Linear}, dtype=torch.qint8)
    except (AttributeError, RuntimeError) as e:  # PyTorch sem o motor de int8 nesta máquina
        log.warning("não deu para passar o modelo para int8 (%s); segue no tamanho normal", e)
        return modelo


PRECISOES = ("auto", "int8", "fp32", "bf16")


def precisao_no_processador(pedida: str = "auto") -> str:
    """int8, fp32 ou bf16 para o processador. ``auto`` é a que a medição mostrou ser a mais rápida aqui."""
    if pedida not in PRECISOES:
        raise ValueError(f"precisão desconhecida: {pedida}")
    return "int8" if pedida == "auto" else pedida


def _no_processador(modelo, precisao: str):  # noqa: ANN001, ANN202
    import torch

    if precisao == "int8":
        return _quantizar(modelo)
    if precisao == "bf16":
        return modelo.to(torch.bfloat16)
    return modelo


def sobre_o_torch() -> dict:
    """O que explica o tempo no processador: versão, motor de int8, núcleos usados e bibliotecas de conta."""
    import torch

    cfg = torch.__config__.show()
    return {
        "torch": torch.__version__,
        "motor_int8": torch.backends.quantized.engine,
        "motores_int8": list(torch.backends.quantized.supported_engines),
        "nucleos_torch": torch.get_num_threads(),
        "mkl": torch.backends.mkl.is_available(),
        "mkldnn": torch.backends.mkldnn.is_available(),
        "openmp": "OpenMP" in torch.__config__.parallel_info(),
        "blas": next((linha.strip() for linha in cfg.splitlines() if "BLAS_INFO" in linha), ""),
    }


class MotorTransformers:
    def __init__(
        self,
        pasta_embed: Path,
        pasta_rerank: Path | None,
        *,
        onde: str = "auto",
        nucleos: int | None = None,
        max_tokens_processador: int = 512,
        precisao: str = "auto",
    ):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        if nucleos:
            torch.set_num_threads(nucleos)
        self.torch = torch
        self.dev = dispositivo(onde)
        self.onde = {"cuda": "placa", "mps": "apple", "cpu": "processador"}[self.dev]
        meia = self.dev in ("cuda", "mps")
        tipo = torch.float16 if meia else torch.float32
        self.max_tokens = 8192 if meia else max_tokens_processador
        self.precisao = "fp16" if meia else precisao_no_processador(precisao)
        self.modelo = Path(pasta_embed).name
        self.tok_embed = AutoTokenizer.from_pretrained(pasta_embed, padding_side="left", local_files_only=True)
        m = AutoModel.from_pretrained(pasta_embed, dtype=tipo, local_files_only=True).eval()
        self.m_embed = m.to(self.dev) if meia else _no_processador(m, self.precisao)
        self.tok_rerank = self.m_rerank = None
        if pasta_rerank is not None:
            self.tok_rerank = AutoTokenizer.from_pretrained(pasta_rerank, local_files_only=True)
            r = AutoModelForSequenceClassification.from_pretrained(
                pasta_rerank, dtype=tipo, local_files_only=True
            ).eval()
            self.m_rerank = r.to(self.dev) if meia else _no_processador(r, self.precisao)

    def embed(self, textos: list[str]) -> list[list[float]]:
        torch = self.torch
        lote = self.tok_embed(textos, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt")
        lote = {k: v.to(self.dev) for k, v in lote.items()}
        with torch.inference_mode():
            saida = self.m_embed(**lote).last_hidden_state
        # Qwen3-Embedding: o vetor é o do último token (o preenchimento é à esquerda).
        vetores = torch.nn.functional.normalize(saida[:, -1].float(), p=2, dim=1)
        return vetores.cpu().tolist()

    def rerank(self, pergunta: str, passagens: list[str]) -> list[float]:
        if self.m_rerank is None:
            raise RuntimeError("rerank desligado nesta peça")
        torch = self.torch
        pares = [[pergunta, p] for p in passagens]
        lote = self.tok_rerank(pares, padding=True, truncation=True, max_length=512, return_tensors="pt")
        lote = {k: v.to(self.dev) for k, v in lote.items()}
        with torch.inference_mode():
            notas = self.m_rerank(**lote).logits.view(-1).float()
        return torch.sigmoid(notas).cpu().tolist()

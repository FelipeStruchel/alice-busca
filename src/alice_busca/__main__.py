"""``python -m alice_busca``: sobe a peça (a Alice chama assim, pelo manifesto) ou mede este computador.

    python -m alice_busca --porta 8765 --token-arquivo T --embedding PASTA --rerank PASTA [--onde auto]
    python -m alice_busca medir --embedding PASTA --rerank PASTA --onde processador --nucleos 4

``--motor falso`` troca os modelos por vetores de trigramas, para testar sem baixar nada.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
from pathlib import Path

from .motores import Motor, MotorFalso
from .servidor import LimitesProcessador, Peca, notas_limitadas, servir


def _motor(a: argparse.Namespace) -> Motor:
    if a.motor == "falso":
        return MotorFalso()
    from .motores import MotorTransformers

    if not a.embedding:
        sys.exit("falta --embedding (a pasta do modelo de embedding)")
    return MotorTransformers(a.embedding, a.rerank, onde=a.onde, nucleos=a.nucleos, precisao=a.precisao)


def _comum(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--embedding", type=Path, help="pasta do modelo de embedding (Qwen3-Embedding)")
    ap.add_argument("--rerank", type=Path, help="pasta do modelo de rerank (bge-reranker-v2-m3)")
    ap.add_argument("--onde", default="auto", choices=["auto", "placa", "processador"])
    ap.add_argument("--nucleos", type=int, help="quantos núcleos do processador usar")
    ap.add_argument("--motor", default="transformers", choices=["transformers", "falso"])
    ap.add_argument(
        "--precisao", default="auto", choices=["auto", "int8", "fp32", "bf16"], help="no processador (auto: a medida)"
    )


def medir(a: argparse.Namespace) -> int:
    """Tempos de uma busca com 0, 10, 15, 20 e 40 candidatos: o embedding de uma pergunta e o rerank."""
    t = time.perf_counter()
    motor = _motor(a)
    carga = time.perf_counter() - t
    pergunta = "quando é a consulta do dentista e quem leva o carro na revisão?"
    trecho = (
        "Combinamos na conversa da família que a revisão do carro fica para sexta, e o dentista mudou o horário "
        "da consulta para depois do almoço por causa da agenda da clínica. "
    )
    motor.embed(["aquecer"])
    motor.rerank("aquecer", [trecho])
    saida: dict = {
        "onde": motor.onde,
        "precisao": getattr(motor, "precisao", "falso"),
        "nucleos": a.nucleos,
        "carregar_s": round(carga, 2),
        "rerank": {},
    }
    if a.motor != "falso":
        from .motores import sobre_o_torch

        saida["torch"] = sobre_o_torch()
    t = time.perf_counter()
    for _ in range(3):
        motor.embed([pergunta])
    saida["embedding_pergunta_s"] = round((time.perf_counter() - t) / 3, 4)
    t = time.perf_counter()
    motor.embed([trecho * 2] * 8)
    saida["embedding_trecho_s"] = round((time.perf_counter() - t) / 8, 4)
    for n in a.candidatos:
        t = time.perf_counter()
        if n:
            motor.rerank(pergunta, [f"{i}. {trecho * 3}" for i in range(n)])
        saida["rerank"][str(n)] = round(time.perf_counter() - t, 4)
    print(json.dumps(saida))
    return 0


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["medir"]:
        ap = argparse.ArgumentParser(prog="alice-busca medir")
        _comum(ap)
        ap.add_argument("--candidatos", type=lambda s: [int(x) for x in s.split(",")], default=[0, 10, 15, 20, 40])
        sys.exit(medir(ap.parse_args(argv[1:])))
    ap = argparse.ArgumentParser(prog="alice-busca", description="Peça de busca por sentido da Alice.")
    _comum(ap)
    ap.add_argument("--porta", type=int, required=True)
    ap.add_argument("--token-arquivo", type=Path, required=True)
    ap.add_argument("--rerank-max", type=int, default=LimitesProcessador.rerank_max)
    ap.add_argument("--teto", type=float, default=LimitesProcessador.teto_s, help="segundos de rerank no processador")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = a.token_arquivo.read_text(encoding="utf-8").strip()
    if len(token) < 16:
        sys.exit("o token da peça está vazio ou curto demais")
    motor = _motor(a)
    peca = Peca(motor, token, limites=LimitesProcessador(rerank_max=a.rerank_max, teto_s=a.teto))
    servidor = servir(peca, a.porta)
    logging.info("alice-busca %s em 127.0.0.1:%s (%s, %s)", peca.saude()["versao"], a.porta, motor.modelo, motor.onde)
    with contextlib.suppress(KeyboardInterrupt):
        servidor.serve_forever()


__all__ = ["main", "notas_limitadas"]

if __name__ == "__main__":
    main()

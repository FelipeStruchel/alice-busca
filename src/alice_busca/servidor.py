"""O servidor HTTP da peça, no contrato ``alice.busca/1`` (o mesmo formato que o núcleo da Alice já fala):

    POST /embed   {"textos": [...], "tipo": "documento" | "consulta", "instrucao"?: "..."} -> {"vetores": [[...]]}
    POST /rerank  {"pergunta": "...", "passagens": [...]}                                  -> {"notas": [0..1]}
    GET  /saude                                          -> {"contrato", "versao", "modelo", "onde", "rerank_max"}

Sempre com ``Authorization: Bearer <token>``, o token que a Alice gera para esta peça. Escuta só em 127.0.0.1.
Uma chamada ao modelo por vez (a placa não ganha nada com duas e o processador perde).

No processador, o rerank recebe só os melhores trechos do vetor (os primeiros que chegam, até ``rerank_max``),
cada um cortado num tamanho máximo, e tem um teto de tempo: se o teto estoura, fica a ordem do vetor. Os trechos
que ficam de fora recebem notas abaixo de todas as calculadas, na ordem em que vieram, para a ordem nunca virar.
"""

from __future__ import annotations

import hmac
import json
import logging
import socketserver
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import __version__
from .motores import Motor

log = logging.getLogger(__name__)
CONTRATO = "alice.busca/1"
INSTRUCAO_PADRAO = (
    "Dada uma pergunta ou mensagem do usuário, recupere as lembranças de conversas passadas com ele que ajudam a "
    "responder"
)
MAX_CORPO = 16 * 1024 * 1024


@dataclass
class LimitesProcessador:
    rerank_max: int = 15  # proposta do desenho; sai da medição do alice-avaliar no processador
    max_caracteres: int = 2000
    teto_s: float = 3.0


def formatar_consulta(texto: str, instrucao: str) -> str:
    return f"Instruct: {instrucao}\nQuery:{texto}"


def notas_limitadas(
    motor: Motor, pergunta: str, passagens: list[str], lim: LimitesProcessador | None
) -> tuple[list[float], dict[str, Any]]:
    """O rerank com os limites do processador (``lim``) ou sem limite nenhum (``None``, na placa)."""
    if lim is None or not passagens:
        return motor.rerank(pergunta, passagens), {}
    n = min(len(passagens), lim.rerank_max)
    cortadas = [p[: lim.max_caracteres] for p in passagens[:n]]
    t0 = time.monotonic()
    notas: list[float] = []
    lote = 5
    for i in range(0, n, lote):
        if notas and time.monotonic() - t0 > lim.teto_s:
            break
        notas += motor.rerank(pergunta, cortadas[i : i + lote])
    info = {"reordenados": len(notas), "de": len(passagens)}
    if len(notas) < n:  # o teto estourou: fica a ordem do vetor
        info["teto_estourou"] = True
        notas = []
    piso = min(notas) if notas else 1.0
    resto = len(passagens) - len(notas)
    # Abaixo de todas as calculadas, decrescendo na ordem em que vieram (ordem do vetor). Com piso 0, a cauda
    # fica levemente negativa: continua abaixo, sem empatar.
    passo = max(piso, 1e-3) / (resto + 1)
    cauda = [piso - (i + 1) * passo for i in range(resto)]
    return notas + cauda, info


class Peca:
    def __init__(self, motor: Motor, token: str, *, limites: LimitesProcessador | None = None):
        self.motor = motor
        self.token = token
        self.limites = limites if motor.onde == "processador" else None
        self.trava = threading.Lock()

    def saude(self) -> dict[str, Any]:
        return {
            "contrato": CONTRATO,
            "versao": __version__,
            "modelo": self.motor.modelo,
            "onde": self.motor.onde,
            "rerank_max": self.limites.rerank_max if self.limites else None,
        }

    def embed(self, corpo: dict[str, Any]) -> dict[str, Any]:
        textos = corpo.get("textos")
        if not isinstance(textos, list) or not all(isinstance(t, str) for t in textos):
            raise ValueError("textos: lista de textos")
        if corpo.get("tipo", "documento") == "consulta":
            instr = corpo.get("instrucao") or INSTRUCAO_PADRAO
            textos = [formatar_consulta(t, instr) for t in textos]
        with self.trava:
            return {"vetores": self.motor.embed(textos) if textos else []}

    def rerank(self, corpo: dict[str, Any]) -> dict[str, Any]:
        pergunta, passagens = corpo.get("pergunta"), corpo.get("passagens")
        if not isinstance(pergunta, str) or not isinstance(passagens, list):
            raise ValueError("pergunta e passagens")
        with self.trava:
            notas, info = notas_limitadas(self.motor, pergunta, [str(p) for p in passagens], self.limites)
        return {"notas": notas, **info}


def _handler(peca: Peca) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        server_version = "alice-busca"

        def _autorizado(self) -> bool:
            dado = self.headers.get("Authorization", "")
            if hmac.compare_digest(dado.encode(), f"Bearer {peca.token}".encode()):
                return True
            self._responder(401, {"erro": "token"})
            return False

        def _responder(self, codigo: int, obj: dict[str, Any]) -> None:
            b = json.dumps(obj).encode()
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:  # noqa: N802
            if not self._autorizado():
                return
            if self.path == "/saude":
                self._responder(200, peca.saude())
            else:
                self._responder(404, {"erro": "rota"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._autorizado():
                return
            tamanho = int(self.headers.get("Content-Length") or 0)
            if tamanho > MAX_CORPO:
                self._responder(413, {"erro": "pedido grande demais"})
                return
            try:
                corpo = json.loads(self.rfile.read(tamanho) or b"{}")
                if self.path == "/embed":
                    self._responder(200, peca.embed(corpo))
                elif self.path == "/rerank":
                    self._responder(200, peca.rerank(corpo))
                else:
                    self._responder(404, {"erro": "rota"})
            except ValueError as e:
                self._responder(400, {"erro": str(e)})
            except Exception:  # noqa: BLE001 (o erro vai para o log da peça, nunca o texto pedido)
                log.exception("falha no %s", self.path)
                self._responder(500, {"erro": "falha no modelo"})

        def log_message(self, *_a: Any) -> None:  # os textos pedidos são memória: nada de log por pedido
            return

    return H


class _Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # O HTTPServer pergunta o nome da máquina (getfqdn) ao abrir a porta; no Mac isso pode levar dezenas de
        # segundos. A peça só escuta em 127.0.0.1, então o nome não serve para nada.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


def servir(peca: Peca, porta: int) -> ThreadingHTTPServer:
    return _Servidor(("127.0.0.1", porta), _handler(peca))

import json
import threading
import urllib.error
import urllib.request

import pytest

from alice_busca.motores import MotorFalso
from alice_busca.servidor import CONTRATO, LimitesProcessador, Peca, notas_limitadas, servir

TOKEN = "token-de-teste-com-tamanho"


@pytest.fixture
def url():
    s = servir(Peca(MotorFalso(), TOKEN, limites=LimitesProcessador(rerank_max=3)), 0)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()


def pedir(url, caminho, corpo=None, token=TOKEN):
    dados = json.dumps(corpo).encode() if corpo is not None else None
    req = urllib.request.Request(url + caminho, data=dados, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_saude_diz_o_contrato(url):
    s = pedir(url, "/saude")
    assert s["contrato"] == CONTRATO and s["onde"] == "processador" and s["rerank_max"] == 3


def test_sem_token_nao_entra(url):
    with pytest.raises(urllib.error.HTTPError) as e:
        pedir(url, "/saude", token="outro")
    assert e.value.code == 401


def test_embed_e_rerank(url):
    v = pedir(url, "/embed", {"textos": ["revisão do carro", "dentista"], "tipo": "documento"})["vetores"]
    assert len(v) == 2 and abs(sum(x * x for x in v[0]) - 1) < 1e-6
    r = pedir(url, "/rerank", {"pergunta": "carro", "passagens": ["o carro", "bolo", "o carro na revisão", "x", "y"]})
    assert len(r["notas"]) == 5 and r["reordenados"] == 3


def test_pedido_ruim_e_400(url):
    with pytest.raises(urllib.error.HTTPError) as e:
        pedir(url, "/embed", {"textos": "não é lista"})
    assert e.value.code == 400


def test_no_processador_a_cauda_fica_abaixo_e_na_ordem():
    notas, info = notas_limitadas(
        MotorFalso(), "carro", ["carro", "carro vermelho", "bolo", "a", "b", "c"], LimitesProcessador(rerank_max=3)
    )
    assert info == {"reordenados": 3, "de": 6}
    assert max(notas[3:]) < min(notas[:3])
    assert notas[3] > notas[4] > notas[5]


def test_teto_estourado_fica_a_ordem_do_vetor():
    class Lento(MotorFalso):
        def rerank(self, pergunta, passagens):
            import time

            time.sleep(0.05)
            return super().rerank(pergunta, passagens)

    notas, info = notas_limitadas(
        Lento(), "carro", [f"trecho {i}" for i in range(15)], LimitesProcessador(rerank_max=15, teto_s=0.01)
    )
    assert info["teto_estourou"]
    assert notas == sorted(notas, reverse=True)


def test_na_placa_sem_limite():
    m = MotorFalso()
    m.onde = "placa"
    assert Peca(m, TOKEN, limites=LimitesProcessador()).limites is None


def test_consulta_leva_a_instrucao():
    m = MotorFalso()
    vistos = []
    m.embed = lambda t: vistos.extend(t) or [[0.0]] * len(t)
    Peca(m, TOKEN).embed({"textos": ["oi"], "tipo": "consulta", "instrucao": "Ache"})
    assert vistos == ["Instruct: Ache\nQuery:oi"]


def test_precisao_no_processador(monkeypatch):
    from alice_busca import motores

    monkeypatch.setattr(motores, "_arm", lambda: False)
    monkeypatch.setattr(motores, "_bf16_direto", lambda: True)
    assert motores.precisao_no_processador() == "bf16"
    monkeypatch.setattr(motores, "_bf16_direto", lambda: False)
    assert motores.precisao_no_processador() == "int8"
    monkeypatch.setattr(motores, "_arm", lambda: True)
    assert motores.precisao_no_processador() == "fp32"
    assert motores.precisao_no_processador("int8") == "int8"
    import pytest

    with pytest.raises(ValueError):
        motores.precisao_no_processador("fp8")

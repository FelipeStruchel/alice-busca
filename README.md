# alice-busca

A peça de busca por sentido da [Alice](https://github.com/FelipeStruchel/alice): acha lembranças pelo sentido,
não só pelas palavras. Roda neste computador, na placa de vídeo (NVIDIA), no chip da Apple ou no processador, e
nada sai dele.

Ninguém instala esta peça à mão: a Alice acha ela no catálogo assinado
([alice-conectores](https://github.com/FelipeStruchel/alice-conectores)), baixa, confere o hash de cada arquivo e
liga sozinha (etapa 7b, `docs/pecas.md` no repositório da Alice).

## O que ela faz

Um servidor HTTP em `127.0.0.1`, no contrato `alice.busca/1`, o mesmo formato que o núcleo já fala:

| Rota | Pedido | Resposta |
| --- | --- | --- |
| `POST /embed` | `{"textos": [...], "tipo": "documento" \| "consulta", "instrucao"?}` | `{"vetores": [[...]]}` (normalizados) |
| `POST /rerank` | `{"pergunta": "...", "passagens": [...]}` | `{"notas": [0..1]}` |
| `GET /saude` | | `{"contrato", "versao", "modelo", "onde", "rerank_max"}` |

Sempre com `Authorization: Bearer <token>`, o token que a Alice gera para esta peça. Uma chamada ao modelo por
vez. Os textos pedidos são memória de alguém: o servidor não registra nenhum pedido no log.

Modelos: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) e
[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), numa revisão fixa, arquivo por arquivo com
sha256 (`ferramentas/fixar_modelos.py`).

## Placa, chip da Apple ou processador

| Onde | Como roda |
| --- | --- |
| Placa NVIDIA | CUDA, meia precisão, sem limite no rerank. |
| Chip da Apple (M1 em diante) | MPS, meia precisão. |
| Processador | Os dois modelos na precisão mais rápida para o processador: bf16 onde ele faz bf16 direto (AMX ou AVX-512 BF16), fp32 no ARM e int8 no resto (`--precisao` força uma). O rerank recebe só os 15 melhores do vetor, cada trecho cortado em 2000 caracteres, com um teto de 3 s: se o teto estoura, fica a ordem do vetor. |

`--onde auto` (o padrão) escolhe sozinho; `placa` e `processador` forçam. O Mac Intel não tem PyTorch novo, então
lá a Alice oferece a Voyage no lugar.

`python -m alice_busca medir --onde processador --nucleos 2 --embedding ... --rerank ...` mede o tempo do
embedding e do rerank com 0, 10, 15, 20 e 40 trechos. É a base dos limiares de "Não recomendado para este
computador" da Alice; o workflow "Modelos de verdade no processador" mede nos runners do GitHub toda noite.

## Release

Numa tag `v*`, o workflow de release publica a roda Python, os locks com hash por sistema e variante
(`ferramentas/travar.py`: no Linux e no Windows, o PyTorch só de processador ou o com CUDA; no Mac, o do PyPI)
e o `peca.json` pronto para o catálogo. Esse arquivo vai para `pecas/busca/peca.json` do `alice-conectores`
num PR, e o catálogo é assinado lá.

## Desenvolver

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q                      # motor falso, sem baixar modelo
.venv/bin/python -m alice_busca --motor falso --porta 8765 --token-arquivo token.txt
```

Para a Alice usar a sua cópia: `alice pecas pasta busca ~/caminho/do/alice-busca` (modo avançado).

## Licença

[PolyForm Noncommercial 1.0.0](LICENSE.md).

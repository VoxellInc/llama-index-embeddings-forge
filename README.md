# llama-index-embeddings-forge

LlamaIndex embeddings for [**Voxell Forge**](https://voxell.ai/forge/), Voxell's OpenAI-compatible text-embedding and retrieval platform.

Voxell's Ingot-8B-R3 ranks #1 for English on the public MTEB leaderboard (English v2), with a 75.98
mean task score across 41 tasks. See the [model card](https://huggingface.co/JCorners/Ingot-8B-R3).

## Retrieval, measured on public documents

Voxell publishes a retrieval receipt for each of four public corpora: 7,817 documents and 980,885
passages in total. Each corpus has 200 questions (800 in all), measured 2026-10-05.

| Corpus | Documents | First result answers the question | An answer in the top three |
| ------ | --------: | --------------------------------: | -------------------------: |
| SEC filings | 2,010 | 91% | 95% |
| USPTO patents | 4,008 | 86.5% | 91.5% |
| NASA technical reports | 1,210 | 67% | 78% |
| arXiv technical papers | 589 | 86.5% | 96% |
| All four | 7,817 | 83% | 90% |

The right document is in the top ten for 95% of the questions. With two-stage `Max` neural
reranking, Voxell Forge reaches `0.8849 nDCG@10` and `75.93% Strict@1`.

What these numbers are: the questions were written by a model from the documents, and each result
was judged against the passage text. That is easier than a test set written by people. They measure
the hosted retrieval pipeline, of which embedding is one step. This package gives LlamaIndex the
embeddings. The receipts, with sample questions including misses, are at
[voxell.ai/retrieval](https://voxell.ai/retrieval/).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0` forever (free tier, rate-limited, default, MRL `256..1024`) |
| `pro` | 2560 | `$0.25/1M` tokens (Matryoshka `256..2560`) |

Matryoshka (MRL) dimensions are re-normalized server-side, so a shorter `dimensions` value is a
unit-norm prefix of the full vector, yielding a smaller index with minimal quality loss. Forge logs
request metadata only (model, tokens, latency), never your text or vectors.

## Install

```bash
pip install llama-index-embeddings-forge
```

## Usage

```python
from llama_index.embeddings.forge import ForgeEmbedding

# FORGE_API_KEY is read from the environment; or pass api_key=...
embed_model = ForgeEmbedding(model="turbo")

vector = embed_model.get_text_embedding("the quick brown fox")
query = embed_model.get_query_embedding("fast animal")
batch = embed_model.get_text_embedding_batch(["doc one", "doc two"])
```

### As the global embed model

```python
from llama_index.core import Settings, VectorStoreIndex, Document
from llama_index.embeddings.forge import ForgeEmbedding

Settings.embed_model = ForgeEmbedding(model="pro")
index = VectorStoreIndex.from_documents([Document(text="hello world")])
```

### Async

```python
vec = await embed_model.aget_text_embedding("doc")
q = await embed_model.aget_query_embedding("a search query")
```

### Matryoshka (shorter vectors)

```python
embed_model = ForgeEmbedding(model="pro", dimensions=512)  # re-normalized 512-d vectors
```

## Configuration

| Arg | Default | Notes |
| --- | ------- | ----- |
| `model` | `"turbo"` | `turbo` (`1024d`, free forever) or `pro` (`2560d` MRL) |
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256` or `512` |
| `timeout` | `30.0` | seconds |

## Documentation, Benchmarks & Zero-Install MCP

- **Voxell Forge Overview:** [https://voxell.ai/forge/](https://voxell.ai/forge/)
- **Pricing & Forge Local Sovereign VPC (`< 14 GB` single GPU):** [https://voxell.ai/pricing/](https://voxell.ai/pricing/)
- **LLM Technical Authority Map (`/llms.txt`):** [https://voxell.ai/llms.txt](https://voxell.ai/llms.txt)
- **Zero-Install Remote HTTP MCP (`forge_xray_audit` & `forge_bakeoff_compare`):** [https://api.voxell.ai/mcp/try](https://api.voxell.ai/mcp/try) (stdio package: [`@voxell/forge-mcp`](https://github.com/VoxellInc/forge-mcp))
- **Migrate from OpenAI `text-embedding-3-large`:** [https://voxell.ai/compare/migrate-from-openai-text-embedding-3-large/](https://voxell.ai/compare/migrate-from-openai-text-embedding-3-large/)
- **Vertex AI Search vs Forge Sovereign VPC:** [https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/](https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/)

## License

MIT (c) Voxell, Inc.

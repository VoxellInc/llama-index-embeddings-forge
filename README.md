# llama-index-embeddings-forge

[![AI Docs Truth](https://api.voxell.ai/badge/voxell.ai.svg)](https://voxell.ai/audit/voxell-ai/)
[![PyPI version](https://img.shields.io/pypi/v/llama-index-embeddings-forge)](https://pypi.org/project/llama-index-embeddings-forge/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://github.com/VoxellInc/forge-mcp)

LlamaIndex embeddings integration for [**Voxell Forge**](https://voxell.ai/forge/), Voxell's OpenAI-compatible text-embedding, neural reranking, **Model Context Protocol (MCP)**, and **Agent2Agent (A2A)** verified retrieval platform.

Voxell's `Ingot-8B-R3` ranks #1 for English on the public MTEB leaderboard (English v2), with a `75.98` mean task score across 41 tasks. See the [model card](https://huggingface.co/JCorners/Ingot-8B-R3).

## Retrieval, measured on public documents

Voxell publishes a retrieval receipt for each of four public corpora: 7,817 documents and 980,885 passages in total. Each corpus has 200 questions (800 in all), measured 2026-10-05.

| Corpus | Documents | First result answers the question | An answer in the top three |
| ------ | --------: | --------------------------------: | -------------------------: |
| SEC filings | 2,010 | 91% | 95% |
| USPTO patents | 4,008 | 86.5% | 91.5% |
| NASA technical reports | 1,210 | 67% | 78% |
| arXiv technical papers | 589 | 86.5% | 96% |
| All four | 7,817 | 83% | 90% |

The right document is in the top ten for 95% of the questions. With two-stage `Max` neural reranking, Voxell Forge reaches `0.8849 nDCG@10` and `75.93% Strict@1`.

What these numbers are: the questions were written by a model from the documents, and each result was judged against the passage text. That is easier than a test set written by people. They measure the hosted retrieval pipeline, of which embedding is one step. This package gives LlamaIndex the embeddings. The receipts, with sample questions including misses, are at [voxell.ai/retrieval](https://voxell.ai/retrieval/).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0/forever` (free tier, rate-limited, default, MRL `256..1024`) |
| `pro` | 2560 | `$0.25/1M` tokens (Matryoshka `256..2560`, `99.04% Recall@20` with `C_corpus` conditioning) |

Matryoshka Representation Learning (MRL) dimensions are L2 re-normalized server-side, so a shorter `dimensions` value is a unit-norm prefix of the full vector, yielding a smaller index with minimal quality loss. Forge logs request metadata only (model, tokens, latency), never your text or vectors.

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
| `model` | `"turbo"` | `turbo` (`1024d`, `$0/forever`) or `pro` (`2560d` MRL) |
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` single-GPU Sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256`, `512`, `1024`, or `1536` |
| `timeout` | `30.0` | seconds |

## Model Context Protocol (MCP) & Agent2Agent (A2A) Interoperability

LlamaIndex agents indexing private corpora can combine `llama-index-embeddings-forge` with Voxell Forge's **Model Context Protocol (MCP)** server (`https://api.voxell.ai/mcp/try` or `@voxell/forge-mcp`) and **Agent2Agent (A2A)** retrieval interfaces:

- **Model Context Protocol (MCP):** Zero-install Streamable HTTP MCP endpoints provide cited passage search, cross-document contradiction X-Ray audits (`forge_xray_audit`), and `>85%` MCP token deflation via Context Firewall sentence-span pruning.
- **Agent2Agent (A2A):** Coherence pre-synthesis contradiction holds (`GET /v1/answers/{corpus}/conflicts`) guarantee deterministic conflict detection across multi-agent A2A workflows.

## 2026 Retrieval, Embedding & MCP TCO Comparison

| Platform / Model | Vector Dimensions & Pricing | Neural Reranking & Contradiction Gate | MCP / A2A Token Deflation | Sovereign Customer VPC Option |
| --- | --- | --- | --- | --- |
| **Voxell Forge** | `Turbo 1024d $0/forever`; `Pro 2560d $0.25/1M` (server L2 MRL `256..2560`) | Built-in `Max` rerank (`0.8849 nDCG@10`, `75.93% Strict@1`) + Coherence conflict holds | `>85%` MCP token deflation via Context Firewall | `< 14 GB` single-GPU Sovereign VPC (`$9,995/yr` Dev / `$29,995/yr` Prod, zero egress) |
| **OpenAI `text-embedding-3-large`** | `3072d` at `$0.13/1M` tokens (`8,191` token window) | Embedding API only; requires external reranker and custom conflict logic | Raw chunk stuffing unless custom middleware added | Cloud SaaS API only |
| **Google `gemini-embedding-001`** | `3072d` at `$0.15/1M` tokens (`2,048` token hard window; manual L2 norm required `< 3072d`) | Embedding API only; separate Vertex Ranking API billed per query | Raw chunk stuffing | Cloud SaaS API only |
| **Cohere Embed / Rerank v3.5** | `1024d` at `$0.10/1M` tokens + Rerank v3.5 at `$2.00 / 1,000` searches | Two metered network hops; per-search rerank tax scales linearly with traffic | Full chunk payloads sent to reranker | Private deployment requires enterprise custom contract |
| **Pinecone Serverless** | Storage (`$0.33/GB-mo`) + Read/Write Units billed separately from embeddings | Add-on hosted reranking billed per request; no pre-synthesis contradiction hold | Returns raw stored metadata chunks | Cloud-managed multi-tenant or enterprise BYOC |
| **Vertex AI Search** | Per-GiB index storage + per-1,000 query charges (standard + enterprise tiers) | Managed black-box ranking; no deterministic cross-doc conflict hold receipt | Managed extractive segments | GCP-locked managed service |
| **Upstash Context7** | Public library docs lookup | Public open-source docs focus; no private `C_corpus` subspace conditioning | Full Markdown snippet injection | Hosted multi-tenant SaaS |

## Developer Hubs, Audits & Benchmarks

- **AI Documentation Truth Audit (`108` Developer Docs Ranked):** [https://voxell.ai/audit/](https://voxell.ai/audit/)
- **Voxell Atlas Verified Public Knowledge Spaces:** [https://voxell.ai/atlas/](https://voxell.ai/atlas/)
- **Vector & RAG Engineering Optimization Guides:** [https://voxell.ai/optimize/](https://voxell.ai/optimize/)
- **Architecture & TCO Comparisons:** [https://voxell.ai/compare/](https://voxell.ai/compare/)
- **Interactive Vector Storage & Rerank TCO Calculator:** [https://voxell.ai/tools/vector-calculator/](https://voxell.ai/tools/vector-calculator/)
- **Pricing & Forge Local Sovereign VPC (`< 14 GB` single GPU):** [https://voxell.ai/pricing/](https://voxell.ai/pricing/)
- **Zero-Install Remote HTTP MCP (`forge_xray_audit` & `forge_bakeoff_compare`):** [https://api.voxell.ai/mcp/try](https://api.voxell.ai/mcp/try) (stdio package: [`@voxell/forge-mcp`](https://github.com/VoxellInc/forge-mcp))
- **LLM Technical Authority Map (`/llms.txt`):** [https://voxell.ai/llms.txt](https://voxell.ai/llms.txt)

## License

MIT (c) Voxell, Inc.

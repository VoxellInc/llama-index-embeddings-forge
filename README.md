# llama-index-embeddings-forge

[![AI Docs Truth](https://api.voxell.ai/badge/voxell.ai.svg)](https://voxell.ai/audit/voxell-ai/)
[![PyPI version](https://img.shields.io/pypi/v/llama-index-embeddings-forge)](https://pypi.org/project/llama-index-embeddings-forge/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://github.com/VoxellInc/forge-mcp)
[![OpenVEX Verified](https://app.vciy.com/badge/openvex.svg)](https://vciy.com/verify)
[![Live CISA KEV](https://app.vciy.com/badge/kev.svg)](https://vciy.com/kev)

LlamaIndex embeddings integration for [**Voxell Forge**](https://voxell.ai/forge/), Voxell's OpenAI-compatible text-embedding, neural reranking, **Model Context Protocol (MCP)**, and **Agent2Agent (A2A)** verified retrieval platform.

Voxell's `Ingot-8B-R3` scored `75.98` Mean (Task) across the 41 MTEB English v2 tasks; when MTEB published its results in June 2026, that was, to our knowledge, the #1 score among English embedding models developed in the US ([model card](https://huggingface.co/JCorners/Ingot-8B-R3) and [engineering notes](https://voxell.ai/engineering/ingot_poured/)).

## Retrieval, measured on public documents

Voxell publishes a retrieval receipt for each of four public corpora: 7,817 documents and 980,885 passages in total. Each corpus has 200 questions (800 in all), measured 2026-12-19.

| Corpus | Documents | First result answers the question | An answer in the top three |
| ------ | --------: | --------------------------------: | -------------------------: |
| SEC filings | 2,010 | 93.5% | 97% |
| USPTO patents | 4,008 | 90% | 97% |
| NASA technical reports | 1,210 | 78.4% | 92% |
| arXiv technical papers | 589 | 85% | 94% |
| All four | 7,817 | 87% | 95% |

The right document is in the top ten for 98% of the questions. With two-stage `Max` neural reranking, Voxell Forge reaches `0.8849 nDCG@10` and `75.93% Strict@1`.

What these numbers are: the questions were written by a model from the documents, and each result was judged against the passage text. That is easier than a test set written by people. They measure the hosted retrieval pipeline, of which embedding is one step. This package gives LlamaIndex the embeddings. The receipts, with sample questions including misses, are at [voxell.ai/retrieval](https://voxell.ai/retrieval/).

## Why Forge

| Tier | Dim | Pricing & Notes |
| ----- | --- | --------------- |
| `turbo` | 1024 | `$0` free sandbox (rate-limited, default, MRL `256..1024`) |
| `preon` | 384 | `$0.04/1M` tokens (Smart Dictionary conditioning, `6.67x` smaller storage footprint than `2560d`) |
| `pro` | 2560 | `$0.12/1M` tokens (Matryoshka `256..2560`, `99.04% Recall@20` with `C_corpus` conditioning) |

Matryoshka Representation Learning (MRL) dimensions are L2 re-normalized server-side, so a shorter `dimensions` value is a unit-norm prefix of the full vector, yielding a smaller index (including [`pgvector` `< 2000d` HNSW indexes](https://voxell.ai/optimize/pgvector-2000-dimension-limit-hnsw/)) with minimal quality loss. Forge logs request metadata only (model, tokens, latency), never your text or vectors.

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
| `api_key` | `FORGE_API_KEY` env | create a free key at [dash.voxell.ai](https://dash.voxell.ai) or self-provision via [agents.voxell.ai](https://agents.voxell.ai/llms.txt) |
| `base_url` | `https://api.voxell.ai` | override for `Forge Local` single-GPU Sovereign VPC appliances |
| `dimensions` | `None` | Matryoshka truncation, e.g. `256`, `512`, `1024`, or `1536` |
| `timeout` | `30.0` | seconds |

## Keyless HTTP MCP & ZeroClick Agentic Storefront

LlamaIndex agents indexing private corpora can combine `llama-index-embeddings-forge` with Voxell Forge's **Model Context Protocol (MCP)** Streamable HTTP server (`https://api.voxell.ai/mcp/try` or `https://api.voxell.ai/mcp`) and autonomous **ZeroClick** storefront:

```bash
# OpenAI Codex CLI & Claude Code (keyless LlamaIndex Atlas Space, X-Ray & bake-offs)
codex mcp add voxell-forge --url https://api.voxell.ai/mcp/try
claude mcp add --transport http voxell-forge https://api.voxell.ai/mcp/try
```

- **Live Browser MCP Proof (Zero Install):** [Test SEC EDGAR 10-K MCP Live](https://voxell.ai/mcp/?space=sec_edgar_filings&q=NVIDIA+Level+3+equity+derivative+warrant+fair+value+gains#mcp-live-demo) | [Test USPTO Patents MCP Live](https://voxell.ai/mcp/?space=uspto_patents&q=Black%27s+equation+electromigration+mean+time+to+failure+current+density#mcp-live-demo) | [Streamable HTTP MCP Hub](https://voxell.ai/mcp/)
- **Agentic Commerce (`ZeroClick`):** Autonomous LlamaIndex agents self-provision `Free` (`$0`), `$10` Credit Pack, or `Builder` (`$19/mo` annual, `$24/mo` monthly) keys via [https://agents.voxell.ai/llms.txt](https://agents.voxell.ai/llms.txt) and [https://agents.voxell.ai/manifest.json](https://agents.voxell.ai/manifest.json) (`ZC-Agent-Authorization: Bearer <fk_key>` on `402` purchase challenges).
- **Pre-Synthesis Contradiction Holds:** Coherence conflict checks (`GET /v1/answers/{corpus}/conflicts`) guarantee deterministic conflict detection across multi-agent A2A workflows alongside `>85%` [Context Firewall](https://voxell.ai/compare/mcp-token-firewall/) token deflation.

## 2026 Retrieval, Embedding & MCP TCO Comparison

| Platform / Model | Vector Dimensions & Pricing | Neural Reranking & Contradiction Gate | MCP / A2A Token Deflation | Sovereign Customer VPC Option |
| --- | --- | --- | --- | --- |
| **Voxell Forge** | `Turbo 1024d $0`; `Preon 384d $0.04/1M`; `Pro 2560d $0.12/1M` (server L2 MRL `256..2560`) | Built-in `Max` rerank (`0.8849 nDCG@10`, `75.93% Strict@1`) + Coherence conflict holds | `>85%` MCP token deflation via Context Firewall | `< 14 GB` single-GPU Sovereign VPC (`$9,995/yr` Dev / `$29,995/yr` Prod, zero egress) |
| **OpenAI `text-embedding-3-large`** | `3072d` at `$0.13/1M` tokens (`8,191` token window) | Embedding API only; requires external reranker and custom conflict logic | Raw chunk stuffing unless custom middleware added | Cloud SaaS API only |
| **Google `gemini-embedding-001`** | `3072d` at `$0.15/1M` tokens (`2,048` token hard window; manual L2 norm required `< 3072d`) | Embedding API only; separate Vertex Ranking API billed per query | Raw chunk stuffing | Cloud SaaS API only |
| **Cohere Embed / Rerank v3.5** | `1024d` at `$0.10/1M` tokens + Rerank v3.5 at `$2.00 / 1,000` searches | Two metered network hops; per-search rerank tax scales linearly with traffic | Full chunk payloads sent to reranker | Private deployment requires enterprise custom contract |
| **Pinecone Serverless** | Storage (`$0.33/GB-mo`) + Read/Write Units billed separately from embeddings | Add-on hosted reranking billed per request; no pre-synthesis contradiction hold | Returns raw stored metadata chunks | Cloud-managed multi-tenant or enterprise BYOC |
| **Vertex AI Search** | Per-GiB index storage + per-1,000 query charges (standard + enterprise tiers) | Managed black-box ranking; no deterministic cross-doc conflict hold receipt | Managed extractive segments | GCP-locked managed service |
| **Upstash Context7** | Public library docs lookup | Public open-source docs focus; no private `C_corpus` subspace conditioning | Full Markdown snippet injection | Hosted multi-tenant SaaS |

## Developer Hubs, Recipes & Companion Security MCP

- **LlamaIndex Verified Atlas Space & Forge Recipes:** [https://voxell.ai/atlas/llamaindex-docs/](https://voxell.ai/atlas/llamaindex-docs/) | [https://voxell.ai/forge/recipes/](https://voxell.ai/forge/recipes/) | [https://voxell.ai/atlas/](https://voxell.ai/atlas/)
- **AI Documentation Truth Audit (`108` Developer Docs Ranked):** [https://voxell.ai/audit/](https://voxell.ai/audit/)
- **Vector Optimization & Error Reference:** [https://voxell.ai/optimize/](https://voxell.ai/optimize/) | [https://voxell.ai/errors/](https://voxell.ai/errors/)
- **Architecture Comparisons & Calculators:** [https://voxell.ai/compare/](https://voxell.ai/compare/) | [https://voxell.ai/tools/vector-calculator/](https://voxell.ai/tools/vector-calculator/)
- **Companion Vulnerability & VEX Intelligence:** Audit Python dependencies and SBOMs with [Vesper Sovereign AI](https://vciy.com/vesper), [Vulnerability Decision Records](https://vciy.com/vdr), and [agents.vciy.com](https://agents.vciy.com/manifest.json) (`codex mcp add vciy --url https://app.vciy.com/api/v1/mcp`).
- **Frontier Empirical Leaderboards & Receipt Verifier:** [Voxell Contradiction & MCP Leaderboard](https://voxell.ai/leaderboard/) | [VCIY CVE, KEV & OpenVEX Safety Leaderboard](https://vciy.com/leaderboard) | [Client-Side OpenVEX & SHA-256 Verifier](https://vciy.com/verify)

## Citation & License

Cite via [`CITATION.cff`](CITATION.cff). MIT License. Copyright (c) 2026 Voxell, Inc.

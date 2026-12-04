# MemoryRails

Agent memory management for Go LLM applications. Pluggable embeddings + vector stores.

[![Go Reference](https://pkg.go.dev/badge/github.com/promptrails/memoryrails.svg)](https://pkg.go.dev/github.com/promptrails/memoryrails)
[![CI](https://github.com/promptrails/memoryrails/actions/workflows/ci.yml/badge.svg)](https://github.com/promptrails/memoryrails/actions/workflows/ci.yml)
[![Go Report Card](https://goreportcard.com/badge/github.com/promptrails/memoryrails)](https://goreportcard.com/report/github.com/promptrails/memoryrails)

```go
mgr := memoryrails.NewManager(embedder, store)

// Store a memory
mgr.Remember(ctx, "User prefers dark mode", memoryrails.TypeFact, nil)

// Recall relevant memories
results, _ := mgr.Recall(ctx, "What are the user's preferences?", memoryrails.RecallOptions{Limit: 5})
```

## Install

```bash
go get github.com/promptrails/memoryrails
```

## Features

- **5 memory types** — conversation, fact, procedure, episodic, semantic
- **8 embedding providers** — OpenAI, Ollama, Cohere, Gemini, Voyage AI, Fireworks, OpenRouter, Amazon Bedrock
- **Pluggable vector stores** — in-memory (included), pgvector, SQLite, Qdrant, Amazon OpenSearch
- **Importance scoring** — time-based decay + access frequency boost
- **Semantic search** — cosine similarity with configurable threshold
- **Consolidation** — mem0-style add/update/delete/noop so new memories revise old ones instead of piling up (bring your own LLM)
- **Scoping** — isolate memories by user, session or agent
- **Reranking** — reorder recalls with a cross-encoder or provider rerank endpoint
- **Eviction** — bound the store by TTL and capacity
- **Knowledge graph** — extract entities/relations and expand recalls along them (graph-augmented retrieval; bring your own LLM)
- **Access tracking** — automatic retrieval count and timestamp
- **Framework independent** — works with any Go LLM library

## Embedding Providers

| Provider | Package | Models |
|----------|---------|--------|
| OpenAI | `embedders/openai` | text-embedding-3-small (1536d), text-embedding-3-large (3072d) |
| Ollama | `embedders/ollama` | nomic-embed-text, mxbai-embed-large, all-minilm |
| Cohere | `embedders/cohere` | embed-v4.0 (1024d) |
| Gemini | `embedders/gemini` | text-embedding-004 (768d) |
| Voyage AI | `embedders/voyage` | voyage-3 (1024d) |
| Fireworks | `embedders/fireworks` | nomic-embed-text-v1.5 (768d), gte-large, bge-large-en-v1.5 |
| OpenRouter | `embedders/openrouter` | Routes to any OpenRouter-supported embedding model |
| Amazon Bedrock | `embedders/bedrock` | Titan Text v2 (1024d, configurable), Titan v1 (1536d), Cohere Embed v3 (1024d) — AWS SigV4 |

## Vector Stores

| Store | Package | Use Case |
|-------|---------|----------|
| In-Memory | `stores/inmemory` | Development, testing, small scale (< 10K) |
| PostgreSQL + pgvector | `stores/pgvector` | Production, HNSW indexing, GORM |
| SQLite | `stores/sqlite` | Edge, CLI tools, single-machine |
| Qdrant | `stores/qdrant` | High-performance vector DB, REST API |
| Amazon OpenSearch | `stores/opensearch` | AWS-managed k-NN search; Serverless (`aoss`) or domains (`es`), AWS SigV4 |

## Documentation

| | |
|---|---|
| [Getting Started](docs/getting-started.md) | Installation and quick start |
| [Embedders](docs/embedders.md) | Embedding provider configuration |
| [Stores](docs/stores.md) | Vector store backends |
| [Scoring](docs/scoring.md) | Importance decay and retrieval ranking |
| [Consolidation](docs/consolidation.md) | mem0-style add/update/delete/noop memory reconciliation |
| [Scoping](docs/scoping.md) | Isolate memories by user, session or agent |
| [Reranking](docs/reranking.md) | Reorder recalls with a reranker |
| [Eviction](docs/eviction.md) | TTL and capacity-bounded memory |
| [Knowledge Graph](docs/graph.md) | Entity/relation extraction + graph-augmented recall |

Full docs: [promptrails.github.io/memoryrails](https://promptrails.github.io/memoryrails)

## Part of the PromptRails AI Toolkit

- [LangRails](https://github.com/promptrails/langrails) — Unified LLM provider interface
- [GuardRails](https://github.com/promptrails/guardrails) — Content safety scanning
- **MemoryRails** — Agent memory management
- [MediaRails](https://github.com/promptrails/mediarails) — AI media generation

## License

MIT — [PromptRails](https://promptrails.ai)

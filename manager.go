package memoryrails

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"time"
)

// RecallOptions configures a recall query.
type RecallOptions struct {
	// Limit is the maximum number of results. Default: 10.
	Limit int

	// Threshold is the minimum similarity score (0-1). Default: 0.5.
	Threshold float64

	// Type filters results to a specific memory type.
	Type MemoryType

	// Metadata filters results by metadata key-value pairs.
	Metadata map[string]any

	// UpdateAccess increments the access count and timestamp of returned memories.
	// Default: true.
	UpdateAccess *bool

	// Scope limits the recall to memories stored under the same subject
	// (user, session, agent). Zero value recalls across all scopes.
	Scope Scope
}

// RememberOptions configures how a memory is stored.
type RememberOptions struct {
	// ID sets a custom ID. If empty, a random ID is generated.
	ID string

	// Importance sets the initial importance (0-1). Default: 0.5.
	Importance *float64

	// Scope tags the memory with a subject (user, session, agent) so a
	// scoped recall can isolate it. Zero value stores it unscoped.
	Scope Scope
}

// Scorer computes a final retrieval score combining similarity and importance.
type Scorer interface {
	// Score computes the final score for a search result.
	Score(result SearchResult, now time.Time) float64
}

// Manager orchestrates embedding generation, storage, and retrieval.
type Manager struct {
	embedder Embedder
	store    Store
	scorer   Scorer

	consolidator  Consolidator
	consolidation consolidationConfig

	reranker Reranker
	rerank   rerankConfig

	eviction EvictionConfig

	extractor EntityExtractor
	graph     GraphStore
	graphCfg  graphConfig
}

// ManagerOption configures the manager.
type ManagerOption func(*Manager)

// WithScorer sets a custom scorer for retrieval ranking.
func WithScorer(scorer Scorer) ManagerOption {
	return func(m *Manager) {
		m.scorer = scorer
	}
}

// WithConsolidator enables intelligent memory consolidation via
// [Manager.Consolidate], which uses c to decide whether a new memory adds to,
// updates or deletes the existing similar ones.
func WithConsolidator(c Consolidator, opts ...ConsolidatorOption) ManagerOption {
	return func(m *Manager) {
		m.consolidator = c
		m.consolidation = consolidationConfig{candidateLimit: 5, candidateThreshold: 0.7}
		for _, opt := range opts {
			opt(&m.consolidation)
		}
	}
}

// WithReranker reorders recall results with r, fetching extra candidates first
// so a relevant memory ranked just outside the limit by vector similarity can
// still be promoted.
func WithReranker(r Reranker, opts ...RerankerOption) ManagerOption {
	return func(m *Manager) {
		m.reranker = r
		m.rerank = rerankConfig{overFetch: 4}
		for _, opt := range opts {
			opt(&m.rerank)
		}
		if m.rerank.overFetch < 1 {
			m.rerank.overFetch = 1
		}
	}
}

// WithEviction bounds how many memories are kept and how long, applied by
// [Manager.Prune] (and automatically when EvictionConfig.AutoPrune is set).
func WithEviction(cfg EvictionConfig) ManagerOption {
	return func(m *Manager) {
		m.eviction = cfg
	}
}

// WithGraph builds a knowledge graph alongside the vector store: every stored
// memory is run through extractor to pull entities and relations into graph,
// and [Manager.RecallGraph] then expands a recall along those relations. Both
// are the caller's (extractor wraps an LLM; graph is any [GraphStore], such as
// [NewInMemoryGraphStore]).
func WithGraph(extractor EntityExtractor, graph GraphStore, opts ...GraphOption) ManagerOption {
	return func(m *Manager) {
		m.extractor = extractor
		m.graph = graph
		m.graphCfg = graphConfig{hops: 1, maxExpansion: 10}
		for _, opt := range opts {
			opt(&m.graphCfg)
		}
	}
}

// NewManager creates a new memory manager.
func NewManager(embedder Embedder, store Store, opts ...ManagerOption) *Manager {
	m := &Manager{
		embedder: embedder,
		store:    store,
	}
	for _, opt := range opts {
		opt(m)
	}
	return m
}

// Remember stores a new memory. The content is embedded automatically.
func (m *Manager) Remember(ctx context.Context, content string, memType MemoryType, metadata map[string]any, opts ...RememberOptions) (*Memory, error) {
	var opt RememberOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	return m.remember(ctx, content, memType, metadata, opt, true)
}

// remember is the core store path. autoPrune is suppressed by Consolidate, which
// prunes once after its whole decision batch rather than per add.
func (m *Manager) remember(ctx context.Context, content string, memType MemoryType, metadata map[string]any, opt RememberOptions, autoPrune bool) (*Memory, error) {
	embedding, err := m.embedder.Embed(ctx, content)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: embedding failed: %w", err)
	}

	id := opt.ID
	if id == "" {
		id = generateID()
	}

	importance := 0.5
	if opt.Importance != nil {
		importance = *opt.Importance
	}

	now := time.Now()
	mem := &Memory{
		ID:          id,
		Content:     content,
		Type:        memType,
		Embedding:   embedding,
		Metadata:    opt.Scope.apply(metadata),
		Importance:  importance,
		AccessCount: 0,
		CreatedAt:   now,
		UpdatedAt:   now,
	}

	if err := m.store.Put(ctx, mem); err != nil {
		return nil, fmt.Errorf("memoryrails: store put failed: %w", err)
	}

	if err := m.populateGraph(ctx, mem); err != nil {
		return mem, err
	}
	if autoPrune {
		if err := m.maybeAutoPrune(ctx); err != nil {
			return mem, err
		}
	}
	return mem, nil
}

// Recall searches for memories relevant to the query.
func (m *Manager) Recall(ctx context.Context, query string, opts RecallOptions) ([]SearchResult, error) {
	embedding, err := m.embedder.Embed(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: embedding failed: %w", err)
	}

	limit := opts.Limit
	if limit <= 0 {
		limit = 10
	}

	threshold := opts.Threshold
	if threshold <= 0 {
		threshold = 0.5
	}

	// Over-fetch when reranking so the reranker can promote a relevant result
	// the vector search ranked just outside the limit.
	fetch := limit
	if m.reranker != nil {
		fetch = limit * m.rerank.overFetch
	}

	results, err := m.store.Search(ctx, embedding, SearchOptions{
		Limit:     fetch,
		Threshold: threshold,
		Type:      opts.Type,
		Metadata:  opts.Scope.apply(opts.Metadata),
	})
	if err != nil {
		return nil, fmt.Errorf("memoryrails: search failed: %w", err)
	}

	// Rerank by relevance, then blend with the scorer and keep the top `limit`.
	if m.reranker != nil {
		results, err = m.reranker.Rerank(ctx, query, results)
		if err != nil {
			return nil, fmt.Errorf("memoryrails: rerank failed: %w", err)
		}
	}

	// Apply scorer if set. The scorer rewrites Similarity but does not reorder,
	// preserving the order it was given — the store's, or the reranker's when
	// one ran. A reranker's returned order is authoritative, so it is never
	// re-sorted (that would undo an order-only reranker).
	if m.scorer != nil {
		now := time.Now()
		for i := range results {
			results[i].Similarity = m.scorer.Score(results[i], now)
		}
	}

	// Trim the over-fetched candidates back to the requested limit.
	if m.reranker != nil && len(results) > limit {
		results = results[:limit]
	}

	// Update access tracking
	updateAccess := opts.UpdateAccess == nil || *opts.UpdateAccess
	if updateAccess {
		now := time.Now()
		for _, r := range results {
			r.Memory.AccessCount++
			r.Memory.LastAccessedAt = now
			_ = m.store.Put(ctx, r.Memory)
		}
	}

	return results, nil
}

// Forget deletes a memory by ID.
func (m *Manager) Forget(ctx context.Context, id string) error {
	return m.store.Delete(ctx, id)
}

// Get retrieves a memory by ID.
func (m *Manager) Get(ctx context.Context, id string) (*Memory, error) {
	return m.store.Get(ctx, id)
}

// List returns memories matching the given options.
func (m *Manager) List(ctx context.Context, opts ListOptions) ([]*Memory, error) {
	return m.store.List(ctx, opts)
}

func generateID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

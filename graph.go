package memoryrails

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"
)

// Entity is a node in the knowledge graph — a person, place, thing or concept a
// memory mentions. ID is a stable identifier (typically the normalized name) so
// the same entity from two memories collapses to one node.
type Entity struct {
	ID       string
	Name     string
	Type     string // optional: person, place, organization, ...
	Metadata map[string]any
}

// Relation is a directed, typed edge between two entities, tagged with the
// memory it was extracted from so recall can walk back to the source text.
type Relation struct {
	ID        string
	Subject   string // entity ID
	Predicate string // relation type, e.g. "lives_in", "prefers"
	Object    string // entity ID
	MemoryID  string // provenance: the memory this relation came from
	Metadata  map[string]any
	CreatedAt time.Time
}

// Extraction is the entities and relations pulled from one memory's text.
type Extraction struct {
	Entities  []Entity   `json:"entities"`
	Relations []Relation `json:"relations"`
}

// EntityExtractor turns a memory's text into graph entities and relations.
// MemoryRails does not call an LLM itself; this is where you plug one in.
// [BuildExtractionPrompt] and [ParseExtraction] are the two halves of a
// standard LLM-backed implementation.
type EntityExtractor interface {
	Extract(ctx context.Context, content string) (Extraction, error)
}

// Direction selects which edges [GraphStore.Neighbors] follows.
type Direction string

const (
	// Outgoing follows edges where the entity is the subject.
	Outgoing Direction = "out"
	// Incoming follows edges where the entity is the object.
	Incoming Direction = "in"
	// Both follows edges in either direction.
	Both Direction = "both"
)

// NeighborOptions narrows a neighbor lookup.
type NeighborOptions struct {
	// Direction selects which edges to follow. Default (zero value) is Both.
	Direction Direction
	// Predicate, when set, keeps only edges with this relation type.
	Predicate string
	// Limit caps how many relations are returned. 0 means no cap.
	Limit int
}

// GraphStore holds the entities and relations extracted from memories. It is
// separate from [Store] (the vector store) because the two are independent: you
// can use either, or both together for graph-augmented recall.
type GraphStore interface {
	// AddEntity stores or updates an entity (by ID).
	AddEntity(ctx context.Context, entity Entity) error
	// AddRelation stores a relation.
	AddRelation(ctx context.Context, relation Relation) error
	// GetEntity returns an entity by ID, or nil if absent.
	GetEntity(ctx context.Context, id string) (*Entity, error)
	// Neighbors returns the relations touching an entity, per the options.
	Neighbors(ctx context.Context, entityID string, opts NeighborOptions) ([]Relation, error)
	// RelationsByMemory returns the relations extracted from one memory.
	RelationsByMemory(ctx context.Context, memoryID string) ([]Relation, error)
	// Close releases any resources held by the store.
	Close() error
}

// BuildExtractionPrompt renders the standard instruction that asks a model to
// pull entities and relations from a memory's text as JSON that
// [ParseExtraction] reads. It is a convenience for writing an [EntityExtractor];
// use your own prompt when you need to.
func BuildExtractionPrompt(content string) string {
	return `Extract the entities and the relations between them from the TEXT below.

Return ONLY a JSON object:
  {
    "entities":  [{"id":"<stable id, e.g. lowercased name>","name":"<name>","type":"<person|place|organization|concept|...>"}],
    "relations": [{"subject":"<entity id>","predicate":"<relation, e.g. lives_in>","object":"<entity id>"}]
  }

Use the same id for the same entity. Return empty arrays when there is nothing to extract.

TEXT:
` + content + `

JSON:`
}

// ParseExtraction reads what a model returned for [BuildExtractionPrompt]. It
// accepts a bare JSON object and output wrapped in a ```json code fence.
func ParseExtraction(raw []byte) (Extraction, error) {
	raw = bytes.TrimSpace(stripCodeFence(raw))
	if len(raw) == 0 {
		return Extraction{}, nil
	}
	var ex Extraction
	if err := json.Unmarshal(raw, &ex); err != nil {
		return Extraction{}, fmt.Errorf("memoryrails: parse extraction: %w", err)
	}
	return ex, nil
}

// InMemoryGraphStore is a process-local [GraphStore], for development, tests and
// single-process agents. It is safe for concurrent use.
type InMemoryGraphStore struct {
	mu        sync.RWMutex
	entities  map[string]Entity
	relations []Relation
}

// NewInMemoryGraphStore creates an empty in-memory graph store.
func NewInMemoryGraphStore() *InMemoryGraphStore {
	return &InMemoryGraphStore{entities: make(map[string]Entity)}
}

func (g *InMemoryGraphStore) AddEntity(_ context.Context, entity Entity) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.entities[entity.ID] = entity
	return nil
}

func (g *InMemoryGraphStore) AddRelation(_ context.Context, relation Relation) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if relation.CreatedAt.IsZero() {
		relation.CreatedAt = time.Now()
	}
	g.relations = append(g.relations, relation)
	return nil
}

func (g *InMemoryGraphStore) GetEntity(_ context.Context, id string) (*Entity, error) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	e, ok := g.entities[id]
	if !ok {
		return nil, nil
	}
	return &e, nil
}

func (g *InMemoryGraphStore) Neighbors(_ context.Context, entityID string, opts NeighborOptions) ([]Relation, error) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	dir := opts.Direction
	if dir == "" {
		dir = Both
	}
	var out []Relation
	for _, r := range g.relations {
		if opts.Predicate != "" && r.Predicate != opts.Predicate {
			continue
		}
		match := (dir == Outgoing || dir == Both) && r.Subject == entityID
		match = match || ((dir == Incoming || dir == Both) && r.Object == entityID)
		if !match {
			continue
		}
		out = append(out, r)
		if opts.Limit > 0 && len(out) >= opts.Limit {
			break
		}
	}
	return out, nil
}

func (g *InMemoryGraphStore) RelationsByMemory(_ context.Context, memoryID string) ([]Relation, error) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	var out []Relation
	for _, r := range g.relations {
		if r.MemoryID == memoryID {
			out = append(out, r)
		}
	}
	return out, nil
}

func (g *InMemoryGraphStore) Close() error { return nil }

// graphConfig tunes graph-augmented recall.
type graphConfig struct {
	hops         int
	maxExpansion int
}

// GraphOption configures [WithGraph].
type GraphOption func(*graphConfig)

// WithGraphHops sets how many relation hops [Manager.RecallGraph] walks out
// from each directly-matched memory. Default: 1.
func WithGraphHops(n int) GraphOption {
	return func(c *graphConfig) { c.hops = n }
}

// WithGraphMaxExpansion caps how many extra memories graph expansion may add to
// a recall. Default: 10. 0 means no cap.
func WithGraphMaxExpansion(n int) GraphOption {
	return func(c *graphConfig) { c.maxExpansion = n }
}

// populateGraph extracts entities and relations from a stored memory and adds
// them to the graph. It is a no-op unless a graph and extractor are configured.
func (m *Manager) populateGraph(ctx context.Context, mem *Memory) error {
	if m.graph == nil || m.extractor == nil {
		return nil
	}
	ex, err := m.extractor.Extract(ctx, mem.Content)
	if err != nil {
		return fmt.Errorf("memoryrails: entity extraction failed: %w", err)
	}
	for _, e := range ex.Entities {
		if e.ID == "" {
			continue
		}
		if err := m.graph.AddEntity(ctx, e); err != nil {
			return fmt.Errorf("memoryrails: add entity failed: %w", err)
		}
	}
	for _, r := range ex.Relations {
		if r.Subject == "" || r.Object == "" {
			continue
		}
		r.MemoryID = mem.ID // provenance: tie the relation back to this memory
		if r.CreatedAt.IsZero() {
			r.CreatedAt = mem.CreatedAt
		}
		if err := m.graph.AddRelation(ctx, r); err != nil {
			return fmt.Errorf("memoryrails: add relation failed: %w", err)
		}
	}
	return nil
}

// RecallGraph is [Manager.Recall] followed by graph expansion: starting from
// the memories the vector search matched, it walks the knowledge graph out to
// the configured number of hops and appends the memories reachable through
// shared entities, marked with SearchResult.GraphExpanded. This surfaces
// related facts a purely semantic search would miss (for example, the user's
// employer when the query only mentions the user).
//
// With no graph configured it is exactly [Manager.Recall].
func (m *Manager) RecallGraph(ctx context.Context, query string, opts RecallOptions) ([]SearchResult, error) {
	base, err := m.Recall(ctx, query, opts)
	if err != nil {
		return nil, err
	}
	if m.graph == nil {
		return base, nil
	}

	// Expanded memories must pass the same filters as the recall itself, or a
	// scoped RecallGraph would leak another subject's memories through a shared
	// entity.
	filter := opts.Scope.apply(opts.Metadata)
	updateAccess := opts.UpdateAccess == nil || *opts.UpdateAccess

	seen := make(map[string]bool, len(base))
	for _, r := range base {
		seen[r.Memory.ID] = true
	}

	results := base
	frontier := make([]string, len(base))
	for i, r := range base {
		frontier[i] = r.Memory.ID
	}

	hops := m.graphCfg.hops
	if hops <= 0 {
		hops = 1
	}
	for hop := 0; hop < hops; hop++ {
		var next []string
		for _, memID := range frontier {
			expandedIDs, err := m.expandOne(ctx, memID, seen)
			if err != nil {
				return nil, err
			}
			for _, id := range expandedIDs {
				mem, err := m.store.Get(ctx, id)
				if err != nil {
					return nil, fmt.Errorf("memoryrails: get expanded memory failed: %w", err)
				}
				if mem == nil {
					continue
				}
				if opts.Type != "" && mem.Type != opts.Type {
					continue
				}
				if !matchMetadata(mem.Metadata, filter) {
					continue
				}
				if updateAccess {
					mem.AccessCount++
					mem.LastAccessedAt = time.Now()
					_ = m.store.Put(ctx, mem)
				}
				results = append(results, SearchResult{Memory: mem, GraphExpanded: true})
				next = append(next, id)
				if m.graphCfg.maxExpansion > 0 && len(results)-len(base) >= m.graphCfg.maxExpansion {
					return results, nil
				}
			}
		}
		frontier = next
		if len(frontier) == 0 {
			break
		}
	}
	return results, nil
}

// expandOne returns the IDs of memories reachable from memID through one hop of
// shared entities, skipping memories already seen (and marking them seen).
func (m *Manager) expandOne(ctx context.Context, memID string, seen map[string]bool) ([]string, error) {
	relations, err := m.graph.RelationsByMemory(ctx, memID)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: relations by memory failed: %w", err)
	}
	entities := make(map[string]bool)
	for _, r := range relations {
		entities[r.Subject] = true
		entities[r.Object] = true
	}

	var out []string
	for entity := range entities {
		neighbors, err := m.graph.Neighbors(ctx, entity, NeighborOptions{Direction: Both})
		if err != nil {
			return nil, fmt.Errorf("memoryrails: neighbors failed: %w", err)
		}
		for _, r := range neighbors {
			if r.MemoryID == "" || seen[r.MemoryID] {
				continue
			}
			seen[r.MemoryID] = true
			out = append(out, r.MemoryID)
		}
	}
	return out, nil
}

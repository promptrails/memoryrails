package memoryrails

import (
	"context"
	"strings"
	"testing"
)

// scriptedExtractor returns a fixed extraction per content substring.
type scriptedExtractor struct {
	byContent map[string]Extraction
}

func (e *scriptedExtractor) Extract(_ context.Context, content string) (Extraction, error) {
	return e.byContent[content], nil
}

func TestInMemoryGraphStore(t *testing.T) {
	ctx := context.Background()
	g := NewInMemoryGraphStore()
	_ = g.AddEntity(ctx, Entity{ID: "alice", Name: "Alice"})
	_ = g.AddEntity(ctx, Entity{ID: "acme", Name: "Acme"})
	_ = g.AddRelation(ctx, Relation{Subject: "alice", Predicate: "works_at", Object: "acme", MemoryID: "m1"})
	_ = g.AddRelation(ctx, Relation{Subject: "alice", Predicate: "lives_in", Object: "berlin", MemoryID: "m2"})

	out, _ := g.Neighbors(ctx, "alice", NeighborOptions{Direction: Outgoing})
	if len(out) != 2 {
		t.Fatalf("expected 2 outgoing, got %d", len(out))
	}
	filtered, _ := g.Neighbors(ctx, "alice", NeighborOptions{Predicate: "works_at"})
	if len(filtered) != 1 || filtered[0].Object != "acme" {
		t.Errorf("predicate filter: %+v", filtered)
	}
	in, _ := g.Neighbors(ctx, "acme", NeighborOptions{Direction: Incoming})
	if len(in) != 1 {
		t.Errorf("expected 1 incoming on acme, got %d", len(in))
	}
	byMem, _ := g.RelationsByMemory(ctx, "m1")
	if len(byMem) != 1 || byMem[0].Predicate != "works_at" {
		t.Errorf("RelationsByMemory: %+v", byMem)
	}
	if e, _ := g.GetEntity(ctx, "alice"); e == nil || e.Name != "Alice" {
		t.Errorf("GetEntity: %+v", e)
	}
}

func TestRememberPopulatesGraph(t *testing.T) {
	store := newRecordingStore()
	graph := NewInMemoryGraphStore()
	ext := &scriptedExtractor{byContent: map[string]Extraction{
		"alice works at acme": {
			Entities:  []Entity{{ID: "alice"}, {ID: "acme"}},
			Relations: []Relation{{Subject: "alice", Predicate: "works_at", Object: "acme"}},
		},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store, WithGraph(ext, graph))

	mem, err := mgr.Remember(context.Background(), "alice works at acme", TypeFact, nil)
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	rels, _ := graph.RelationsByMemory(context.Background(), mem.ID)
	if len(rels) != 1 || rels[0].Subject != "alice" || rels[0].MemoryID != mem.ID {
		t.Errorf("graph not populated with provenance: %+v", rels)
	}
}

func TestRecallGraphExpandsAlongRelations(t *testing.T) {
	store := newRecordingStore()
	graph := NewInMemoryGraphStore()
	ext := &scriptedExtractor{byContent: map[string]Extraction{
		"alice works at acme":   {Relations: []Relation{{Subject: "alice", Predicate: "works_at", Object: "acme"}}},
		"acme is based in bonn": {Relations: []Relation{{Subject: "acme", Predicate: "based_in", Object: "bonn"}}},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store, WithGraph(ext, graph))
	ctx := context.Background()

	m1, _ := mgr.Remember(ctx, "alice works at acme", TypeFact, nil)
	m2, _ := mgr.Remember(ctx, "acme is based in bonn", TypeFact, nil)

	// Only m1 matches the vector search; m2 shares the "acme" entity.
	store.searchReturns = []SearchResult{{Memory: store.memories[m1.ID], Similarity: 0.95}}

	results, err := mgr.RecallGraph(ctx, "where does alice work?", RecallOptions{Limit: 5, Threshold: 0.1})
	if err != nil {
		t.Fatalf("RecallGraph: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("expected the match plus one graph expansion, got %d", len(results))
	}
	var expanded *SearchResult
	for i := range results {
		if results[i].GraphExpanded {
			expanded = &results[i]
		}
	}
	if expanded == nil || expanded.Memory.ID != m2.ID {
		t.Errorf("expected m2 reached via the shared 'acme' entity, got %+v", expanded)
	}
}

func TestParseExtraction(t *testing.T) {
	raw := "```json\n{\"entities\":[{\"id\":\"alice\",\"name\":\"Alice\"}],\"relations\":[{\"subject\":\"alice\",\"predicate\":\"likes\",\"object\":\"tea\"}]}\n```"
	ex, err := ParseExtraction([]byte(raw))
	if err != nil {
		t.Fatalf("ParseExtraction: %v", err)
	}
	if len(ex.Entities) != 1 || ex.Entities[0].ID != "alice" {
		t.Errorf("entities: %+v", ex.Entities)
	}
	if len(ex.Relations) != 1 || ex.Relations[0].Predicate != "likes" {
		t.Errorf("relations: %+v", ex.Relations)
	}
	if got, err := ParseExtraction([]byte("  ")); err != nil || len(got.Entities) != 0 {
		t.Errorf("empty should be zero-value, got %+v %v", got, err)
	}
}

func TestBuildExtractionPrompt(t *testing.T) {
	p := BuildExtractionPrompt("alice works at acme")
	for _, want := range []string{"alice works at acme", "entities", "relations", "predicate"} {
		if !strings.Contains(p, want) {
			t.Errorf("prompt missing %q", want)
		}
	}
}

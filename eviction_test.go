package memoryrails

import (
	"context"
	"fmt"
	"testing"
	"time"
)

func TestPruneEvictsByTTL(t *testing.T) {
	store := newRecordingStore()
	now := time.Now()
	store.memories["old"] = &Memory{ID: "old", CreatedAt: now.Add(-48 * time.Hour)}
	store.memories["fresh"] = &Memory{ID: "fresh", CreatedAt: now.Add(-1 * time.Hour)}
	// A memory accessed recently survives even if created long ago.
	store.memories["touched"] = &Memory{ID: "touched", CreatedAt: now.Add(-48 * time.Hour), LastAccessedAt: now.Add(-1 * time.Minute)}

	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithEviction(EvictionConfig{TTL: 24 * time.Hour}))

	n, err := mgr.Prune(context.Background())
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if n != 1 {
		t.Errorf("expected 1 eviction, got %d (deleted %v)", n, store.deleted)
	}
	if _, ok := store.memories["old"]; ok {
		t.Error("stale memory should be evicted")
	}
	if _, ok := store.memories["touched"]; !ok {
		t.Error("recently accessed memory should survive")
	}
}

func TestPruneEvictsLeastImportantOverCapacity(t *testing.T) {
	store := newRecordingStore()
	store.memories["a"] = &Memory{ID: "a", Importance: 0.9}
	store.memories["b"] = &Memory{ID: "b", Importance: 0.2}
	store.memories["c"] = &Memory{ID: "c", Importance: 0.5}

	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithEviction(EvictionConfig{MaxMemories: 2}))

	n, err := mgr.Prune(context.Background())
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if n != 1 {
		t.Fatalf("expected 1 eviction, got %d", n)
	}
	if _, ok := store.memories["b"]; ok {
		t.Error("least-important memory (b) should be evicted")
	}
	if len(store.memories) != 2 {
		t.Errorf("expected 2 memories kept, got %d", len(store.memories))
	}
}

func TestPruneScoped(t *testing.T) {
	store := newRecordingStore()
	store.memories["u1a"] = &Memory{ID: "u1a", Importance: 0.1, Metadata: map[string]any{scopeUserKey: "u1"}}
	store.memories["u1b"] = &Memory{ID: "u1b", Importance: 0.9, Metadata: map[string]any{scopeUserKey: "u1"}}
	store.memories["u2a"] = &Memory{ID: "u2a", Importance: 0.1, Metadata: map[string]any{scopeUserKey: "u2"}}

	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithEviction(EvictionConfig{MaxMemories: 1}))

	n, err := mgr.Prune(context.Background(), PruneOptions{Scope: Scope{UserID: "u1"}})
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if n != 1 {
		t.Fatalf("expected 1 eviction within u1, got %d", n)
	}
	if _, ok := store.memories["u1a"]; ok {
		t.Error("u1's least-important memory should be evicted")
	}
	if _, ok := store.memories["u2a"]; !ok {
		t.Error("another user's memory must not be touched by a scoped prune")
	}
}

func TestPrunePagesBeyondOneListPage(t *testing.T) {
	store := newRecordingStore()
	// More than one page (prunePageSize) so a single List call cannot see all.
	total := prunePageSize + 50
	for i := 0; i < total; i++ {
		id := fmt.Sprintf("m%05d", i)
		store.memories[id] = &Memory{ID: id, Importance: float64(i) / float64(total)}
	}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithEviction(EvictionConfig{MaxMemories: 100}))

	n, err := mgr.Prune(context.Background())
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if want := total - 100; n != want {
		t.Errorf("expected %d evictions across pages, got %d", want, n)
	}
	if len(store.memories) != 100 {
		t.Errorf("store should be capped at 100, got %d", len(store.memories))
	}
}

func TestAutoPruneAfterRemember(t *testing.T) {
	store := newRecordingStore()
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithEviction(EvictionConfig{MaxMemories: 2, AutoPrune: true}))
	ctx := context.Background()

	for i, c := range []string{"one", "two", "three"} {
		imp := float64(i+1) / 10 // ascending importance: one=0.1, two=0.2, three=0.3
		if _, err := mgr.Remember(ctx, c, TypeFact, nil, RememberOptions{Importance: &imp}); err != nil {
			t.Fatalf("Remember: %v", err)
		}
	}
	if len(store.memories) != 2 {
		t.Errorf("auto-prune should hold the store at 2, got %d", len(store.memories))
	}
}

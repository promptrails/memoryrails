//go:build integration

package qdrant

import (
	"context"
	"fmt"
	"testing"

	"github.com/promptrails/memoryrails"
)

func TestGetMissingReturnsNil(t *testing.T) {
	s := newTestStore(t)
	got, err := s.Get(context.Background(), "definitely-not-a-stored-id")
	if err != nil {
		t.Fatalf("Get of a missing point should not error, got %v", err)
	}
	if got != nil {
		t.Errorf("Get of a missing point should return nil, got %+v", got)
	}
}

func TestScopeStringFilter(t *testing.T) {
	s := newTestStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	put := func(id, user string) {
		if err := s.Put(ctx, &memoryrails.Memory{ID: id, Content: id, Type: memoryrails.TypeFact, Embedding: emb, Metadata: map[string]any{"__user_id": user}}); err != nil {
			t.Fatalf("put %s: %v", id, err)
		}
	}
	put("q-bob", "bob")
	put("q-alice", "alice")

	got, err := s.Get(ctx, "q-bob")
	if err != nil || got == nil || got.Metadata["__user_id"] != "bob" {
		t.Fatalf("metadata round-trip: %v %+v", err, got)
	}

	res, err := s.Search(ctx, emb, memoryrails.SearchOptions{
		Metadata: map[string]any{"__user_id": "alice"}, Threshold: 0.1, Limit: 10,
	})
	if err != nil {
		t.Fatalf("scoped search: %v", err)
	}
	for _, r := range res {
		if r.Memory.Metadata["__user_id"] != "alice" {
			t.Errorf("scope filter leaked: %+v", r.Memory)
		}
	}
}

func TestFloatMetadataFilter(t *testing.T) {
	s := newTestStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	if err := s.Put(ctx, &memoryrails.Memory{ID: "q-conf", Content: "c", Type: memoryrails.TypeFact, Embedding: emb, Metadata: map[string]any{"confidence": 0.75}}); err != nil {
		t.Fatalf("put: %v", err)
	}
	// A float metadata filter must not produce an invalid Qdrant request.
	res, err := s.Search(ctx, emb, memoryrails.SearchOptions{
		Metadata: map[string]any{"confidence": 0.75}, Threshold: 0.1, Limit: 10,
	})
	if err != nil {
		t.Fatalf("float metadata filter errored: %v", err)
	}
	found := false
	for _, r := range res {
		if r.Memory.ID == "q-conf" {
			found = true
		}
	}
	if !found {
		t.Error("float metadata filter should match the stored memory")
	}
}

func TestScrollPaginatesWithCursor(t *testing.T) {
	s := newTestStore(t)
	ctx := context.Background()
	emb := []float32{1, 0, 0}
	const n = 150
	ids := map[string]bool{}
	for i := 0; i < n; i++ {
		id := fmt.Sprintf("sc-%03d", i)
		ids[id] = true
		if err := s.Put(ctx, &memoryrails.Memory{ID: id, Content: "x", Type: memoryrails.TypeFact, Embedding: emb}); err != nil {
			t.Fatalf("put %d: %v", i, err)
		}
	}

	// Scroll is what Manager.listAll uses for eviction; pages must not repeat or
	// skip, which the old numeric-offset List did.
	seen := map[string]bool{}
	cursor := ""
	for {
		page, next, err := s.Scroll(ctx, cursor, 50, "")
		if err != nil {
			t.Fatalf("scroll: %v", err)
		}
		for _, m := range page {
			if ids[m.ID] { // only count the ones this test inserted
				if seen[m.ID] {
					t.Fatalf("scroll returned a duplicate id %q", m.ID)
				}
				seen[m.ID] = true
			}
		}
		if next == "" {
			break
		}
		cursor = next
	}
	if len(seen) != n {
		t.Errorf("scroll missed memories: saw %d of %d", len(seen), n)
	}
}

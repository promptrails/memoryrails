package memoryrails

import (
	"context"
	"errors"
	"strings"
	"testing"
)

type failingExtractor struct{}

func (failingExtractor) Extract(context.Context, string) (Extraction, error) {
	return Extraction{}, errors.New("extract boom")
}

func TestConsolidateReportsPartialAddOnGraphError(t *testing.T) {
	store := newRecordingStore()
	con := &scriptedConsolidator{decisions: []Decision{{Action: ActionAdd, Content: "new"}}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithConsolidator(con), WithGraph(failingExtractor{}, NewInMemoryGraphStore()))

	res, err := mgr.Consolidate(context.Background(), "x", TypeFact, nil)
	if err == nil {
		t.Fatal("a failing extractor should surface an error")
	}
	if len(res.Added) != 1 {
		t.Fatalf("the persisted add must be reported despite the graph error, got %d", len(res.Added))
	}
	if _, ok := store.memories[res.Added[0].ID]; !ok {
		t.Error("the reported add should actually be stored")
	}
}

// scriptedConsolidator returns a fixed set of decisions and records what it saw.
type scriptedConsolidator struct {
	decisions []Decision
	sawCount  int
}

func (c *scriptedConsolidator) Decide(_ context.Context, _ string, existing []*Memory) ([]Decision, error) {
	c.sawCount = len(existing)
	return c.decisions, nil
}

func TestConsolidateAppliesDecisions(t *testing.T) {
	store := newRecordingStore()
	// Seed two existing memories the consolidator will update and delete.
	store.memories["old1"] = &Memory{ID: "old1", Content: "prefers dark mode", Type: TypeFact}
	store.memories["old2"] = &Memory{ID: "old2", Content: "lives in Berlin", Type: TypeFact}
	store.searchReturns = []SearchResult{
		{Memory: store.memories["old1"], Similarity: 0.95},
		{Memory: store.memories["old2"], Similarity: 0.8},
	}

	con := &scriptedConsolidator{decisions: []Decision{
		{Action: ActionUpdate, ID: "old1", Content: "prefers light mode"},
		{Action: ActionDelete, ID: "old2"},
		{Action: ActionAdd, Content: "uses a 27-inch monitor"},
		{Action: ActionNoop},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store, WithConsolidator(con))

	res, err := mgr.Consolidate(context.Background(), "prefers light mode now", TypeFact, nil)
	if err != nil {
		t.Fatalf("Consolidate: %v", err)
	}
	if con.sawCount != 2 {
		t.Errorf("consolidator should see 2 candidates, saw %d", con.sawCount)
	}
	if store.memories["old1"].Content != "prefers light mode" {
		t.Errorf("update not applied: %q", store.memories["old1"].Content)
	}
	if _, ok := store.memories["old2"]; ok {
		t.Error("delete not applied")
	}
	if len(res.Added) != 1 || res.Added[0].Content != "uses a 27-inch monitor" {
		t.Errorf("add not applied: %+v", res.Added)
	}
	if len(res.Updated) != 1 || len(res.Deleted) != 1 {
		t.Errorf("result mismatch: updated=%d deleted=%d", len(res.Updated), len(res.Deleted))
	}
}

func TestConsolidateIgnoresTargetsOutsideCandidates(t *testing.T) {
	store := newRecordingStore()
	// "outsider" exists in the store but is NOT among the search candidates.
	store.memories["outsider"] = &Memory{ID: "outsider", Content: "another user's memory"}
	store.memories["cand"] = &Memory{ID: "cand", Content: "a candidate"}
	store.searchReturns = []SearchResult{{Memory: store.memories["cand"], Similarity: 0.95}}

	// A misbehaving consolidator tries to delete and update memories it was
	// never shown.
	con := &scriptedConsolidator{decisions: []Decision{
		{Action: ActionDelete, ID: "outsider"},
		{Action: ActionUpdate, ID: "outsider", Content: "hijacked"},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store, WithConsolidator(con))

	if _, err := mgr.Consolidate(context.Background(), "x", TypeFact, nil); err != nil {
		t.Fatalf("Consolidate: %v", err)
	}
	if _, ok := store.memories["outsider"]; !ok {
		t.Error("a target outside the candidates must not be deleted")
	}
	if store.memories["outsider"].Content != "another user's memory" {
		t.Error("a target outside the candidates must not be updated")
	}
}

func TestConsolidateMultipleAddsGetDistinctIDs(t *testing.T) {
	store := newRecordingStore()
	con := &scriptedConsolidator{decisions: []Decision{
		{Action: ActionAdd, Content: "first"},
		{Action: ActionAdd, Content: "second"},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store, WithConsolidator(con))

	// A caller-supplied ID must not make the two adds collide (upsert).
	res, err := mgr.Consolidate(context.Background(), "x", TypeFact, nil, RememberOptions{ID: "fixed"})
	if err != nil {
		t.Fatalf("Consolidate: %v", err)
	}
	if len(res.Added) != 2 {
		t.Fatalf("expected 2 adds, got %d", len(res.Added))
	}
	if res.Added[0].ID == res.Added[1].ID {
		t.Error("multiple adds reused the same ID and overwrote each other")
	}
	if len(store.memories) != 2 {
		t.Errorf("expected 2 stored memories, got %d", len(store.memories))
	}
}

func TestConsolidateDefersPruneUntilBatchEnds(t *testing.T) {
	store := newRecordingStore()
	a := &Memory{ID: "A", Content: "a", Importance: 0.9}
	b := &Memory{ID: "B", Content: "b", Importance: 0.1}
	store.memories["A"] = a
	store.memories["B"] = b
	store.searchReturns = []SearchResult{{Memory: a, Similarity: 0.95}, {Memory: b, Similarity: 0.9}}

	// Add one, then delete A. With capacity 2 and pruning deferred to the end,
	// the batch ends at {B, new} = 2, so nothing is evicted and B survives.
	con := &scriptedConsolidator{decisions: []Decision{
		{Action: ActionAdd, Content: "new"},
		{Action: ActionDelete, ID: "A"},
	}}
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store,
		WithConsolidator(con), WithEviction(EvictionConfig{MaxMemories: 2, AutoPrune: true}))

	if _, err := mgr.Consolidate(context.Background(), "x", TypeFact, nil); err != nil {
		t.Fatalf("Consolidate: %v", err)
	}
	if _, ok := store.memories["B"]; !ok {
		t.Error("B was wrongly evicted by a mid-batch prune a later delete made room for")
	}
	if len(store.memories) != 2 {
		t.Errorf("expected 2 memories after the batch, got %d", len(store.memories))
	}
}

func TestConsolidateRequiresConsolidator(t *testing.T) {
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, newRecordingStore())
	if _, err := mgr.Consolidate(context.Background(), "x", TypeFact, nil); err == nil {
		t.Error("Consolidate without a consolidator should error")
	}
}

func TestParseDecisions(t *testing.T) {
	cases := map[string]string{
		"bare array":    `[{"action":"add","content":"x"},{"action":"noop"}]`,
		"decisions obj": `{"decisions":[{"action":"add","content":"x"},{"action":"noop"}]}`,
		"code fence":    "```json\n[{\"action\":\"add\",\"content\":\"x\"},{\"action\":\"noop\"}]\n```",
	}
	for name, raw := range cases {
		got, err := ParseDecisions([]byte(raw))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(got) != 2 || got[0].Action != ActionAdd || got[0].Content != "x" || got[1].Action != ActionNoop {
			t.Errorf("%s: unexpected %+v", name, got)
		}
	}

	if got, err := ParseDecisions([]byte("  ")); err != nil || got != nil {
		t.Errorf("empty input should be (nil,nil), got %+v %v", got, err)
	}
	if _, err := ParseDecisions([]byte("nonsense")); err == nil {
		t.Error("non-JSON should error")
	}
}

func TestBuildConsolidationPrompt(t *testing.T) {
	existing := []*Memory{{ID: "m1", Content: "prefers dark mode"}}
	p := BuildConsolidationPrompt("prefers light mode", existing)
	for _, want := range []string{"prefers light mode", "id=m1", "prefers dark mode", `"action"`} {
		if !strings.Contains(p, want) {
			t.Errorf("prompt missing %q", want)
		}
	}
	if !strings.Contains(BuildConsolidationPrompt("x", nil), "(none)") {
		t.Error("prompt with no existing memories should say (none)")
	}
}

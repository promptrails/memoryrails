package memoryrails

import (
	"context"
	"testing"
)

func TestScopeTagsMemoryOnRemember(t *testing.T) {
	store := newRecordingStore()
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store)

	mem, err := mgr.Remember(context.Background(), "prefers dark mode", TypeFact, map[string]any{"k": "v"},
		RememberOptions{Scope: Scope{UserID: "u1", SessionID: "s1"}})
	if err != nil {
		t.Fatalf("Remember: %v", err)
	}
	if mem.Metadata[scopeUserKey] != "u1" || mem.Metadata[scopeSessionKey] != "s1" {
		t.Errorf("scope not tagged: %+v", mem.Metadata)
	}
	if mem.Metadata["k"] != "v" {
		t.Errorf("caller metadata lost: %+v", mem.Metadata)
	}
}

func TestScopeFiltersRecall(t *testing.T) {
	store := newRecordingStore()
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store)

	_, err := mgr.Recall(context.Background(), "preferences", RecallOptions{
		Metadata: map[string]any{"topic": "ui"},
		Scope:    Scope{UserID: "u1", AgentID: "a1"},
	})
	if err != nil {
		t.Fatalf("Recall: %v", err)
	}
	md := store.lastSearch.Metadata
	if md[scopeUserKey] != "u1" || md[scopeAgentKey] != "a1" {
		t.Errorf("scope not pushed into the search filter: %+v", md)
	}
	if md["topic"] != "ui" {
		t.Errorf("caller metadata filter lost: %+v", md)
	}
	if _, ok := md[scopeSessionKey]; ok {
		t.Errorf("empty scope field must not be filtered on: %+v", md)
	}
}

func TestEmptyScopeDoesNotTouchMetadata(t *testing.T) {
	store := newRecordingStore()
	mgr := NewManager(&mockEmbedder{vector: []float32{1, 0}, dim: 2}, store)
	if _, err := mgr.Recall(context.Background(), "q", RecallOptions{}); err != nil {
		t.Fatalf("Recall: %v", err)
	}
	if store.lastSearch.Metadata != nil {
		t.Errorf("empty scope and no metadata should leave the filter nil, got %+v", store.lastSearch.Metadata)
	}
}

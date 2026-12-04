package memoryrails

import (
	"context"
	"sort"
)

// recordingStore is a test store that records the last SearchOptions it saw and
// can return a scripted set of search results, so tests can drive reranking,
// scoping and eviction without a real backend.
type recordingStore struct {
	memories      map[string]*Memory
	lastSearch    SearchOptions
	searchReturns []SearchResult // when non-nil, Search returns these (honoring Limit)
	deleted       []string
}

func newRecordingStore() *recordingStore {
	return &recordingStore{memories: make(map[string]*Memory)}
}

func (s *recordingStore) Put(_ context.Context, mem *Memory) error {
	s.memories[mem.ID] = mem
	return nil
}

func (s *recordingStore) Get(_ context.Context, id string) (*Memory, error) {
	return s.memories[id], nil
}

func (s *recordingStore) Search(_ context.Context, _ []float32, opts SearchOptions) ([]SearchResult, error) {
	s.lastSearch = opts
	results := s.searchReturns
	if results == nil {
		for _, m := range s.memories {
			results = append(results, SearchResult{Memory: m, Similarity: 0.9})
		}
	}
	if opts.Limit > 0 && len(results) > opts.Limit {
		results = results[:opts.Limit]
	}
	return results, nil
}

func (s *recordingStore) List(_ context.Context, opts ListOptions) ([]*Memory, error) {
	var list []*Memory
	for _, m := range s.memories {
		if opts.Type != "" && m.Type != opts.Type {
			continue
		}
		list = append(list, m)
	}
	// Stable order so tests are deterministic.
	sort.Slice(list, func(i, j int) bool { return list[i].ID < list[j].ID })

	// Honor Offset/Limit so pagination behavior can be tested.
	if opts.Offset > 0 {
		if opts.Offset >= len(list) {
			return nil, nil
		}
		list = list[opts.Offset:]
	}
	if opts.Limit > 0 && len(list) > opts.Limit {
		list = list[:opts.Limit]
	}
	return list, nil
}

func (s *recordingStore) Delete(_ context.Context, id string) error {
	delete(s.memories, id)
	s.deleted = append(s.deleted, id)
	return nil
}

func (s *recordingStore) Close() error { return nil }

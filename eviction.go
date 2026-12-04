package memoryrails

import (
	"context"
	"fmt"
	"sort"
	"time"
)

// EvictionConfig bounds how many memories are kept and how long. It is applied
// by [Manager.Prune], and automatically after each store when AutoPrune is set.
type EvictionConfig struct {
	// MaxMemories caps how many memories are kept; the lowest-importance ones
	// past the cap are evicted. 0 means no cap.
	MaxMemories int

	// TTL evicts memories not accessed (or, if never accessed, not created)
	// within this duration. 0 means no TTL.
	TTL time.Duration

	// AutoPrune runs Prune after each Remember/Consolidate when set. Off by
	// default, since pruning scans the store.
	AutoPrune bool
}

func (c EvictionConfig) enabled() bool {
	return c.MaxMemories > 0 || c.TTL > 0
}

// PruneOptions narrows what [Manager.Prune] considers, for example to one
// subject's memories.
type PruneOptions struct {
	// Scope limits pruning to memories in this scope. Zero value prunes all.
	Scope Scope

	// Type limits pruning to one memory type. Empty prunes all types.
	Type MemoryType
}

// Prune evicts memories per the configured [EvictionConfig]: first those past
// the TTL, then, if still over the cap, the lowest-importance ones. It returns
// how many were deleted. With no eviction configured it is a no-op.
func (m *Manager) Prune(ctx context.Context, opts ...PruneOptions) (int, error) {
	if !m.eviction.enabled() {
		return 0, nil
	}
	var opt PruneOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	all, err := m.listAll(ctx, opt.Type)
	if err != nil {
		return 0, err
	}
	memories := filterByScope(all, opt.Scope)

	now := time.Now()
	deleted := 0
	kept := memories[:0]
	for _, mem := range memories {
		if m.eviction.TTL > 0 && now.Sub(lastTouch(mem)) > m.eviction.TTL {
			if err := m.store.Delete(ctx, mem.ID); err != nil {
				return deleted, fmt.Errorf("memoryrails: delete %q failed: %w", mem.ID, err)
			}
			deleted++
			continue
		}
		kept = append(kept, mem)
	}

	if m.eviction.MaxMemories > 0 && len(kept) > m.eviction.MaxMemories {
		// Evict the least important first; break ties by oldest access.
		sort.SliceStable(kept, func(i, j int) bool {
			if kept[i].Importance != kept[j].Importance {
				return kept[i].Importance < kept[j].Importance
			}
			return lastTouch(kept[i]).Before(lastTouch(kept[j]))
		})
		for _, mem := range kept[:len(kept)-m.eviction.MaxMemories] {
			if err := m.store.Delete(ctx, mem.ID); err != nil {
				return deleted, fmt.Errorf("memoryrails: delete %q failed: %w", mem.ID, err)
			}
			deleted++
		}
	}
	return deleted, nil
}

// prunePageSize is how many memories listAll fetches per page.
const prunePageSize = 500

// Scroller is an optional [Store] capability: cursor-based traversal of every
// stored memory. Eviction uses it instead of offset pagination on backends
// whose listing is cursor-based (Qdrant), where a numeric offset cannot page
// correctly. A store that does not implement it is paged by offset.
//
// Scroll returns a page of memories and the cursor for the next page; an empty
// next cursor means the traversal is complete. The first call passes an empty
// cursor.
type Scroller interface {
	Scroll(ctx context.Context, cursor string, limit int, memType MemoryType) (memories []*Memory, next string, err error)
}

// listAll collects every memory so eviction sees the whole store, not just the
// store's default first page. It prefers a [Scroller] (cursor-based) and falls
// back to offset pagination, collecting the full set before any deletion so the
// traversal is not disturbed by deletes.
func (m *Manager) listAll(ctx context.Context, memType MemoryType) ([]*Memory, error) {
	if sc, ok := m.store.(Scroller); ok {
		var all []*Memory
		cursor := ""
		for {
			page, next, err := sc.Scroll(ctx, cursor, prunePageSize, memType)
			if err != nil {
				return nil, fmt.Errorf("memoryrails: scroll for prune failed: %w", err)
			}
			all = append(all, page...)
			if next == "" {
				return all, nil
			}
			cursor = next
		}
	}

	var all []*Memory
	for offset := 0; ; offset += prunePageSize {
		page, err := m.store.List(ctx, ListOptions{Type: memType, Limit: prunePageSize, Offset: offset})
		if err != nil {
			return nil, fmt.Errorf("memoryrails: list for prune failed: %w", err)
		}
		all = append(all, page...)
		if len(page) < prunePageSize {
			return all, nil
		}
	}
}

// filterByScope keeps the memories whose metadata carries every non-empty
// field of the scope. An empty scope keeps everything.
func filterByScope(memories []*Memory, scope Scope) []*Memory {
	if scope.empty() {
		return memories
	}
	want := scope.apply(nil)
	out := memories[:0]
	for _, mem := range memories {
		match := true
		for k, v := range want {
			if mem.Metadata[k] != v {
				match = false
				break
			}
		}
		if match {
			out = append(out, mem)
		}
	}
	return out
}

// lastTouch is when a memory was last accessed, falling back to when it was
// created if it has never been accessed.
func lastTouch(mem *Memory) time.Time {
	if !mem.LastAccessedAt.IsZero() {
		return mem.LastAccessedAt
	}
	return mem.CreatedAt
}

// maybeAutoPrune runs Prune when AutoPrune is configured, ignoring its count.
func (m *Manager) maybeAutoPrune(ctx context.Context) error {
	if !m.eviction.AutoPrune || !m.eviction.enabled() {
		return nil
	}
	_, err := m.Prune(ctx)
	return err
}

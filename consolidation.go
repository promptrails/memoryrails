package memoryrails

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

// ConsolidationAction is what to do with a candidate memory relative to the
// similar memories already stored.
type ConsolidationAction string

const (
	// ActionAdd stores the candidate as a new memory.
	ActionAdd ConsolidationAction = "add"

	// ActionUpdate replaces an existing memory's content (ID required).
	ActionUpdate ConsolidationAction = "update"

	// ActionDelete removes an existing memory (ID required), e.g. because the
	// candidate contradicts it.
	ActionDelete ConsolidationAction = "delete"

	// ActionNoop keeps everything as is (the candidate is redundant).
	ActionNoop ConsolidationAction = "noop"
)

// Decision is one operation a [Consolidator] chose. For add/update, Content is
// the text to store; for update/delete, ID names the existing memory.
type Decision struct {
	Action  ConsolidationAction `json:"action"`
	ID      string              `json:"id,omitempty"`
	Content string              `json:"content,omitempty"`
}

// Consolidator decides how a new memory relates to the ones already stored —
// whether to add it, update or delete an existing one, or do nothing — so new
// information revises old memories instead of piling up duplicates and
// contradictions.
//
// MemoryRails does not call an LLM itself; a Consolidator is where you plug one
// in. [BuildConsolidationPrompt] and [ParseDecisions] are the two halves of a
// standard LLM-backed implementation, so a Consolidator is usually a few lines:
//
//	func (c myLLM) Decide(ctx context.Context, candidate string, existing []*memoryrails.Memory) ([]memoryrails.Decision, error) {
//	    prompt := memoryrails.BuildConsolidationPrompt(candidate, existing)
//	    raw, err := c.llm.Complete(ctx, prompt)
//	    if err != nil { return nil, err }
//	    return memoryrails.ParseDecisions([]byte(raw))
//	}
type Consolidator interface {
	Decide(ctx context.Context, candidate string, existing []*Memory) ([]Decision, error)
}

// ConsolidationResult reports what [Manager.Consolidate] applied.
type ConsolidationResult struct {
	Decisions []Decision
	Added     []*Memory
	Updated   []*Memory
	Deleted   []string
}

// consolidationConfig tunes how many similar memories are shown to the
// consolidator and how similar they must be.
type consolidationConfig struct {
	candidateLimit     int
	candidateThreshold float64
}

// ConsolidatorOption configures [WithConsolidator].
type ConsolidatorOption func(*consolidationConfig)

// WithConsolidationCandidates sets how many of the most similar existing
// memories are shown to the consolidator. Default: 5.
func WithConsolidationCandidates(n int) ConsolidatorOption {
	return func(c *consolidationConfig) { c.candidateLimit = n }
}

// WithConsolidationThreshold sets the minimum similarity for an existing memory
// to be shown to the consolidator. Default: 0.7.
func WithConsolidationThreshold(t float64) ConsolidatorOption {
	return func(c *consolidationConfig) { c.candidateThreshold = t }
}

// Consolidate stores a candidate memory intelligently: it finds the similar
// memories already stored, asks the configured [Consolidator] what to do, and
// applies the result — adding, updating or deleting memories. It is the
// deduplicating counterpart to [Manager.Remember], which always appends.
//
// It errors if no consolidator is configured (see [WithConsolidator]).
func (m *Manager) Consolidate(ctx context.Context, content string, memType MemoryType, metadata map[string]any, opts ...RememberOptions) (*ConsolidationResult, error) {
	if m.consolidator == nil {
		return nil, fmt.Errorf("memoryrails: Consolidate requires a consolidator (see WithConsolidator)")
	}

	var opt RememberOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	embedding, err := m.embedder.Embed(ctx, content)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: embedding failed: %w", err)
	}

	// Find candidates by scope only, not the new memory's full metadata: a
	// contradiction to reconcile is a similar memory in the same subject, even
	// if it carries different provenance metadata (a different source, run, …).
	existing, err := m.store.Search(ctx, embedding, SearchOptions{
		Limit:     m.consolidation.candidateLimit,
		Threshold: m.consolidation.candidateThreshold,
		Type:      memType,
		Metadata:  opt.Scope.apply(nil),
	})
	if err != nil {
		return nil, fmt.Errorf("memoryrails: candidate search failed: %w", err)
	}
	candidates := make([]*Memory, len(existing))
	eligible := make(map[string]bool, len(existing))
	for i, r := range existing {
		candidates[i] = r.Memory
		eligible[r.Memory.ID] = true
	}

	decisions, err := m.consolidator.Decide(ctx, content, candidates)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: consolidator failed: %w", err)
	}

	result := &ConsolidationResult{Decisions: decisions}
	customIDUsed := false
	for _, d := range decisions {
		// An update/delete may only touch a memory that was offered as a
		// candidate, so a consolidator cannot reach outside the scope/type it
		// was given (or invent an ID) to modify an unrelated memory.
		if (d.Action == ActionUpdate || d.Action == ActionDelete) && !eligible[d.ID] {
			continue
		}
		switch d.Action {
		case ActionAdd:
			text := d.Content
			if text == "" {
				text = content
			}
			// A fixed opt.ID can serve only one add; later adds get a fresh ID
			// so they are not silently upserted over the first.
			addOpt := opt
			if customIDUsed {
				addOpt.ID = ""
			}
			if opt.ID != "" {
				customIDUsed = true
			}
			// autoPrune is deferred to the end of the batch (below), so an add
			// cannot evict a memory a later delete would have made room for.
			added, err := m.remember(ctx, text, memType, metadata, addOpt, false)
			// The memory may be persisted even when graph population then fails;
			// record it so the caller can see (and clean up) the partial write.
			if added != nil {
				result.Added = append(result.Added, added)
			}
			if err != nil {
				return result, err
			}
		case ActionUpdate:
			updated, err := m.updateContent(ctx, d.ID, d.Content)
			if err != nil {
				return result, err
			}
			if updated != nil {
				result.Updated = append(result.Updated, updated)
			}
		case ActionDelete:
			if d.ID == "" {
				continue
			}
			if err := m.store.Delete(ctx, d.ID); err != nil {
				return result, fmt.Errorf("memoryrails: delete %q failed: %w", d.ID, err)
			}
			result.Deleted = append(result.Deleted, d.ID)
		case ActionNoop:
			// nothing
		default:
			return result, fmt.Errorf("memoryrails: unknown consolidation action %q", d.Action)
		}
	}

	// Prune once after the whole batch, so a revise-only consolidation still
	// enforces TTL/capacity (an add prunes via Remember, but update/delete/noop
	// would not otherwise).
	if err := m.maybeAutoPrune(ctx); err != nil {
		return result, err
	}
	return result, nil
}

// updateContent re-embeds and stores new content for an existing memory,
// keeping its other fields. A missing memory is a no-op (nil, nil).
func (m *Manager) updateContent(ctx context.Context, id, content string) (*Memory, error) {
	if id == "" {
		return nil, fmt.Errorf("memoryrails: update needs a memory id")
	}
	mem, err := m.store.Get(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: get %q failed: %w", id, err)
	}
	if mem == nil {
		return nil, nil
	}
	embedding, err := m.embedder.Embed(ctx, content)
	if err != nil {
		return nil, fmt.Errorf("memoryrails: embedding failed: %w", err)
	}
	mem.Content = content
	mem.Embedding = embedding
	mem.UpdatedAt = time.Now()
	if err := m.store.Put(ctx, mem); err != nil {
		return nil, fmt.Errorf("memoryrails: store put failed: %w", err)
	}
	return mem, nil
}

// BuildConsolidationPrompt renders the standard instruction that asks a model
// to compare a candidate memory with the existing ones and return the
// operations to apply as JSON that [ParseDecisions] reads. It is a convenience
// for writing a [Consolidator]; use your own prompt when you need to.
func BuildConsolidationPrompt(candidate string, existing []*Memory) string {
	var b strings.Builder
	b.WriteString(`You maintain an agent's long-term memory. Given a NEW candidate memory and the EXISTING memories most similar to it, decide how to reconcile them.

Return ONLY a JSON array of operations, each an object:
  {"action":"add"}                              - store the candidate as a new memory
  {"action":"update","id":"<id>","content":"<revised text>"} - the candidate revises an existing memory
  {"action":"delete","id":"<id>"}               - an existing memory is now wrong; remove it
  {"action":"noop"}                             - the candidate adds nothing new

Rules: prefer update over add when the candidate refines an existing memory; use delete when the candidate contradicts one; use noop when it is redundant. Return an empty array [] to do nothing.

NEW candidate:
`)
	b.WriteString(candidate)
	b.WriteString("\n\nEXISTING memories:\n")
	if len(existing) == 0 {
		b.WriteString("(none)\n")
	}
	for _, mem := range existing {
		fmt.Fprintf(&b, "- id=%s: %s\n", mem.ID, mem.Content)
	}
	b.WriteString("\nJSON operations:")
	return b.String()
}

// ParseDecisions reads the operations a model returned. It accepts a bare JSON
// array, an object with a "decisions" (or "operations") array, and output
// wrapped in a ```json code fence, so a model's reply usually parses without
// massaging.
func ParseDecisions(raw []byte) ([]Decision, error) {
	raw = bytes.TrimSpace(stripCodeFence(raw))
	if len(raw) == 0 {
		return nil, nil
	}

	switch raw[0] {
	case '[':
		var decisions []Decision
		if err := json.Unmarshal(raw, &decisions); err != nil {
			return nil, fmt.Errorf("memoryrails: parse decisions: %w", err)
		}
		return decisions, nil
	case '{':
		var wrapper struct {
			Decisions  []Decision `json:"decisions"`
			Operations []Decision `json:"operations"`
		}
		if err := json.Unmarshal(raw, &wrapper); err != nil {
			return nil, fmt.Errorf("memoryrails: parse decisions: %w", err)
		}
		if wrapper.Decisions != nil {
			return wrapper.Decisions, nil
		}
		return wrapper.Operations, nil
	default:
		return nil, fmt.Errorf("memoryrails: parse decisions: expected a JSON array or object")
	}
}

// stripCodeFence removes a leading ```json / ``` fence and its closing fence.
func stripCodeFence(raw []byte) []byte {
	s := bytes.TrimSpace(raw)
	if !bytes.HasPrefix(s, []byte("```")) {
		return raw
	}
	if nl := bytes.IndexByte(s, '\n'); nl >= 0 {
		s = s[nl+1:]
	}
	if i := bytes.LastIndex(s, []byte("```")); i >= 0 {
		s = s[:i]
	}
	return s
}

package memoryrails

import (
	"bytes"
	"encoding/json"
)

// Scope isolates memories by subject — a user, a session, an agent — so a
// recall sees only the memories that belong to the same subject. It is carried
// as reserved metadata keys, so every store filters on it with the metadata
// matching it already does; no store needs to know about scoping.
//
// Set it on [RememberOptions] when storing and on [RecallOptions] when
// recalling. An empty field is not part of the scope (it matches any value),
// so a Scope with only UserID isolates by user across all sessions.
type Scope struct {
	UserID    string
	SessionID string
	AgentID   string
}

// Reserved metadata keys that carry a [Scope]. The double-underscore prefix
// keeps them clear of caller metadata.
const (
	scopeUserKey    = "__user_id"
	scopeSessionKey = "__session_id"
	scopeAgentKey   = "__agent_id"
)

// empty reports whether the scope narrows anything.
func (s Scope) empty() bool {
	return s.UserID == "" && s.SessionID == "" && s.AgentID == ""
}

// apply returns a copy of md with the scope's non-empty fields set as reserved
// keys. It never mutates the input, and nil md is fine.
func (s Scope) apply(md map[string]any) map[string]any {
	if s.empty() {
		return md
	}
	out := make(map[string]any, len(md)+3)
	for k, v := range md {
		out[k] = v
	}
	if s.UserID != "" {
		out[scopeUserKey] = s.UserID
	}
	if s.SessionID != "" {
		out[scopeSessionKey] = s.SessionID
	}
	if s.AgentID != "" {
		out[scopeAgentKey] = s.AgentID
	}
	return out
}

// matchMetadata reports whether memMeta contains every key of filter with an
// equal value. Equality is JSON-structural, so an int filter matches a float64
// decoded from JSON, and nested maps/slices compare by value instead of
// panicking on an incomparable interface.
func matchMetadata(memMeta, filter map[string]any) bool {
	for k, want := range filter {
		got, ok := memMeta[k]
		if !ok || !jsonEqual(got, want) {
			return false
		}
	}
	return true
}

// jsonEqual compares two values by their JSON encoding.
func jsonEqual(a, b any) bool {
	ba, err1 := json.Marshal(a)
	bb, err2 := json.Marshal(b)
	if err1 != nil || err2 != nil {
		return false
	}
	return bytes.Equal(ba, bb)
}

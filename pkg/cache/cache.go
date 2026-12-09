package cache

import (
	"bufio"
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
)

// Entry represents a cached LLM completion.
type Entry struct {
	Key              string `json:"key"`
	Content          string `json:"content"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
}

// Store provides a thread-safe bounded LRU cache with optional JSONL persistence.
type Store struct {
	mu         sync.Mutex
	maxEntries int
	items      map[string]*list.Element
	order      *list.List
	filePath   string
	hits       atomic.Int64
	misses     atomic.Int64
}

// New creates an in-memory bounded cache, optionally backed by a JSONL file on disk.
func New(maxEntries int, filePath string) (*Store, error) {
	if maxEntries <= 0 {
		maxEntries = 10000
	}
	s := &Store{
		maxEntries: maxEntries,
		items:      make(map[string]*list.Element),
		order:      list.New(),
		filePath:   filePath,
	}
	if filePath != "" {
		if err := s.loadFromDisk(); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// ComputeKey produces a deterministic SHA-256 key for a completion request.
func ComputeKey(provider, model string, temperature float64, systemPrompt, userPrompt string, extra ...string) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%s|%.4f|%d|%s|%d|%s",
		provider, model, temperature, len(systemPrompt), systemPrompt, len(userPrompt), userPrompt)
	for _, ex := range extra {
		fmt.Fprintf(h, "|%d|%s", len(ex), ex)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Get retrieves a cached entry if present.
func (s *Store) Get(key string) (Entry, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if el, ok := s.items[key]; ok {
		s.order.MoveToFront(el)
		s.hits.Add(1)
		return el.Value.(Entry), true
	}
	s.misses.Add(1)
	return Entry{}, false
}

// Put stores an entry in memory and appends to disk if configured.
func (s *Store) Put(e Entry) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if el, ok := s.items[e.Key]; ok {
		el.Value = e
		s.order.MoveToFront(el)
		return nil
	}

	el := s.order.PushFront(e)
	s.items[e.Key] = el
	for s.order.Len() > s.maxEntries {
		oldest := s.order.Back()
		if oldest == nil {
			break
		}
		s.order.Remove(oldest)
		delete(s.items, oldest.Value.(Entry).Key)
	}

	if s.filePath != "" {
		return s.appendToDisk(e)
	}
	return nil
}

// Stats returns cache hits, misses, and current entry count.
func (s *Store) Stats() (hits, misses int64, size int) {
	s.mu.Lock()
	size = len(s.items)
	s.mu.Unlock()
	return s.hits.Load(), s.misses.Load(), size
}

func (s *Store) loadFromDisk() error {
	f, err := os.Open(s.filePath)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open cache file: %w", err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	// Support large completion responses up to 1MB per line.
	scanner.Buffer(make([]byte, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var e Entry
		if err := json.Unmarshal(line, &e); err != nil {
			continue
		}
		if el, ok := s.items[e.Key]; ok {
			el.Value = e
			s.order.MoveToFront(el)
		} else {
			el := s.order.PushFront(e)
			s.items[e.Key] = el
			if s.order.Len() > s.maxEntries {
				oldest := s.order.Back()
				if oldest != nil {
					s.order.Remove(oldest)
					delete(s.items, oldest.Value.(Entry).Key)
				}
			}
		}
	}
	return scanner.Err()
}

func (s *Store) appendToDisk(e Entry) error {
	if err := os.MkdirAll(filepath.Dir(s.filePath), 0o755); err != nil {
		return fmt.Errorf("create cache dir: %w", err)
	}
	f, err := os.OpenFile(s.filePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fmt.Errorf("open cache for append: %w", err)
	}
	defer f.Close()

	data, err := json.Marshal(e)
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	return err
}

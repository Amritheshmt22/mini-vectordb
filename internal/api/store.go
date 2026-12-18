// Package api exposes the HNSW index over HTTP and owns the collection
// lifecycle: create, insert, search, delete, stats, snapshot.
//
// A collection is one index with its own dimensionality, metric and tuning.
// The store keeps them in memory and can save them to a directory, because an
// approximate index that forgets everything on restart is a demo, not a store.
package api

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/Amritheshmt22/mini-vectordb/internal/hnsw"
)

// ErrCollectionExists is returned when Create is asked for a name already in
// use. It is a sentinel so the HTTP layer can answer 409 instead of 400.
var ErrCollectionExists = errors.New("collection already exists")

// Collection is a named index plus the lock that guards its graph. The hnsw
// index is already safe for concurrent use; this lock only serialises the
// operations that must not interleave, such as create-then-insert during load.
type Collection struct {
	Name  string
	Index *hnsw.Index

	mu sync.RWMutex
}

// Store is a set of collections, optionally backed by a directory of gob files.
type Store struct {
	mu          sync.RWMutex
	collections map[string]*Collection
	dir         string
}

// NewStore creates an empty store. An empty dir means nothing is written to
// disk; otherwise every snapshot writes one file per collection.
func NewStore(dir string) *Store {
	return &Store{collections: map[string]*Collection{}, dir: dir}
}

// Dir reports where snapshots go.
func (s *Store) Dir() string { return s.dir }

// Create makes a collection. Creating an existing name is an error rather than
// a silent replacement, so a client cannot wipe a collection by accident.
func (s *Store) Create(name, metric string, cfg hnsw.Config) (*Collection, error) {
	if err := validName(name); err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.collections[name]; ok {
		return nil, fmt.Errorf("%w: %q", ErrCollectionExists, name)
	}
	c := &Collection{Name: name, Index: hnsw.New(cfg, metric)}
	s.collections[name] = c
	return c, nil
}

// Get returns a collection by name.
func (s *Store) Get(name string) (*Collection, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	c, ok := s.collections[name]
	return c, ok
}

// Drop removes a collection.
func (s *Store) Drop(name string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.collections[name]; !ok {
		return false
	}
	delete(s.collections, name)
	if s.dir != "" {
		os.Remove(filepath.Join(s.dir, name+".gob"))
	}
	return true
}

// Names lists collections in a stable order.
func (s *Store) Names() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]string, 0, len(s.collections))
	for name := range s.collections {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// Snapshot writes every collection to the store directory. Each file is
// written to a temporary name and renamed, so a crash mid-write leaves the
// previous snapshot intact instead of a half-written file.
func (s *Store) Snapshot() (int, error) {
	if s.dir == "" {
		return 0, fmt.Errorf("no data directory configured")
	}
	if err := os.MkdirAll(s.dir, 0o755); err != nil {
		return 0, err
	}

	s.mu.RLock()
	names := make([]string, 0, len(s.collections))
	for name := range s.collections {
		names = append(names, name)
	}
	s.mu.RUnlock()
	sort.Strings(names)

	written := 0
	for _, name := range names {
		c, ok := s.Get(name)
		if !ok {
			continue
		}
		final := filepath.Join(s.dir, name+".gob")
		tmp := final + ".tmp"
		f, err := os.Create(tmp)
		if err != nil {
			return written, err
		}
		if err := c.Index.Save(f); err != nil {
			f.Close()
			os.Remove(tmp)
			return written, fmt.Errorf("save %s: %w", name, err)
		}
		if err := f.Close(); err != nil {
			os.Remove(tmp)
			return written, err
		}
		if err := os.Rename(tmp, final); err != nil {
			return written, err
		}
		written++
	}
	return written, nil
}

// Load reads every *.gob file in the store directory into a collection named
// after the file. A file that fails to decode is reported and skipped, so one
// damaged collection does not stop the server from starting.
func (s *Store) Load() (int, []error) {
	if s.dir == "" {
		return 0, nil
	}
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil
		}
		return 0, []error{err}
	}

	loaded := 0
	var errs []error
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".gob") {
			continue
		}
		name := strings.TrimSuffix(e.Name(), ".gob")
		f, err := os.Open(filepath.Join(s.dir, e.Name()))
		if err != nil {
			errs = append(errs, fmt.Errorf("open %s: %w", name, err))
			continue
		}
		ix := hnsw.New(hnsw.DefaultConfig(), "cosine")
		err = ix.Load(f)
		f.Close()
		if err != nil {
			errs = append(errs, fmt.Errorf("load %s: %w", name, err))
			continue
		}
		s.mu.Lock()
		s.collections[name] = &Collection{Name: name, Index: ix}
		s.mu.Unlock()
		loaded++
	}
	return loaded, errs
}

// validName keeps names to characters that are safe as a file name and in a URL
// path, so a collection name can never escape the data directory.
func validName(name string) error {
	if name == "" || len(name) > 64 {
		return fmt.Errorf("collection name must be 1 to 64 characters")
	}
	for _, r := range name {
		ok := r == '-' || r == '_' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
		if !ok {
			return fmt.Errorf("collection name %q may only contain letters, digits, hyphen and underscore", name)
		}
	}
	return nil
}

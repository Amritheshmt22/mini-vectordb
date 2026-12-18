// Package hnsw implements a Hierarchical Navigable Small World graph index:
// an approximate nearest-neighbour index built from the 2016 Malkov and
// Yashunin paper, written from scratch.
//
// The idea: every vector is a node. Nodes are grouped into layers, and each
// layer is a navigable graph where every node is linked to a few close
// neighbours. A search enters at the top layer, which is sparse and lets it
// travel across the whole space in a handful of hops, then drops a layer and
// refines. The bottom layer holds every node and produces the final answers.
//
// Search is approximate: it can miss a true neighbour because the greedy walk
// only follows edges that exist. The knob that buys accuracy is ef, the size of
// the result set kept during the walk. Recall against brute force is measured
// in the tests and the benchmark, because "it returns k things" proves nothing.
package hnsw

import (
	"container/heap"
	"encoding/gob"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"sort"
	"sync"

	"github.com/Amritheshmt22/mini-vectordb/internal/distance"
)

var (
	// ErrDimension means a vector does not match the index dimensionality.
	ErrDimension = errors.New("hnsw: vector dimension does not match index")
	// ErrExists means the id is already in the index.
	ErrExists = errors.New("hnsw: id already exists")
	// ErrNotFound means the id is not in the index.
	ErrNotFound = errors.New("hnsw: id not found")
)

// Config holds the four numbers that decide the accuracy/speed tradeoff.
type Config struct {
	// M is the number of neighbours kept per node on layers above 0. Higher
	// means a better connected graph and more memory.
	M int
	// Mmax0 is the neighbour cap on layer 0, where every node lives. The paper
	// recommends 2*M.
	Mmax0 int
	// EfConstruction is the candidate-set size while inserting. Higher means a
	// better graph, built more slowly.
	EfConstruction int
	// EfSearch is the default candidate-set size while searching.
	EfSearch int
	// Seed makes the random layer assignment reproducible.
	Seed int64
}

// DefaultConfig is a reasonable starting point for up to a few hundred
// thousand vectors of moderate dimension.
func DefaultConfig() Config {
	return Config{M: 16, Mmax0: 32, EfConstruction: 200, EfSearch: 64, Seed: 1}
}

func (c Config) normalized() Config {
	if c.M <= 0 {
		c.M = 16
	}
	if c.Mmax0 <= 0 {
		c.Mmax0 = 2 * c.M
	}
	if c.EfConstruction <= 0 {
		c.EfConstruction = 200
	}
	if c.EfSearch <= 0 {
		c.EfSearch = 64
	}
	return c
}

// Result is one hit: the id, its distance under the index metric, and the
// stored vector.
type Result struct {
	ID     uint64
	Dist   float32
	Vector []float32
}

type node struct {
	id     uint64
	vector []float32
	// neighbors[level] lists neighbour ids on that level. A node on level L
	// has slices for levels 0..L.
	neighbors [][]uint64
}

// Index is a single-collection HNSW graph. It is safe for concurrent use:
// searches take a read lock, inserts and deletes take the write lock.
type Index struct {
	mu       sync.RWMutex
	cfg      Config
	metric   distance.Metric
	metricID string
	dim      int
	nodes    map[uint64]*node
	deleted  map[uint64]struct{}
	entry    uint64
	hasEntry bool
	maxLevel int
	rng      *rand.Rand
	mL       float64
}

// New creates an empty index. Dimension is fixed on the first insert, so the
// index can be created before its vectors are known.
func New(cfg Config, metricName string) *Index {
	cfg = cfg.normalized()
	return &Index{
		cfg:      cfg,
		metric:   distance.ByName(metricName),
		metricID: metricName,
		nodes:    make(map[uint64]*node),
		deleted:  make(map[uint64]struct{}),
		rng:      rand.New(rand.NewSource(cfg.Seed)),
		mL:       1 / math.Log(float64(cfg.M)),
	}
}

// Len reports how many live (not deleted) vectors the index holds.
func (ix *Index) Len() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return len(ix.nodes) - len(ix.deleted)
}

// Dim reports the index dimensionality, or 0 before the first insert.
func (ix *Index) Dim() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return ix.dim
}

// Config returns the effective configuration.
func (ix *Index) Config() Config { return ix.cfg }

// Metric returns the metric name the index was created with.
func (ix *Index) Metric() string { return ix.metricID }

// Levels reports the height of the graph, which is useful when inspecting a
// freshly built index.
func (ix *Index) Levels() int {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	if !ix.hasEntry {
		return 0
	}
	return ix.maxLevel + 1
}

// randomLevel draws the top layer for a new node from an exponential
// distribution: about 1/M nodes reach layer 1, 1/M^2 reach layer 2, and so on.
// That is what makes the upper layers sparse enough to cross in a few hops.
func (ix *Index) randomLevel() int {
	r := ix.rng.Float64()
	if r == 0 {
		r = 1e-12
	}
	return int(-math.Log(r) * ix.mL)
}

// Insert adds a vector under the given id. The id must be new; use Delete
// first to replace a vector, which keeps the "no silent overwrite" rule.
func (ix *Index) Insert(id uint64, vec []float32) error {
	if len(vec) == 0 {
		return fmt.Errorf("%w: empty vector", ErrDimension)
	}

	ix.mu.Lock()
	defer ix.mu.Unlock()

	if ix.dim == 0 {
		ix.dim = len(vec)
	} else if len(vec) != ix.dim {
		return fmt.Errorf("%w: got %d, index is %d", ErrDimension, len(vec), ix.dim)
	}
	if _, ok := ix.nodes[id]; ok {
		return fmt.Errorf("%w: %d", ErrExists, id)
	}

	// Copy the vector: the caller may reuse its buffer.
	stored := make([]float32, len(vec))
	copy(stored, vec)

	level := ix.randomLevel()
	n := &node{id: id, vector: stored, neighbors: make([][]uint64, level+1)}
	ix.nodes[id] = n

	if !ix.hasEntry {
		ix.entry = id
		ix.hasEntry = true
		ix.maxLevel = level
		return nil
	}

	// Phase 1: descend the upper layers greedily, one nearest neighbour per
	// layer, to arrive close to the query before doing real work.
	ep := ix.entry
	for lc := ix.maxLevel; lc > level; lc-- {
		ep = ix.greedy(stored, ep, lc)
	}

	// Phase 2: on every layer the new node belongs to, find ef candidates,
	// pick M of them as neighbours, and add the reverse edges.
	for lc := min(level, ix.maxLevel); lc >= 0; lc-- {
		found := ix.searchLayer(stored, ep, ix.cfg.EfConstruction, lc)
		limit := ix.cfg.M
		if lc == 0 {
			limit = ix.cfg.Mmax0
		}
		chosen := ix.selectNeighbors(stored, found, limit)
		n.neighbors[lc] = chosen
		for _, nb := range chosen {
			ix.link(nb, id, lc)
		}
		if len(found) > 0 {
			ep = found[0].id
		}
	}

	if level > ix.maxLevel {
		ix.maxLevel = level
		ix.entry = id
	}
	return nil
}

// link adds id to the neighbour list of owner on the given layer, then prunes
// owner's list back to the cap using the same diversity heuristic. Without the
// prune, a hub node would accumulate edges until search turned linear.
func (ix *Index) link(owner, id uint64, level int) {
	on, ok := ix.nodes[owner]
	if !ok || level >= len(on.neighbors) {
		return
	}
	on.neighbors[level] = append(on.neighbors[level], id)

	limit := ix.cfg.M
	if level == 0 {
		limit = ix.cfg.Mmax0
	}
	if len(on.neighbors[level]) <= limit {
		return
	}

	// Re-select from the current list, scored against the owner's own vector.
	cands := make([]item, 0, len(on.neighbors[level]))
	for _, nid := range on.neighbors[level] {
		if nb, ok := ix.nodes[nid]; ok {
			cands = append(cands, item{id: nid, dist: ix.metric(on.vector, nb.vector)})
		}
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].dist < cands[j].dist })
	on.neighbors[level] = ix.selectNeighbors(on.vector, cands, limit)
}

// selectNeighbors is the paper's heuristic (Algorithm 4, keepPruned=true).
//
// Taking the M nearest candidates outright makes clusters collapse onto each
// other: a point on the edge of a dense cluster links only to points inside it,
// so the graph has no edge leading out and a search that enters the cluster
// cannot leave. The heuristic keeps a candidate only when it is closer to the
// query than to every neighbour already chosen, which forces edges in
// different directions. Remaining slots are then filled with the pruned
// candidates so the node still has M edges.
func (ix *Index) selectNeighbors(query []float32, cands []item, m int) []uint64 {
	if len(cands) == 0 || m <= 0 {
		return nil
	}
	sorted := make([]item, len(cands))
	copy(sorted, cands)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].dist < sorted[j].dist })

	chosen := make([]uint64, 0, m)
	pruned := make([]item, 0, len(sorted))
	for _, c := range sorted {
		if len(chosen) >= m {
			break
		}
		cn, ok := ix.nodes[c.id]
		if !ok {
			continue
		}
		keep := true
		for _, cid := range chosen {
			if d := ix.metric(cn.vector, ix.nodes[cid].vector); d < c.dist {
				keep = false
				break
			}
		}
		if keep {
			chosen = append(chosen, c.id)
		} else {
			pruned = append(pruned, c)
		}
	}
	for _, c := range pruned {
		if len(chosen) >= m {
			break
		}
		chosen = append(chosen, c.id)
	}
	return chosen
}

// greedy walks the graph on one layer, always moving to a closer neighbour,
// and returns where it stopped. This is the O(log n)-ish descent that makes
// HNSW fast: one neighbour check per hop, no candidate set.
func (ix *Index) greedy(query []float32, ep uint64, level int) uint64 {
	best := ep
	bestDist := ix.distTo(query, ep)
	for {
		moved := false
		n, ok := ix.nodes[best]
		if !ok || level >= len(n.neighbors) {
			return best
		}
		for _, nb := range n.neighbors[level] {
			if d := ix.distTo(query, nb); d < bestDist {
				best, bestDist, moved = nb, d, true
			}
		}
		if !moved {
			return best
		}
	}
}

func (ix *Index) distTo(query []float32, id uint64) float32 {
	n, ok := ix.nodes[id]
	if !ok {
		return float32(math.Inf(1))
	}
	return ix.metric(query, n.vector)
}

// searchLayer is Algorithm 2: a best-first walk that keeps at most ef results
// and stops when the nearest unexplored candidate is farther than the worst
// result it already holds. Returned candidates are sorted nearest first.
func (ix *Index) searchLayer(query []float32, ep uint64, ef int, level int) []item {
	if ef < 1 {
		ef = 1
	}
	visited := map[uint64]struct{}{ep: {}}

	cands := &minHeap{{id: ep, dist: ix.distTo(query, ep)}}
	results := &maxHeap{{id: ep, dist: ix.distTo(query, ep)}}

	for cands.Len() > 0 {
		nearest := (*cands)[0]
		worst := (*results)[0]
		if nearest.dist > worst.dist && results.Len() >= ef {
			break
		}
		heap.Pop(cands)

		n, ok := ix.nodes[nearest.id]
		if !ok || level >= len(n.neighbors) {
			continue
		}
		for _, nb := range n.neighbors[level] {
			if _, seen := visited[nb]; seen {
				continue
			}
			visited[nb] = struct{}{}
			d := ix.distTo(query, nb)
			if results.Len() < ef || d < (*results)[0].dist {
				heap.Push(cands, item{id: nb, dist: d})
				heap.Push(results, item{id: nb, dist: d})
				if results.Len() > ef {
					heap.Pop(results)
				}
			}
		}
	}

	out := make([]item, results.Len())
	for i := len(out) - 1; i >= 0; i-- {
		out[i] = heap.Pop(results).(item)
	}
	return out
}

// Search returns up to k approximate nearest neighbours of query. ef overrides
// the configured EfSearch when it is larger, which lets a caller trade time for
// recall on a single query.
func (ix *Index) Search(query []float32, k int, ef int) ([]Result, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return ix.searchLocked(query, k, ef)
}

func (ix *Index) searchLocked(query []float32, k int, ef int) ([]Result, error) {
	// An index with nothing in it has no dimensionality to check a query
	// against, so an empty index answers "no results" instead of rejecting the
	// query. A client can then search a collection it has not filled yet.
	if !ix.hasEntry {
		return nil, nil
	}
	if len(query) != ix.dim {
		return nil, fmt.Errorf("%w: got %d, index is %d", ErrDimension, len(query), ix.dim)
	}
	if k <= 0 {
		return nil, nil
	}
	if ef < k {
		ef = k
	}
	if ef < ix.cfg.EfSearch {
		ef = ix.cfg.EfSearch
	}

	ep := ix.entry
	for lc := ix.maxLevel; lc >= 1; lc-- {
		ep = ix.greedy(query, ep, lc)
	}
	found := ix.searchLayer(query, ep, ef, 0)

	out := make([]Result, 0, k)
	for _, it := range found {
		if _, gone := ix.deleted[it.id]; gone {
			continue
		}
		out = append(out, Result{ID: it.id, Dist: it.dist, Vector: ix.nodes[it.id].vector})
		if len(out) == k {
			break
		}
	}
	return out, nil
}

// SearchExact is brute force over every live vector. It exists so recall can
// be measured against ground truth, and so small collections can be answered
// exactly instead of approximately.
func (ix *Index) SearchExact(query []float32, k int) ([]Result, error) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	if len(query) != ix.dim {
		return nil, fmt.Errorf("%w: got %d, index is %d", ErrDimension, len(query), ix.dim)
	}
	if k <= 0 {
		return nil, nil
	}
	all := make([]item, 0, len(ix.nodes))
	for id := range ix.nodes {
		if _, gone := ix.deleted[id]; gone {
			continue
		}
		all = append(all, item{id: id, dist: ix.metric(query, ix.nodes[id].vector)})
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].dist != all[j].dist {
			return all[i].dist < all[j].dist
		}
		return all[i].id < all[j].id
	})
	if len(all) > k {
		all = all[:k]
	}
	out := make([]Result, len(all))
	for i, it := range all {
		out[i] = Result{ID: it.id, Dist: it.dist, Vector: ix.nodes[it.id].vector}
	}
	return out, nil
}

// Delete marks an id as gone. The graph keeps the node as a routing hop,
// because removing it would strand its neighbours, but search filters it out.
// This is the standard tombstone approach: cheap and correct for reads, at the
// cost of memory that only a rebuild reclaims.
func (ix *Index) Delete(id uint64) error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if _, ok := ix.nodes[id]; !ok {
		return fmt.Errorf("%w: %d", ErrNotFound, id)
	}
	// A second delete of the same id is an error, not a silent success: the
	// caller needs to know the id was already gone. The API test caught this
	// returning 200 for a repeat delete.
	if _, gone := ix.deleted[id]; gone {
		return fmt.Errorf("%w: %d (already deleted)", ErrNotFound, id)
	}
	ix.deleted[id] = struct{}{}
	return nil
}

// Get returns a stored vector by id.
func (ix *Index) Get(id uint64) ([]float32, bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	n, ok := ix.nodes[id]
	if !ok {
		return nil, false
	}
	if _, gone := ix.deleted[id]; gone {
		return nil, false
	}
	return n.vector, true
}

// Stats describes the graph, mostly for inspecting how the random layer
// assignment actually came out.
type Stats struct {
	Size            int            `json:"size"`
	Deleted         int            `json:"deleted"`
	Dim             int            `json:"dim"`
	Metric          string         `json:"metric"`
	Levels          int            `json:"levels"`
	NodesPerLevel   map[int]int    `json:"nodes_per_level"`
	MeanDegreeByLvl map[int]string `json:"mean_degree_by_level"`
	Config          Config         `json:"config"`
}

// Stats computes the summary above.
func (ix *Index) Stats() Stats {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	s := Stats{
		Size:            len(ix.nodes) - len(ix.deleted),
		Deleted:         len(ix.deleted),
		Dim:             ix.dim,
		Metric:          ix.metricID,
		NodesPerLevel:   map[int]int{},
		MeanDegreeByLvl: map[int]string{},
		Config:          ix.cfg,
	}
	if ix.hasEntry {
		s.Levels = ix.maxLevel + 1
	}
	degreeSum := map[int]int{}
	for _, n := range ix.nodes {
		for lc, nb := range n.neighbors {
			s.NodesPerLevel[lc]++
			degreeSum[lc] += len(nb)
		}
	}
	for lc, sum := range degreeSum {
		count := s.NodesPerLevel[lc]
		if count > 0 {
			s.MeanDegreeByLvl[lc] = fmt.Sprintf("%.1f", float64(sum)/float64(count))
		}
	}
	return s
}

// --- persistence -----------------------------------------------------------
//
// The graph is saved with encoding/gob: a flat list of nodes, each with its
// vector and per-layer neighbour ids. gob is used because it round-trips
// uint64 slices and float32 slices without a schema, and because the on-disk
// format only has to be readable by this program.

type snapNode struct {
	ID        uint64
	Vector    []float32
	Neighbors [][]uint64
}

type snapshot struct {
	Config   Config
	Metric   string
	Dim      int
	Entry    uint64
	HasEntry bool
	MaxLevel int
	Nodes    []snapNode
	Deleted  []uint64
}

// Save writes the whole graph to w.
func (ix *Index) Save(w io.Writer) error {
	ix.mu.RLock()
	defer ix.mu.RUnlock()

	s := snapshot{
		Config:   ix.cfg,
		Metric:   ix.metricID,
		Dim:      ix.dim,
		Entry:    ix.entry,
		HasEntry: ix.hasEntry,
		MaxLevel: ix.maxLevel,
		Nodes:    make([]snapNode, 0, len(ix.nodes)),
		Deleted:  make([]uint64, 0, len(ix.deleted)),
	}
	for _, n := range ix.nodes {
		s.Nodes = append(s.Nodes, snapNode{ID: n.id, Vector: n.vector, Neighbors: n.neighbors})
	}
	for id := range ix.deleted {
		s.Deleted = append(s.Deleted, id)
	}
	// Sort so two saves of the same index produce identical bytes; that makes
	// the persistence test able to compare files.
	sort.Slice(s.Nodes, func(i, j int) bool { return s.Nodes[i].ID < s.Nodes[j].ID })
	sort.Slice(s.Deleted, func(i, j int) bool { return s.Deleted[i] < s.Deleted[j] })

	return gob.NewEncoder(w).Encode(&s)
}

// Load replaces the index contents with a snapshot read from r.
func (ix *Index) Load(r io.Reader) error {
	var s snapshot
	if err := gob.NewDecoder(r).Decode(&s); err != nil {
		return fmt.Errorf("hnsw: load: %w", err)
	}

	ix.mu.Lock()
	defer ix.mu.Unlock()

	ix.cfg = s.Config.normalized()
	ix.metric = distance.ByName(s.Metric)
	ix.metricID = s.Metric
	ix.dim = s.Dim
	ix.entry = s.Entry
	ix.hasEntry = s.HasEntry
	ix.maxLevel = s.MaxLevel
	ix.mL = 1 / math.Log(float64(ix.cfg.M))
	ix.nodes = make(map[uint64]*node, len(s.Nodes))
	ix.deleted = make(map[uint64]struct{}, len(s.Deleted))
	for _, sn := range s.Nodes {
		ix.nodes[sn.ID] = &node{id: sn.ID, vector: sn.Vector, neighbors: sn.Neighbors}
	}
	for _, id := range s.Deleted {
		ix.deleted[id] = struct{}{}
	}
	return nil
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

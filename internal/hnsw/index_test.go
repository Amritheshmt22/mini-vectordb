package hnsw

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"testing"
)

// clustered builds n vectors in dim dimensions grouped around centres, which is
// how real embeddings look: a few dense clumps, not a uniform cube. Uniform
// random data in 16 dimensions is close to worst case for any graph index.
func clustered(n, dim, clusters int, seed int64) [][]float32 {
	r := rand.New(rand.NewSource(seed))
	centres := make([][]float32, clusters)
	for c := range centres {
		centres[c] = make([]float32, dim)
		for d := range centres[c] {
			centres[c][d] = float32(r.NormFloat64())
		}
	}
	out := make([][]float32, n)
	for i := range out {
		centre := centres[i%clusters]
		v := make([]float32, dim)
		for d := range v {
			v[d] = centre[d] + float32(r.NormFloat64())*0.25
		}
		out[i] = v
	}
	return out
}

func build(t *testing.T, cfg Config, vecs [][]float32) *Index {
	t.Helper()
	ix := New(cfg, "cosine")
	for i, v := range vecs {
		if err := ix.Insert(uint64(i), v); err != nil {
			t.Fatalf("insert %d: %v", i, err)
		}
	}
	return ix
}

// uniform is the hard case: vectors spread evenly through a 32-dimensional
// cube, where every point is almost the same distance from every other. Easy
// clustered data makes any index look perfect, which would hide a broken ef.
func uniform(n, dim int, seed int64) [][]float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([][]float32, n)
	for i := range out {
		v := make([]float32, dim)
		for d := range v {
			v[d] = float32(r.Float64())
		}
		out[i] = v
	}
	return out
}

func TestEmptyIndexSearchesToNothing(t *testing.T) {
	ix := New(DefaultConfig(), "cosine")
	// An empty index accepts a query of any shape and answers with nothing,
	// because it has no dimension yet to check against.
	if got, err := ix.Search([]float32{1, 2}, 5, 0); err != nil || got != nil {
		t.Fatalf("empty index: got %v, %v", got, err)
	}
	if ix.Len() != 0 || ix.Levels() != 0 {
		t.Fatalf("empty index reports len=%d levels=%d", ix.Len(), ix.Levels())
	}
}

func TestInsertRejectsBadVectors(t *testing.T) {
	ix := New(DefaultConfig(), "cosine")
	if err := ix.Insert(1, nil); err == nil {
		t.Fatal("empty vector accepted")
	}
	if err := ix.Insert(1, []float32{1, 2, 3}); err != nil {
		t.Fatalf("first insert: %v", err)
	}
	if err := ix.Insert(2, []float32{1, 2}); err == nil {
		t.Fatal("wrong dimension accepted")
	}
	if err := ix.Insert(1, []float32{4, 5, 6}); err == nil {
		t.Fatal("duplicate id accepted")
	}
	if _, err := ix.Search([]float32{1, 2}, 1, 0); err == nil {
		t.Fatal("query with wrong dimension accepted")
	}
}

func TestNearestOfInsertedVectorIsItself(t *testing.T) {
	vecs := clustered(200, 8, 4, 7)
	ix := build(t, DefaultConfig(), vecs)

	for i := 0; i < len(vecs); i += 17 {
		got, err := ix.Search(vecs[i], 1, 0)
		if err != nil {
			t.Fatalf("search: %v", err)
		}
		if len(got) != 1 || got[0].ID != uint64(i) {
			t.Fatalf("query %d returned %v, want itself", i, got)
		}
		if got[0].Dist > 1e-6 {
			t.Fatalf("query %d returned itself at distance %v", i, got[0].Dist)
		}
	}
}

// TestRecallAgainstExact is the test that matters: an approximate index that
// returns the wrong neighbours is just a fast wrong answer. Recall is measured
// against brute force over the same data.
func TestRecallAgainstExact(t *testing.T) {
	const (
		n         = 2000
		dim       = 16
		k         = 10
		queries   = 100
		minRecall = 0.90
	)
	vecs := clustered(n, dim, 20, 42)
	ix := build(t, DefaultConfig(), vecs)

	r := rand.New(rand.NewSource(99))
	hit, total := 0, 0
	for q := 0; q < queries; q++ {
		// Query near a real point, the way a real query would be.
		base := vecs[r.Intn(n)]
		query := make([]float32, dim)
		for d := range query {
			query[d] = base[d] + float32(r.NormFloat64())*0.1
		}

		approx, err := ix.Search(query, k, 0)
		if err != nil {
			t.Fatalf("approx search: %v", err)
		}
		exact, err := ix.SearchExact(query, k)
		if err != nil {
			t.Fatalf("exact search: %v", err)
		}
		want := map[uint64]bool{}
		for _, e := range exact {
			want[e.ID] = true
		}
		for _, a := range approx {
			if want[a.ID] {
				hit++
			}
		}
		total += len(exact)
	}
	recall := float64(hit) / float64(total)
	t.Logf("recall@%d = %.4f over %d queries on %d vectors", k, recall, queries, n)
	if recall < minRecall {
		t.Fatalf("recall@%d = %.4f, want at least %.2f", k, recall, minRecall)
	}
}

// TestRecallImprovesWithEf proves ef is a real knob and not decoration. On
// uniform 32-dimensional data with a thin construction graph, a tiny ef must
// lose neighbours that a large ef finds.
func TestRecallImprovesWithEf(t *testing.T) {
	vecs := uniform(1000, 32, 5)
	cfg := DefaultConfig()
	cfg.M = 8
	cfg.Mmax0 = 16
	cfg.EfSearch = 2
	cfg.EfConstruction = 8
	ix := build(t, cfg, vecs)

	recall := func(ef int) float64 {
		r := rand.New(rand.NewSource(11))
		hit, total := 0, 0
		for q := 0; q < 60; q++ {
			query := vecs[r.Intn(len(vecs))]
			a, _ := ix.Search(query, 10, ef)
			e, _ := ix.SearchExact(query, 10)
			want := map[uint64]bool{}
			for _, x := range e {
				want[x.ID] = true
			}
			for _, x := range a {
				if want[x.ID] {
					hit++
				}
			}
			total += len(e)
		}
		return float64(hit) / float64(total)
	}

	low, high := recall(2), recall(400)
	t.Logf("recall@10 on uniform 32-dim data: ef=2 %.4f, ef=400 %.4f", low, high)
	if high < low {
		t.Fatalf("bigger ef made recall worse: ef=2 %.4f, ef=400 %.4f", low, high)
	}
	if high < 0.90 {
		t.Fatalf("ef=400 recall %.4f is too low; the graph is probably broken", high)
	}
	if low > 0.999 {
		t.Logf("note: ef made no difference on this data (%.4f vs %.4f)", low, high)
	}
}

func TestDuplicateVectorsDoNotBreakTheGraph(t *testing.T) {
	ix := New(DefaultConfig(), "cosine")
	same := []float32{1, 0, 0, 0}
	for i := 0; i < 50; i++ {
		if err := ix.Insert(uint64(i), same); err != nil {
			t.Fatalf("insert duplicate %d: %v", i, err)
		}
	}
	got, err := ix.Search(same, 5, 0)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	if len(got) != 5 {
		t.Fatalf("got %d results, want 5", len(got))
	}
	for _, r := range got {
		if math.Abs(float64(r.Dist)) > 1e-6 {
			t.Fatalf("duplicate returned at distance %v", r.Dist)
		}
	}
}

func TestKGreaterThanSize(t *testing.T) {
	ix := build(t, DefaultConfig(), clustered(5, 4, 1, 3))
	got, err := ix.Search([]float32{0.1, 0.1, 0.1, 0.1}, 20, 0)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	if len(got) != 5 {
		t.Fatalf("got %d results, want all 5", len(got))
	}
}

func TestResultsAreSortedByDistance(t *testing.T) {
	ix := build(t, DefaultConfig(), clustered(300, 6, 5, 8))
	got, err := ix.Search([]float32{0.5, -0.2, 0.1, 0.9, 0.3, 0.0}, 10, 0)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	for i := 1; i < len(got); i++ {
		if got[i].Dist < got[i-1].Dist {
			t.Fatalf("results unsorted at %d: %v then %v", i, got[i-1].Dist, got[i].Dist)
		}
	}
}

func TestDeleteHidesFromSearchButKeepsGraphUsable(t *testing.T) {
	vecs := clustered(400, 8, 8, 12)
	ix := build(t, DefaultConfig(), vecs)

	if err := ix.Delete(3); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if err := ix.Delete(9999); err == nil {
		t.Fatal("deleting a missing id should fail")
	}
	if _, ok := ix.Get(3); ok {
		t.Fatal("deleted id still readable")
	}
	if ix.Len() != 399 {
		t.Fatalf("len = %d, want 399", ix.Len())
	}

	got, err := ix.Search(vecs[3], 10, 0)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	for _, r := range got {
		if r.ID == 3 {
			t.Fatal("deleted id returned by search")
		}
	}
	// The rest of the graph must still answer correctly.
	other, err := ix.Search(vecs[7], 1, 0)
	if err != nil {
		t.Fatalf("search: %v", err)
	}
	if len(other) != 1 || other[0].ID != 7 {
		t.Fatalf("search after delete returned %v, want id 7", other)
	}
}

func TestPersistenceRoundTrip(t *testing.T) {
	vecs := clustered(500, 8, 10, 21)
	ix := build(t, DefaultConfig(), vecs)
	if err := ix.Delete(11); err != nil {
		t.Fatalf("delete: %v", err)
	}

	var buf bytes.Buffer
	if err := ix.Save(&buf); err != nil {
		t.Fatalf("save: %v", err)
	}

	restored := New(DefaultConfig(), "cosine")
	if err := restored.Load(bytes.NewReader(buf.Bytes())); err != nil {
		t.Fatalf("load: %v", err)
	}

	if restored.Len() != ix.Len() {
		t.Fatalf("len after load = %d, want %d", restored.Len(), ix.Len())
	}
	if restored.Levels() != ix.Levels() {
		t.Fatalf("levels after load = %d, want %d", restored.Levels(), ix.Levels())
	}
	if restored.Dim() != ix.Dim() || restored.Metric() != ix.Metric() {
		t.Fatalf("shape after load: dim=%d metric=%s", restored.Dim(), restored.Metric())
	}

	// Same queries must give the same answers, in the same order.
	for i := 0; i < 20; i++ {
		query := vecs[i*13%len(vecs)]
		a, err := ix.Search(query, 5, 0)
		if err != nil {
			t.Fatalf("search before save: %v", err)
		}
		b, err := restored.Search(query, 5, 0)
		if err != nil {
			t.Fatalf("search after load: %v", err)
		}
		if len(a) != len(b) {
			t.Fatalf("query %d: %d results before, %d after", i, len(a), len(b))
		}
		for j := range a {
			if a[j].ID != b[j].ID {
				t.Fatalf("query %d result %d: id %d before, %d after", i, j, a[j].ID, b[j].ID)
			}
		}
	}

	// Saving twice must produce identical bytes, which is also a cheap check
	// that the node ordering is stable.
	var buf2 bytes.Buffer
	if err := ix.Save(&buf2); err != nil {
		t.Fatalf("second save: %v", err)
	}
	if !bytes.Equal(buf.Bytes(), buf2.Bytes()) {
		t.Fatal("two saves of the same index differ")
	}
}

func TestLoadRejectsGarbage(t *testing.T) {
	ix := New(DefaultConfig(), "cosine")
	if err := ix.Load(bytes.NewReader([]byte("not a gob stream"))); err == nil {
		t.Fatal("garbage loaded without error")
	}
}

func TestLayerAssignmentIsGeometric(t *testing.T) {
	ix := New(Config{M: 8, Mmax0: 16, EfConstruction: 40, EfSearch: 16, Seed: 3}, "cosine")
	for i := 0; i < 2000; i++ {
		v := make([]float32, 4)
		v[i%4] = 1
		if err := ix.Insert(uint64(i), v); err != nil {
			t.Fatalf("insert: %v", err)
		}
	}
	st := ix.Stats()
	atZero := st.NodesPerLevel[0]
	atOne := st.NodesPerLevel[1]
	if atZero != 2000 {
		t.Fatalf("every node must be on level 0, got %d", atZero)
	}
	// With M=8 roughly 1/8 of nodes should reach level 1. Allow a wide band
	// because this is a random draw, not a fixed quantity.
	frac := float64(atOne) / float64(atZero)
	t.Logf("level-1 fraction %.3f (expected about %.3f), levels=%d", frac, 1.0/8, st.Levels)
	if frac < 0.03 || frac > 0.35 {
		t.Fatalf("level-1 fraction %.3f is far from 1/M", frac)
	}
}

func TestConcurrentSearchAndInsert(t *testing.T) {
	ix := New(DefaultConfig(), "cosine")
	vecs := clustered(300, 8, 6, 31)
	for i := 0; i < 100; i++ {
		if err := ix.Insert(uint64(i), vecs[i]); err != nil {
			t.Fatalf("insert: %v", err)
		}
	}

	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				if _, err := ix.Search(vecs[(w*37+i)%100], 5, 0); err != nil {
					t.Errorf("concurrent search: %v", err)
					return
				}
			}
		}(w)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 100; i < 300; i++ {
			if err := ix.Insert(uint64(i), vecs[i]); err != nil {
				t.Errorf("concurrent insert: %v", err)
			}
		}
	}()
	wg.Wait()

	if ix.Len() != 300 {
		t.Fatalf("len = %d, want 300", ix.Len())
	}
}

func TestStatsReportsGraphShape(t *testing.T) {
	ix := build(t, DefaultConfig(), clustered(200, 8, 4, 77))
	st := ix.Stats()
	if st.Size != 200 || st.Dim != 8 || st.Metric != "cosine" {
		t.Fatalf("stats: %+v", st)
	}
	if st.NodesPerLevel[0] != 200 {
		t.Fatalf("level 0 count = %d", st.NodesPerLevel[0])
	}
	for lvl, mean := range st.MeanDegreeByLvl {
		var f float64
		fmt.Sscanf(mean, "%f", &f)
		if f <= 0 {
			t.Fatalf("level %d has mean degree %s", lvl, mean)
		}
	}
}

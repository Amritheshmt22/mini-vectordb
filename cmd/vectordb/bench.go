package main

import (
	"flag"
	"fmt"
	"math/rand"
	"sort"
	"time"

	"github.com/Amritheshmt22/mini-vectordb/internal/hnsw"
)

// runBench answers the only question that matters about an approximate index:
// how much accuracy does the speed cost? It builds the same vectors under
// several settings, asks each index the same queries, and scores every answer
// against brute force over the whole set.
func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	n := fs.Int("n", 20000, "number of vectors")
	dim := fs.Int("dim", 64, "vector dimensions")
	queries := fs.Int("queries", 200, "number of queries")
	k := fs.Int("k", 10, "neighbours per query")
	clusters := fs.Int("clusters", 100, "number of cluster centres")
	dist := fs.String("dist", "clustered", "data shape: clustered (easy, like real embeddings) or uniform (hard)")
	metric := fs.String("metric", "cosine", "distance metric")
	if err := fs.Parse(args); err != nil {
		return err
	}

	fmt.Printf("vectors=%d dim=%d queries=%d k=%d metric=%s data=%s\n\n", *n, *dim, *queries, *k, *metric, *dist)

	var vecs [][]float32
	switch *dist {
	case "clustered":
		vecs = makeClustered(*n, *dim, *clusters, 7)
	case "uniform":
		vecs = makeUniform(*n, *dim, 7)
	default:
		return fmt.Errorf("unknown -dist %q, use clustered or uniform", *dist)
	}
	qs := makeQueries(vecs, *queries, *dim, 21)

	// Brute force is the baseline: its answers are the ground truth and its
	// latency is what the graph has to beat.
	flat := hnsw.New(hnsw.DefaultConfig(), *metric)
	for i, v := range vecs {
		flat.Insert(uint64(i), v)
	}
	truth := make([][]uint64, len(qs))
	flatStart := time.Now()
	for i, q := range qs {
		res, err := flat.SearchExact(q, *k)
		if err != nil {
			return err
		}
		ids := make([]uint64, len(res))
		for j, r := range res {
			ids[j] = r.ID
		}
		truth[i] = ids
	}
	flatPerQuery := time.Since(flatStart) / time.Duration(len(qs))

	type row struct {
		m, efc, efs int
		build       time.Duration
		p50, p95    time.Duration
		recall      float64
	}

	settings := []struct{ m, efc, efs int }{
		{8, 100, 10},
		{16, 200, 10},
		{16, 200, 64},
		{16, 200, 200},
		{32, 400, 64},
	}

	rows := make([]row, 0, len(settings))
	for _, st := range settings {
		cfg := hnsw.Config{M: st.m, Mmax0: 2 * st.m, EfConstruction: st.efc, EfSearch: st.efs, Seed: 1}
		ix := hnsw.New(cfg, *metric)

		buildStart := time.Now()
		for i, v := range vecs {
			if err := ix.Insert(uint64(i), v); err != nil {
				return fmt.Errorf("insert %d: %w", i, err)
			}
		}
		build := time.Since(buildStart)

		lat := make([]time.Duration, 0, len(qs))
		hit, total := 0, 0
		for i, q := range qs {
			start := time.Now()
			res, err := ix.Search(q, *k, st.efs)
			lat = append(lat, time.Since(start))
			if err != nil {
				return err
			}
			want := map[uint64]bool{}
			for _, id := range truth[i] {
				want[id] = true
			}
			for _, r := range res {
				if want[r.ID] {
					hit++
				}
			}
			total += len(truth[i])
		}
		sort.Slice(lat, func(a, b int) bool { return lat[a] < lat[b] })
		rows = append(rows, row{
			m: st.m, efc: st.efc, efs: st.efs,
			build:  build,
			p50:    lat[len(lat)*50/100],
			p95:    lat[len(lat)*95/100],
			recall: float64(hit) / float64(total),
		})
	}

	// Fixed-width columns rather than a table writer, so the output pastes into
	// a README unchanged.
	fmt.Printf("%3s %5s %4s %10s %10s %9s %9s %8s\n",
		"M", "efC", "efS", "build", fmt.Sprintf("recall@%d", *k), "p50", "p95", "speedup")
	for _, r := range rows {
		fmt.Printf("%3d %5d %4d %10s %10.3f %9s %9s %7.0fx\n",
			r.m, r.efc, r.efs, r.build.Round(time.Millisecond), r.recall,
			r.p50.Round(time.Microsecond), r.p95.Round(time.Microsecond),
			float64(flatPerQuery)/float64(r.p50))
	}

	fmt.Printf("\nbrute force over %d vectors: %s per query\n", *n, flatPerQuery.Round(time.Microsecond))
	fmt.Println("\nrecall@k is measured against brute force on the same vectors;")
	fmt.Println("speedup is brute-force p50 divided by the index p50.")
	return nil
}

// makeClustered produces vectors in clumps, which is what real embeddings look
// like: an embedding model maps similar things near each other, so the cloud
// has structure, not uniform noise.
func makeClustered(n, dim, clusters int, seed int64) [][]float32 {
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
			v[d] = centre[d] + float32(r.NormFloat64())*0.3
		}
		out[i] = v
	}
	return out
}

// makeUniform spreads vectors evenly through the cube. No structure means no
// shortcuts: this is the case where approximate search has to work for its
// accuracy, and where ef visibly matters.
func makeUniform(n, dim int, seed int64) [][]float32 {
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

// makeQueries builds queries near existing vectors, which is the realistic
// case: a user asks about something similar to what is already stored.
func makeQueries(vecs [][]float32, count, dim int, seed int64) [][]float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([][]float32, count)
	for i := range out {
		base := vecs[r.Intn(len(vecs))]
		q := make([]float32, dim)
		for d := range q {
			q[d] = base[d] + float32(r.NormFloat64())*0.1
		}
		out[i] = q
	}
	return out
}

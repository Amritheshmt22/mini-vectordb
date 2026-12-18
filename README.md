# mini-vectordb

A vector database written from scratch in Go: an HNSW approximate nearest
neighbour index, three distance metrics, an HTTP API, snapshot persistence, and
a benchmark that measures recall against brute force. No dependencies outside
the standard library. 30 tests, all passing under `-race`.

Vector search is what makes "find me things like this" work on embeddings.
This is the index that most vector databases use under the hood, built here
from the paper rather than from a library.

## The benchmark, first

An approximate index is only useful if you know how much accuracy the speed
costs. This is `vectordb bench` on 8,000 vectors of 32 dimensions, 100 queries,
k=10, scored against brute force over the same vectors.

Uniform random data (hard: every point is far from every other, so there are no
clusters to shortcut):

```
  M   efC  efS      build  recall@10       p50       p95  speedup
  8   100   10     2.676s      0.762      34µs      60µs      54x
 16   200   10     8.464s      0.943      57µs      81µs      32x
 16   200   64     8.325s      1.000     258µs     336µs       7x
 16   200  200     8.367s      1.000     651µs     890µs       3x
 32   400   64    25.321s      1.000     424µs     558µs       4x

brute force over 8000 vectors: 1.852ms per query
```

Clustered data (easy: 100 clumps, which is what real embeddings look like):

```
  M   efC  efS      build  recall@10       p50       p95  speedup
  8   100   10      1.66s      0.997      21µs      33µs      89x
 16   200   10     4.295s      1.000      25µs      40µs      74x
 16   200   64     4.343s      1.000      67µs     108µs      28x
 16   200  200     4.292s      1.000     256µs     323µs       7x
 32   400   64    14.382s      1.000      83µs     129µs      22x
```

Read the two tables together, because that is the honest lesson. On clustered
data almost any setting finds the right neighbours, so the tuning looks free. On
uniform data a thin graph at `efS=10` misses a quarter of the true neighbours
(recall 0.762) and `efS=64` gets all of them for 7x the latency. A benchmark on
easy data tells you nothing.

## What it does

- **HNSW index from the paper**: multi-layer navigable graph, greedy descent,
  `ef`-bounded best-first search on the bottom layer, and the neighbour
  selection heuristic that keeps edges pointing in different directions.
- **Three metrics**: cosine (default), squared L2, and negated dot product, all
  expressed as "smaller is closer" so the graph code never special-cases one.
- **Collections over HTTP**: create, insert (single or batch), search (approx or
  exact), delete, stats, snapshot, drop.
- **Snapshot persistence**: one gob file per collection, written to a temp name
  and renamed, loaded on start and saved on clean shutdown.
- **Exact search** for ground truth, and for collections small enough that
  approximation buys nothing.
- **A benchmark subcommand** that reports recall, build time and p50/p95
  latency per configuration.

## How it works

### The graph

```
layer 2:      A ----------- B                  (1 in M^2 nodes)
                \           /
layer 1:      A -- C -- D -- B                 (1 in M nodes)
              /   /  \   \   \
layer 0:   A- C -D- E- F- G- H- B- I- J        (every node)
```

A search starts at the entry point on the top layer, walks to the nearest
neighbour it can see, drops a layer, and repeats. Upper layers are sparse, so
each hop crosses a large distance; the bottom layer is dense, so the last hops
are fine. Nodes are assigned a top layer from an exponential distribution:
about 1/M reach layer 1, 1/M² reach layer 2, and so on. That distribution is the
whole trick. It gives `O(log n)` hops without anyone computing a tree.

### Why the neighbour heuristic matters

The obvious way to pick a node's M neighbours is "the M closest". That builds a
graph where every node points into its own cluster and nothing points out, so a
search that enters a cluster cannot leave it. The paper's heuristic keeps a
candidate only if it is closer to the query than to every neighbour already
chosen, which forces the chosen edges to point in different directions. The
remaining slots are then filled from the rejected candidates so the node still
has M edges. It is `selectNeighbors` in `internal/hnsw/index.go`, and
`TestRecallAgainstExact` is what catches it if it breaks.

### Why `Content-Length`-style framing thinking applies here too

A search keeps two structures: a candidate queue ordered nearest-first, and a
result set capped at `ef`. The walk stops when the nearest unexplored candidate
is farther than the worst result already held. `ef` is therefore not a "number
of results" knob, it is the width of the corridor the search is willing to
explore. Too small and the walk commits to a cluster early.

### Deletes are tombstones

Removing a node from a navigable graph strands its neighbours, so `Delete` marks
the id as gone and leaves the node in place as a routing hop. Search filters
deleted ids out of its results. Memory is only reclaimed by rebuilding, which is
the standard trade for this index family and is listed under limits.

## Key files

| File | What is inside |
| --- | --- |
| `internal/distance/distance.go` | Cosine, squared L2, negated dot, normalise, metric lookup. |
| `internal/hnsw/index.go` | The graph: insert, greedy descent, `searchLayer`, `selectNeighbors`, delete, exact search, stats, save/load. |
| `internal/hnsw/heap.go` | The min-heap (candidates) and max-heap (results) the search loop needs at once. |
| `internal/api/store.go` | Collections, snapshots (temp file plus rename), load, name validation. |
| `internal/api/api.go` | HTTP handlers, JSON shapes, status codes, access log. |
| `cmd/vectordb/main.go` | `serve` subcommand: flags, signals, graceful shutdown, save on exit. |
| `cmd/vectordb/bench.go` | `bench` subcommand: recall against brute force, latency percentiles. |
| `internal/distance/distance_test.go` | 7 tests: known values, cosine scale invariance, zero vectors, normalise. |
| `internal/hnsw/index_test.go` | 14 tests: recall against exact, ef sensitivity, duplicates, delete, persistence, layer distribution, concurrency. |
| `internal/api/api_test.go` | 9 tests: full request cycle, error codes, partial batch failure, snapshot and reload. |

## How to run

Needs Go 1.22 or newer. No dependencies.

```bash
go test ./...
go test -race ./...
go build -o vectordb ./cmd/vectordb
```

Run the benchmark:

```bash
./vectordb bench -n 8000 -dim 32 -queries 100 -k 10 -dist uniform
```

Run the server:

```bash
./vectordb serve -addr 127.0.0.1:8080 -data ./vdbdata
```

Then, live output from the session that built this:

```
$ curl -s -X PUT localhost:8080/collections/docs -d '{"metric":"cosine","m":16}'
{"config":{"M":16,"Mmax0":32,"EfConstruction":200,"EfSearch":64,"Seed":1},"metric":"cosine","name":"docs"}

$ curl -s -X POST localhost:8080/collections/docs/points/batch -d '{"points":[
    {"id":1,"vector":[0.90,0.10,0.00,0.00]},
    {"id":2,"vector":[0.10,0.90,0.00,0.00]},
    {"id":3,"vector":[0.00,0.00,0.90,0.10]},
    {"id":4,"vector":[0.00,0.00,0.10,0.90]},
    {"id":5,"vector":[0.50,0.50,0.00,0.00]},
    {"id":6,"vector":[0.00,0.00,0.50,0.50]}]}'
{"failed":[],"inserted":6,"size":6}

$ curl -s -X POST localhost:8080/collections/docs/search -d '{"vector":[1,0,0,0],"k":3}'
{"count":3,"exact":false,"hits":[
  {"id":1,"score":0.9938837,"distance":0.006116271},
  {"id":5,"score":0.70710677,"distance":0.29289323},
  {"id":2,"score":0.11043155,"distance":0.88956845}],"took_micro":10}

$ curl -s -X DELETE localhost:8080/collections/docs/points/1
{"deleted":1,"size":5}

$ curl -s -X POST localhost:8080/admin/snapshot
{"collections_written":2,"dir":"/tmp/vdbdata"}
```

After a restart against the same `-data` directory:

```
2026/12/18 08:58:51 loaded 2 collection(s) from /tmp/vdbdata
{"collections":[{"name":"demo","size":0,"dim":0,"metric":"cosine"},
                {"name":"docs","size":5,"dim":4,"metric":"cosine"}],"count":2}
```

Status codes: `201` created, `200` ok, `400` bad request or wrong dimension,
`404` no such collection or point, `409` duplicate collection or point id.

## What I learned

- **Recall is the only honest benchmark.** Returning ten results proves nothing.
  The first version of the benchmark used clustered data and showed recall 1.000
  for every setting, which looked like a perfect implementation and proved
  nothing at all. Uniform data turned the same table into a real tradeoff.
- **The neighbour heuristic is not optional.** Without the diversity check the
  graph looks fine, builds fast, and quietly returns worse answers, because a
  search that enters a cluster cannot leave it. There is no error to see.
- **`ef` is the width of the search, not the number of results.** With `ef=10`
  and `k=10` the index is forced to commit to whatever it finds first.
- **Two bugs found by actually running it, both invisible in a unit test that
  only checks happy paths.** First, `vectordb serve -addr ...` ignored every
  flag, because `flag.Parse` stops at the first non-flag word and the
  subcommand name was still in the argument list; the server listened on the
  default port and used no data directory. Second, deleting the same id twice
  returned 200 the second time instead of 404, because `Delete` checked the
  node map but not the tombstone map. The API test caught the second; running
  the server and reading its log caught the first.
- **Snapshots have to be atomic.** Writing straight to `collection.gob` means a
  crash mid-write leaves a file that will not load. Writing to `.tmp` and
  renaming makes the swap atomic, so the previous snapshot survives.
- **A deleted node is still a useful road.** The temptation is to unlink it from
  its neighbours; that breaks paths that other searches depend on. Tombstones
  keep the graph intact and cost only memory.

## Limits and next steps

- In-memory only between snapshots. There is no write-ahead log, so a crash
  loses everything since the last snapshot. A WAL is the obvious next step.
- No filtering by metadata, no multi-vector or hybrid search, no reranking.
- Deletes never reclaim memory; a rebuild is needed.
- Single process, no replication or sharding. `mini-raft` would be the starting
  point for replication.
- Insert is serialised behind a write lock, so bulk loading is single-threaded
  per collection.
- No quantisation: vectors are stored as float32, so memory is `4 * dim` bytes
  per vector plus the graph.
- Next steps: a WAL, product quantisation, metadata filters during the walk,
  and an `ef` adaptive to the collection size.

## AI assistance

Built with an AI pair programmer (Instinct) writing code, tests, the benchmark
and this README alongside me. The design choices (tombstones, the neighbour
heuristic, snapshot-by-rename), the debugging of the two bugs above, and running
the test suite, the benchmark and the live curl session were done in the same
session. Treat it as AI-assisted work, not purely hand-written code.

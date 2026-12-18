package api

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func newTestServer(t *testing.T, dir string) *httptest.Server {
	t.Helper()
	store := NewStore(dir)
	srv := httptest.NewServer(NewServer(store, log.New(io.Discard, "", 0)).Handler())
	t.Cleanup(srv.Close)
	return srv
}

func do(t *testing.T, srv *httptest.Server, method, path string, body any) (int, map[string]any) {
	t.Helper()
	var rdr io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, srv.URL+path, rdr)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, path, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	out := map[string]any{}
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatalf("%s %s returned non-JSON %q", method, path, raw)
		}
	}
	return resp.StatusCode, out
}

func TestHealthAndEmptyList(t *testing.T) {
	srv := newTestServer(t, "")
	code, body := do(t, srv, "GET", "/healthz", nil)
	if code != 200 || body["status"] != "ok" {
		t.Fatalf("healthz: %d %v", code, body)
	}
	code, body = do(t, srv, "GET", "/collections", nil)
	if code != 200 || body["count"].(float64) != 0 {
		t.Fatalf("collections: %d %v", code, body)
	}
}

func TestCreateInsertSearchDelete(t *testing.T) {
	srv := newTestServer(t, "")

	code, body := do(t, srv, "PUT", "/collections/notes", map[string]any{"metric": "cosine", "m": 8})
	if code != 201 {
		t.Fatalf("create: %d %v", code, body)
	}

	// Two clusters of points, so nearest neighbour is unambiguous.
	points := []map[string]any{
		{"id": 1, "vector": []float32{1, 0, 0, 0}},
		{"id": 2, "vector": []float32{0.9, 0.1, 0, 0}},
		{"id": 3, "vector": []float32{0, 0, 1, 0}},
		{"id": 4, "vector": []float32{0, 0, 0.9, 0.1}},
	}
	for _, p := range points {
		code, body = do(t, srv, "POST", "/collections/notes/points", p)
		if code != 201 {
			t.Fatalf("insert %v: %d %v", p["id"], code, body)
		}
	}

	code, body = do(t, srv, "POST", "/collections/notes/search", map[string]any{
		"vector": []float32{1, 0, 0, 0}, "k": 2,
	})
	if code != 200 {
		t.Fatalf("search: %d %v", code, body)
	}
	hits := body["hits"].([]any)
	if len(hits) != 2 {
		t.Fatalf("got %d hits, want 2", len(hits))
	}
	first := hits[0].(map[string]any)
	if first["id"].(float64) != 1 {
		t.Fatalf("nearest hit = %v, want id 1", first["id"])
	}
	if first["score"].(float64) < 0.99 {
		t.Fatalf("exact match scored %v", first["score"])
	}

	code, body = do(t, srv, "GET", "/collections/notes/stats", nil)
	if code != 200 || body["size"].(float64) != 4 || body["dim"].(float64) != 4 {
		t.Fatalf("stats: %d %v", code, body)
	}

	code, body = do(t, srv, "DELETE", "/collections/notes/points/1", nil)
	if code != 200 || body["size"].(float64) != 3 {
		t.Fatalf("delete point: %d %v", code, body)
	}
	code, _ = do(t, srv, "DELETE", "/collections/notes/points/1", nil)
	if code != 404 {
		t.Fatalf("deleting a missing point returned %d, want 404", code)
	}
}

func TestErrorCases(t *testing.T) {
	srv := newTestServer(t, "")

	if code, _ := do(t, srv, "PUT", "/collections/notes", map[string]any{}); code != 201 {
		t.Fatalf("first create returned %d", code)
	}
	if code, body := do(t, srv, "PUT", "/collections/notes", map[string]any{}); code != 409 {
		t.Fatalf("duplicate create returned %d %v, want 409", code, body)
	}
	if code, _ := do(t, srv, "PUT", "/collections/bad%20name", map[string]any{}); code == 201 {
		t.Fatal("a name with a space was accepted")
	}
	if code, _ := do(t, srv, "PUT", "/collections/..%2Fescape", map[string]any{}); code == 201 {
		t.Fatal("a path-like name was accepted")
	}
	if code, _ := do(t, srv, "POST", "/collections/notes/points", map[string]any{"id": 1}); code != 400 {
		t.Fatalf("missing vector returned %d, want 400", code)
	}
	if code, _ := do(t, srv, "POST", "/collections/missing/points", map[string]any{"id": 1, "vector": []float32{1}}); code != 404 {
		t.Fatalf("insert into a missing collection returned %d, want 404", code)
	}
	if code, _ := do(t, srv, "POST", "/collections/notes/points", map[string]any{"id": 1, "vector": []float32{1, 2}}); code != 201 {
		t.Fatalf("first insert returned %d", code)
	}
	if code, _ := do(t, srv, "POST", "/collections/notes/points", map[string]any{"id": 2, "vector": []float32{1, 2, 3}}); code != 400 {
		t.Fatalf("wrong dimension returned %d, want 400", code)
	}
	if code, _ := do(t, srv, "POST", "/collections/notes/search", map[string]any{"vector": []float32{1, 2, 3}, "k": 2}); code != 400 {
		t.Fatalf("wrong-dimension query returned %d, want 400", code)
	}
	if code, _ := do(t, srv, "POST", "/collections/notes/search", map[string]any{"vector": []float32{1, 2}, "k": 5000}); code != 400 {
		t.Fatalf("k over the cap returned %d, want 400", code)
	}
	if code, _ := do(t, srv, "GET", "/collections/missing/stats", nil); code != 404 {
		t.Fatalf("stats for a missing collection returned %d, want 404", code)
	}
	if code, _ := do(t, srv, "DELETE", "/collections/notes/points/abc", nil); code != 400 {
		t.Fatalf("non-numeric id returned %d, want 400", code)
	}
}

func TestBatchInsertReportsPartialFailure(t *testing.T) {
	srv := newTestServer(t, "")
	do(t, srv, "PUT", "/collections/c", map[string]any{})
	code, body := do(t, srv, "POST", "/collections/c/points/batch", map[string]any{
		"points": []map[string]any{
			{"id": 1, "vector": []float32{1, 0}},
			{"id": 2, "vector": []float32{0, 1}},
			{"id": 1, "vector": []float32{1, 1}},    // duplicate id
			{"id": 3, "vector": []float32{1, 1, 1}}, // wrong dimension
		},
	})
	if code != 200 {
		t.Fatalf("batch returned %d %v", code, body)
	}
	if body["inserted"].(float64) != 2 {
		t.Fatalf("inserted = %v, want 2", body["inserted"])
	}
	failed := body["failed"].([]any)
	if len(failed) != 2 {
		t.Fatalf("failed = %v, want 2 entries", failed)
	}
}

func TestSnapshotAndReload(t *testing.T) {
	dir := t.TempDir()
	srv := newTestServer(t, dir)

	do(t, srv, "PUT", "/collections/one", map[string]any{"metric": "l2"})
	do(t, srv, "PUT", "/collections/two", map[string]any{})
	do(t, srv, "POST", "/collections/one/points", map[string]any{"id": 7, "vector": []float32{1, 2, 3}})
	do(t, srv, "POST", "/collections/two/points", map[string]any{"id": 9, "vector": []float32{4, 5, 6}})

	code, body := do(t, srv, "POST", "/admin/snapshot", nil)
	if code != 200 || body["collections_written"].(float64) != 2 {
		t.Fatalf("snapshot: %d %v", code, body)
	}
	for _, name := range []string{"one", "two"} {
		if _, err := os.Stat(filepath.Join(dir, name+".gob")); err != nil {
			t.Fatalf("snapshot file for %s: %v", name, err)
		}
	}

	// A fresh store pointed at the same directory must come back with the data.
	fresh := NewStore(dir)
	loaded, errs := fresh.Load()
	if len(errs) != 0 {
		t.Fatalf("load errors: %v", errs)
	}
	if loaded != 2 {
		t.Fatalf("loaded %d collections, want 2", loaded)
	}
	c, ok := fresh.Get("one")
	if !ok {
		t.Fatal("collection one missing after load")
	}
	if c.Index.Metric() != "l2" || c.Index.Len() != 1 {
		t.Fatalf("collection one came back as metric=%s len=%d", c.Index.Metric(), c.Index.Len())
	}
	vec, ok := c.Index.Get(7)
	if !ok || len(vec) != 3 || vec[2] != 3 {
		t.Fatalf("vector 7 came back as %v", vec)
	}
}

func TestSnapshotWithoutDirectoryFails(t *testing.T) {
	srv := newTestServer(t, "")
	code, body := do(t, srv, "POST", "/admin/snapshot", nil)
	if code != 400 {
		t.Fatalf("snapshot with no dir returned %d %v, want 400", code, body)
	}
}

func TestDropCollectionRemovesSnapshotFile(t *testing.T) {
	dir := t.TempDir()
	srv := newTestServer(t, dir)
	do(t, srv, "PUT", "/collections/gone", map[string]any{})
	do(t, srv, "POST", "/collections/gone/points", map[string]any{"id": 1, "vector": []float32{1}})
	do(t, srv, "POST", "/admin/snapshot", nil)

	code, _ := do(t, srv, "DELETE", "/collections/gone", nil)
	if code != 200 {
		t.Fatalf("drop returned %d", code)
	}
	if _, err := os.Stat(filepath.Join(dir, "gone.gob")); !os.IsNotExist(err) {
		t.Fatalf("snapshot file survived the drop: %v", err)
	}
	if code, _ := do(t, srv, "DELETE", "/collections/gone", nil); code != 404 {
		t.Fatalf("dropping a missing collection returned %d, want 404", code)
	}
}

func TestSearchOnEmptyCollectionReturnsNoHits(t *testing.T) {
	srv := newTestServer(t, "")
	do(t, srv, "PUT", "/collections/empty", map[string]any{})
	code, body := do(t, srv, "POST", "/collections/empty/search", map[string]any{"vector": []float32{1, 2}, "k": 3})
	if code != 200 {
		t.Fatalf("search on empty collection returned %d %v", code, body)
	}
	if body["count"].(float64) != 0 {
		t.Fatalf("count = %v, want 0", body["count"])
	}
}

func TestExactSearchMatchesApproximateOnSmallSet(t *testing.T) {
	srv := newTestServer(t, "")
	do(t, srv, "PUT", "/collections/small", map[string]any{})
	for i := 0; i < 30; i++ {
		vec := []float32{float32(i) / 30, float32(30-i) / 30, 0.5}
		do(t, srv, "POST", "/collections/small/points", map[string]any{"id": i, "vector": vec})
	}
	query := map[string]any{"vector": []float32{0.5, 0.5, 0.5}, "k": 5}
	_, approx := do(t, srv, "POST", "/collections/small/search", query)
	query["exact"] = true
	_, exact := do(t, srv, "POST", "/collections/small/search", query)

	if approx["count"] != exact["count"] {
		t.Fatalf("counts differ: approx %v exact %v", approx["count"], exact["count"])
	}
	if exact["exact"] != true || approx["exact"] != false {
		t.Fatalf("exact flag not echoed: %v / %v", approx["exact"], exact["exact"])
	}
}

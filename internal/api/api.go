package api

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strconv"
	"time"

	"github.com/Amritheshmt22/mini-vectordb/internal/hnsw"
)

// Server holds the store and the logger the handlers write access lines to.
type Server struct {
	Store *Store
	Log   *log.Logger
}

// NewServer wires a store to an HTTP handler.
func NewServer(store *Store, logger *log.Logger) *Server {
	if logger == nil {
		logger = log.New(io.Discard, "", 0)
	}
	return &Server{Store: store, Log: logger}
}

// Handler returns the router. Go 1.22 method-and-pattern matching means the
// method and the path variables are handled by the mux itself, so each handler
// below only deals with its own logic.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("GET /collections", s.handleListCollections)
	mux.HandleFunc("PUT /collections/{name}", s.handleCreateCollection)
	mux.HandleFunc("DELETE /collections/{name}", s.handleDropCollection)
	mux.HandleFunc("GET /collections/{name}/stats", s.handleStats)
	mux.HandleFunc("POST /collections/{name}/points", s.handleInsert)
	mux.HandleFunc("POST /collections/{name}/points/batch", s.handleInsertBatch)
	mux.HandleFunc("DELETE /collections/{name}/points/{id}", s.handleDeletePoint)
	mux.HandleFunc("POST /collections/{name}/search", s.handleSearch)
	mux.HandleFunc("POST /admin/snapshot", s.handleSnapshot)

	return s.withLogging(mux)
}

// withLogging records method, path, status and duration for every request.
// The status is captured with a small wrapper because net/http does not expose
// the code it wrote.
func (s *Server) withLogging(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &recorder{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(rec, r)
		s.Log.Printf("%s %s -> %d (%s)", r.Method, r.URL.Path, rec.status, time.Since(start).Round(time.Microsecond))
	})
}

type recorder struct {
	http.ResponseWriter
	status int
}

func (r *recorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

// writeJSON is the single place responses are encoded, so every handler
// produces the same shape and every error carries a message field.
func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	if v == nil {
		return
	}
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	enc.Encode(v)
}

func writeError(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":      "ok",
		"collections": len(s.Store.Names()),
	})
}

func (s *Server) handleListCollections(w http.ResponseWriter, r *http.Request) {
	type summary struct {
		Name   string `json:"name"`
		Size   int    `json:"size"`
		Dim    int    `json:"dim"`
		Metric string `json:"metric"`
	}
	out := make([]summary, 0, len(s.Store.Names()))
	for _, name := range s.Store.Names() {
		c, ok := s.Store.Get(name)
		if !ok {
			continue
		}
		out = append(out, summary{Name: name, Size: c.Index.Len(), Dim: c.Index.Dim(), Metric: c.Index.Metric()})
	}
	writeJSON(w, http.StatusOK, map[string]any{"collections": out, "count": len(out)})
}

type createRequest struct {
	Metric         string `json:"metric"`
	M              int    `json:"m"`
	Mmax0          int    `json:"mmax0"`
	EfConstruction int    `json:"ef_construction"`
	EfSearch       int    `json:"ef_search"`
	Seed           int64  `json:"seed"`
}

func (s *Server) handleCreateCollection(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	var req createRequest
	if err := decodeBody(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	cfg := hnsw.DefaultConfig()
	if req.M > 0 {
		cfg.M = req.M
	}
	if req.Mmax0 > 0 {
		cfg.Mmax0 = req.Mmax0
	}
	if req.EfConstruction > 0 {
		cfg.EfConstruction = req.EfConstruction
	}
	if req.EfSearch > 0 {
		cfg.EfSearch = req.EfSearch
	}
	if req.Seed != 0 {
		cfg.Seed = req.Seed
	}
	metric := req.Metric
	if metric == "" {
		metric = "cosine"
	}
	if _, err := s.Store.Create(name, metric, cfg); err != nil {
		code := http.StatusBadRequest
		if errors.Is(err, ErrCollectionExists) {
			code = http.StatusConflict
		}
		writeError(w, code, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"name": name, "metric": metric, "config": cfg})
}

type pointRequest struct {
	ID     uint64    `json:"id"`
	Vector []float32 `json:"vector"`
}

func (s *Server) handleInsert(w http.ResponseWriter, r *http.Request) {
	c, ok := s.collection(w, r)
	if !ok {
		return
	}
	var req pointRequest
	if err := decodeBody(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if len(req.Vector) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("vector is required"))
		return
	}
	c.mu.Lock()
	err := c.Index.Insert(req.ID, req.Vector)
	c.mu.Unlock()
	if err != nil {
		code := http.StatusBadRequest
		if errors.Is(err, hnsw.ErrExists) {
			code = http.StatusConflict
		}
		writeError(w, code, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"id": req.ID, "size": c.Index.Len()})
}

type batchRequest struct {
	Points []pointRequest `json:"points"`
}

func (s *Server) handleInsertBatch(w http.ResponseWriter, r *http.Request) {
	c, ok := s.collection(w, r)
	if !ok {
		return
	}
	var req batchRequest
	if err := decodeBody(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if len(req.Points) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("points is required"))
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	inserted := 0
	failed := make([]map[string]any, 0)
	for _, p := range req.Points {
		if err := c.Index.Insert(p.ID, p.Vector); err != nil {
			failed = append(failed, map[string]any{"id": p.ID, "error": err.Error()})
			continue
		}
		inserted++
	}
	// Partial success is reported as 200 with both counts, not as a failure:
	// the caller needs to know which points landed.
	writeJSON(w, http.StatusOK, map[string]any{
		"inserted": inserted,
		"failed":   failed,
		"size":     c.Index.Len(),
	})
}

func (s *Server) handleDeletePoint(w http.ResponseWriter, r *http.Request) {
	c, ok := s.collection(w, r)
	if !ok {
		return
	}
	id, err := strconv.ParseUint(r.PathValue("id"), 10, 64)
	if err != nil {
		writeError(w, http.StatusBadRequest, errors.New("id must be an unsigned integer"))
		return
	}
	c.mu.Lock()
	err = c.Index.Delete(id)
	c.mu.Unlock()
	if err != nil {
		writeError(w, http.StatusNotFound, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id, "size": c.Index.Len()})
}

type searchRequest struct {
	Vector []float32 `json:"vector"`
	K      int       `json:"k"`
	Ef     int       `json:"ef"`
	Exact  bool      `json:"exact"`
}

type hit struct {
	ID    uint64  `json:"id"`
	Score float32 `json:"score"`
	Dist  float32 `json:"distance"`
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	c, ok := s.collection(w, r)
	if !ok {
		return
	}
	var req searchRequest
	if err := decodeBody(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if len(req.Vector) == 0 {
		writeError(w, http.StatusBadRequest, errors.New("vector is required"))
		return
	}
	k := req.K
	if k <= 0 {
		k = 10
	}
	if k > 1000 {
		writeError(w, http.StatusBadRequest, errors.New("k must be 1000 or less"))
		return
	}

	start := time.Now()
	var results []hnsw.Result
	var err error
	if req.Exact {
		results, err = c.Index.SearchExact(req.Vector, k)
	} else {
		results, err = c.Index.Search(req.Vector, k, req.Ef)
	}
	took := time.Since(start)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}

	hits := make([]hit, 0, len(results))
	for _, res := range results {
		hits = append(hits, hit{ID: res.ID, Dist: res.Dist, Score: 1 - res.Dist})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"hits":       hits,
		"count":      len(hits),
		"exact":      req.Exact,
		"took_micro": took.Microseconds(),
	})
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	c, ok := s.collection(w, r)
	if !ok {
		return
	}
	writeJSON(w, http.StatusOK, c.Index.Stats())
}

func (s *Server) handleDropCollection(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	if !s.Store.Drop(name) {
		writeError(w, http.StatusNotFound, errors.New("no such collection"))
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"dropped": name})
}

func (s *Server) handleSnapshot(w http.ResponseWriter, r *http.Request) {
	n, err := s.Store.Snapshot()
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"collections_written": n, "dir": s.Store.Dir()})
}

func (s *Server) collection(w http.ResponseWriter, r *http.Request) (*Collection, bool) {
	c, ok := s.Store.Get(r.PathValue("name"))
	if !ok {
		writeError(w, http.StatusNotFound, errors.New("no such collection"))
		return nil, false
	}
	return c, true
}

// decodeBody reads a JSON body with a size cap. An empty body is treated as an
// empty object so a request like PUT /collections/x with no body still works
// and picks up the defaults.
func decodeBody(r *http.Request, v any) error {
	dec := json.NewDecoder(io.LimitReader(r.Body, 8<<20))
	if err := dec.Decode(v); err != nil {
		if errors.Is(err, io.EOF) {
			return nil
		}
		return err
	}
	return nil
}

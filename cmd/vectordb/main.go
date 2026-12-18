// Command vectordb runs the vector database: an HTTP server around the HNSW
// index, plus a benchmark subcommand that measures recall against brute force.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/Amritheshmt22/mini-vectordb/internal/api"
	"github.com/Amritheshmt22/mini-vectordb/internal/hnsw"
)

func main() {
	args := os.Args[1:]
	if len(args) > 0 && args[0] == "serve" {
		// The subcommand name has to be dropped before the flag set sees the
		// arguments: flag.Parse stops at the first non-flag word, so leaving
		// "serve" in place silently ignored every flag. Caught by running the
		// server and noticing it listened on the default port.
		args = args[1:]
	}
	if len(args) > 0 && args[0] == "bench" {
		if err := runBench(args[1:]); err != nil {
			fmt.Fprintln(os.Stderr, "bench:", err)
			os.Exit(1)
		}
		return
	}
	if err := serve(args); err != nil {
		fmt.Fprintln(os.Stderr, "vectordb:", err)
		os.Exit(1)
	}
}

func serve(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	addr := fs.String("addr", "127.0.0.1:8080", "address to listen on")
	dataDir := fs.String("data", "", "directory for snapshots (empty means in memory only)")
	metric := fs.String("metric", "cosine", "distance metric for new collections: cosine, l2 or dot")
	m := fs.Int("m", 16, "neighbours per node on upper layers")
	efConstruction := fs.Int("ef-construction", 200, "candidate set size while inserting")
	efSearch := fs.Int("ef-search", 64, "default candidate set size while searching")
	if err := fs.Parse(args); err != nil {
		return err
	}

	logger := log.New(os.Stdout, "", log.LstdFlags)
	store := api.NewStore(*dataDir)
	if *dataDir != "" {
		loaded, errs := store.Load()
		for _, err := range errs {
			logger.Printf("load warning: %v", err)
		}
		logger.Printf("loaded %d collection(s) from %s", loaded, *dataDir)
	}

	cfg := hnsw.DefaultConfig()
	cfg.M = *m
	cfg.Mmax0 = 2 * *m
	cfg.EfConstruction = *efConstruction
	cfg.EfSearch = *efSearch

	srv := api.NewServer(store, logger)

	// A demo collection makes the server useful the moment it starts, and gives
	// the README something real to curl.
	if _, ok := store.Get("demo"); !ok {
		if _, err := store.Create("demo", *metric, cfg); err != nil {
			return err
		}
	}

	httpSrv := &http.Server{
		Addr:              *addr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	go func() {
		logger.Printf("listening on http://%s (metric=%s, data=%q)", *addr, *metric, *dataDir)
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Printf("server error: %v", err)
			stop <- syscall.SIGTERM
		}
	}()

	<-stop
	logger.Print("shutting down")

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := httpSrv.Shutdown(ctx); err != nil {
		return err
	}

	// Save on the way out, so a clean stop never loses data.
	if *dataDir != "" {
		n, err := store.Snapshot()
		if err != nil {
			return fmt.Errorf("final snapshot: %w", err)
		}
		logger.Printf("wrote %d collection(s) to %s", n, *dataDir)
	}
	return nil
}

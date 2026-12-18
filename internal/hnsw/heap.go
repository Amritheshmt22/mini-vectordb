package hnsw

// The search loop needs two ordered collections at once: the candidate queue
// (pop the nearest unexplored point) and the result set (evict the farthest
// when it grows past ef). container/heap gives both with a three-method type
// each, which is cheaper and clearer than re-sorting a slice every step.

type item struct {
	id   uint64
	dist float32
}

// minHeap orders by ascending distance so the nearest candidate pops first.
type minHeap []item

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].dist < h[j].dist }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(item)) }
func (h *minHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

// maxHeap orders by descending distance so the farthest result is at the root
// and can be evicted in O(log ef).
type maxHeap []item

func (h maxHeap) Len() int           { return len(h) }
func (h maxHeap) Less(i, j int) bool { return h[i].dist > h[j].dist }
func (h maxHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *maxHeap) Push(x any)        { *h = append(*h, x.(item)) }
func (h *maxHeap) Pop() any {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

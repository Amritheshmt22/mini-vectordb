// Package distance holds the vector similarity metrics the index uses.
//
// Every metric returns a distance: smaller means more similar. Cosine
// similarity is converted to a distance with 1-sim so that the graph code can
// always treat "closest" as "smallest number" and never special-case a metric.
package distance

import "math"

// Metric is a distance function between two equal-length vectors.
type Metric func(a, b []float32) float32

// L2 is squared Euclidean distance. The square root is monotonic, so ordering
// is identical and the root is one less operation per comparison.
func L2(a, b []float32) float32 {
	var sum float32
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return sum
}

// Dot is the negated dot product, so that a larger dot product is a smaller
// distance. Use it when vectors are already normalised and only the ranking
// matters.
func Dot(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return -sum
}

// Cosine is 1 - cosine similarity, in [0, 2]. Zero vectors have no direction;
// they are defined here as distance 1 (perpendicular) rather than NaN.
func Cosine(a, b []float32) float32 {
	var dot, na, nb float32
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 1
	}
	return 1 - dot/(float32(math.Sqrt(float64(na)))*float32(math.Sqrt(float64(nb))))
}

// Normalize scales a vector to unit length in place. Cosine distance on
// normalised vectors equals L2 up to a constant factor, which is why the index
// can use L2 internally after normalising.
func Normalize(v []float32) {
	var n float32
	for _, x := range v {
		n += x * x
	}
	if n == 0 {
		return
	}
	inv := float32(1 / math.Sqrt(float64(n)))
	for i := range v {
		v[i] *= inv
	}
}

// ByName resolves a metric name from the command line or an API request.
// Unknown names fall back to cosine, which is the safest default for
// embeddings because it ignores vector magnitude.
func ByName(name string) Metric {
	switch name {
	case "l2", "euclidean":
		return L2
	case "dot", "ip":
		return Dot
	default:
		return Cosine
	}
}

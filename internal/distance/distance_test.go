package distance

import (
	"math"
	"testing"
)

func closeTo(t *testing.T, got, want, tol float32, label string) {
	t.Helper()
	if math.Abs(float64(got-want)) > float64(tol) {
		t.Fatalf("%s = %v, want %v", label, got, want)
	}
}

func TestL2KnownValues(t *testing.T) {
	closeTo(t, L2([]float32{0, 0}, []float32{3, 4}), 25, 1e-6, "L2 3-4-5")
	closeTo(t, L2([]float32{1, 2, 3}, []float32{1, 2, 3}), 0, 1e-6, "L2 identical")
	closeTo(t, L2([]float32{-1, -1}, []float32{1, 1}), 8, 1e-6, "L2 signs")
}

func TestCosineRange(t *testing.T) {
	same := Cosine([]float32{1, 2, 3}, []float32{1, 2, 3})
	closeTo(t, same, 0, 1e-6, "cosine identical")

	opposite := Cosine([]float32{1, 0}, []float32{-1, 0})
	closeTo(t, opposite, 2, 1e-6, "cosine opposite")

	orthogonal := Cosine([]float32{1, 0}, []float32{0, 5})
	closeTo(t, orthogonal, 1, 1e-6, "cosine orthogonal")

	// Scale invariance is the property cosine exists for.
	scaled := Cosine([]float32{1, 2, 3}, []float32{100, 200, 300})
	closeTo(t, scaled, 0, 1e-6, "cosine scale invariant")
}

func TestCosineZeroVectorIsNotNaN(t *testing.T) {
	got := Cosine([]float32{0, 0}, []float32{1, 1})
	if math.IsNaN(float64(got)) {
		t.Fatal("cosine of a zero vector returned NaN")
	}
	closeTo(t, got, 1, 1e-6, "cosine zero vector")
}

func TestNormalizeMakesUnitLength(t *testing.T) {
	v := []float32{3, 4}
	Normalize(v)
	closeTo(t, v[0], 0.6, 1e-6, "normalised x")
	closeTo(t, v[1], 0.8, 1e-6, "normalised y")
}

func TestNormalizeLeavesZeroVectorAlone(t *testing.T) {
	v := []float32{0, 0, 0}
	Normalize(v)
	for i, x := range v {
		if x != 0 {
			t.Fatalf("component %d changed to %v", i, x)
		}
	}
}

func TestDotIsNegated(t *testing.T) {
	closeTo(t, Dot([]float32{1, 2, 3}, []float32{4, 5, 6}), -32, 1e-6, "dot")
}

func TestByName(t *testing.T) {
	if ByName("l2")([]float32{0, 0}, []float32{1, 0}) != 1 {
		t.Fatal("l2 not selected")
	}
	if ByName("nonsense")([]float32{1, 0}, []float32{-1, 0}) != 2 {
		t.Fatal("unknown name should fall back to cosine")
	}
}

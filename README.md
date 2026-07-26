# ArrowAi-rs

> **Pure-Rust hyper-dimensional random-projection classifier. Zero external BLAS/LAPACK dependencies. Single-pass training. No GPUs.**

This is the Rust implementation of [ArrowAi](https://github.com/blackmoon87/ArrowAi) — a classifier that maps inputs into a high-dimensional binary hash space and solves a closed-form Ridge Regression in one matrix operation.

---

## Quick Start

```rust
use arrowai::{ArrowClassifier, Mat};

let mut model = ArrowClassifier::new(4096, 42);
model.fit(&x_train, &y_train);
let accuracy = model.score(&x_test, &y_test);
println!("Accuracy: {:.2}%", accuracy * 100.0);
```

---

## Build & Run

```bash
# Clone
git clone https://github.com/blackmoon87/ArrowAi-rs.git
cd ArrowAi-rs

# Run the demo
cargo run --release

# Run examples
cargo run --release --example binary_classification
cargo run --release --example multiclass
cargo run --release --example benchmark
```

---

## Architecture

```
Input X  ──►  Random Projection (X·W + b)  ──►  Binary Hash {-1,+1}^M  ──►  Cholesky Solve  ──►  Predictions
  (N×D)           W ∈ ℝ^{D×M},  b ∈ ℝ^M              (N×M)               w* = (Z'Z+αI)⁻¹Z'y
```

### Key implementation details:
- **Built-in Cholesky solver** — no LAPACK, no OpenBLAS, no system libraries required
- **Primal/Dual auto-switch** — solves N×N or M×M system, whichever is smaller
- **Pure Rust** — compiles on any platform with `rustc`, including embedded targets

---

## API

### `ArrowClassifier`

| Method | Description |
|:---|:---|
| `::new(n_components, random_state)` | Create classifier |
| `.fit(&x, &y)` | Train on data |
| `.predict(&x) -> Vec<i64>` | Predict class labels |
| `.decision_function(&x) -> Mat` | Raw decision scores |
| `.score(&x, &y) -> f32` | Mean accuracy |

### `Mat`

Minimal row-major dense matrix type with:
- `Mat::zeros(rows, cols)` — allocate
- `Mat::matmul(a, b)` — matrix multiply
- `Mat::matmul_at_b(a, b)` — Aᵀ·B
- `.cholesky_solve(b)` — solve Ax=b via Cholesky
- `.transpose()` — transpose

---

## Dependencies

| Crate | Purpose |
|:---|:---|
| `rand` | Seeded RNG |
| `rand_distr` | Normal & Uniform distributions |

**That's it.** No BLAS. No LAPACK. No C bindings. Pure Rust.

---

## Project Structure

```
ArrowAi-rs/
├── src/
│   ├── lib.rs           # ArrowClassifier + Mat (core library)
│   └── main.rs          # Quick demo binary
├── examples/
│   ├── binary_classification.rs
│   ├── multiclass.rs
│   └── benchmark.rs
├── Cargo.toml
├── LICENSE
└── README.md
```

---

## Python Version

Looking for the Python version? See [ArrowAi (Python)](https://github.com/blackmoon87/ArrowAi).

---

## License

MIT License — see [LICENSE](LICENSE).

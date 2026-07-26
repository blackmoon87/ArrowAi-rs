//! # ArrowAi — Pure-Rust Hyper-Dimensional Random Projection Classifier
//!
//! ## Architecture
//! 1. **Random Projection**: `Z = sign(X·W + b)` → `{-1, +1}^M`
//! 2. **Ridge Regression**: `w* = (Z'Z + αI)⁻¹ Z'y`
//! 3. **Prediction**: `ŷ = argmax(Z_new · w*)`
//!
//! Zero external BLAS/LAPACK dependencies.  Ships a built-in Cholesky
//! solver for the symmetric positive-definite normal-equation system.

use rand::SeedableRng;
use rand_distr::{Distribution, Normal, Uniform};

// ───────────────────────── Matrix helpers ───────────────────────── //

/// Row-major dense matrix stored as a flat Vec<f32>.
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    /// C = A · B
    pub fn matmul(a: &Mat, b: &Mat) -> Mat {
        assert_eq!(a.cols, b.rows, "matmul dimension mismatch");
        let mut c = Mat::zeros(a.rows, b.cols);
        for i in 0..a.rows {
            for k in 0..a.cols {
                let aik = a.get(i, k);
                if aik == 0.0 {
                    continue;
                }
                for j in 0..b.cols {
                    let idx = i * c.cols + j;
                    c.data[idx] += aik * b.get(k, j);
                }
            }
        }
        c
    }

    /// C = Aᵀ · B
    pub fn matmul_at_b(a: &Mat, b: &Mat) -> Mat {
        assert_eq!(a.rows, b.rows, "matmul_at_b dimension mismatch");
        let mut c = Mat::zeros(a.cols, b.cols);
        for k in 0..a.rows {
            for i in 0..a.cols {
                let aki = a.get(k, i);
                if aki == 0.0 {
                    continue;
                }
                for j in 0..b.cols {
                    let idx = i * c.cols + j;
                    c.data[idx] += aki * b.get(k, j);
                }
            }
        }
        c
    }

    /// Identity matrix of size n.
    pub fn eye(n: usize) -> Mat {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Transpose.
    pub fn transpose(&self) -> Mat {
        let mut t = Mat::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                t.set(c, r, self.get(r, c));
            }
        }
        t
    }

    /// Cholesky decomposition (lower triangular L such that A = L Lᵀ).
    /// A must be symmetric positive-definite.
    fn cholesky(&self) -> Mat {
        let n = self.rows;
        assert_eq!(n, self.cols);
        let mut l = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0f32;
                for k in 0..j {
                    s += l.get(i, k) * l.get(j, k);
                }
                if i == j {
                    let diag = self.get(i, i) - s;
                    l.set(i, j, diag.max(1e-12).sqrt());
                } else {
                    let lj = l.get(j, j);
                    l.set(i, j, (self.get(i, j) - s) / lj.max(1e-12));
                }
            }
        }
        l
    }

    /// Solve A x = b via Cholesky factorisation (A is SPD).
    /// b can have multiple columns.
    pub fn cholesky_solve(&self, b: &Mat) -> Mat {
        let n = self.rows;
        let ncols = b.cols;
        let l = self.cholesky();

        // Forward substitution: L y = b
        let mut y = Mat::zeros(n, ncols);
        for col in 0..ncols {
            for i in 0..n {
                let mut s = b.get(i, col);
                for k in 0..i {
                    s -= l.get(i, k) * y.get(k, col);
                }
                y.set(i, col, s / l.get(i, i).max(1e-12));
            }
        }

        // Back substitution: Lᵀ x = y
        let mut x = Mat::zeros(n, ncols);
        for col in 0..ncols {
            for i in (0..n).rev() {
                let mut s = y.get(i, col);
                for k in (i + 1)..n {
                    s -= l.get(k, i) * x.get(k, col);
                }
                x.set(i, col, s / l.get(i, i).max(1e-12));
            }
        }
        x
    }
}

// ───────────────────────── ArrowClassifier ───────────────────────── //

/// Hyper-Dimensional Random Projection Classifier.
///
/// # Example
/// ```
/// use arrowai::ArrowClassifier;
///
/// let mut model = ArrowClassifier::new(4096, 42);
/// model.fit(&x_train, &y_train);
/// let acc = model.score(&x_test, &y_test);
/// ```
pub struct ArrowClassifier {
    pub n_components: usize,
    pub random_state: u64,

    projection: Option<Mat>,
    bias: Option<Vec<f32>>,
    weights: Option<Mat>,
    classes: Vec<i64>,
    in_dim: usize,
}

impl ArrowClassifier {
    /// Create a new ArrowClassifier.
    ///
    /// * `n_components` — Projection dimensionality (recommended: 2048–16384).
    /// * `random_state` — RNG seed for reproducibility.
    pub fn new(n_components: usize, random_state: u64) -> Self {
        Self {
            n_components,
            random_state,
            projection: None,
            bias: None,
            weights: None,
            classes: Vec::new(),
            in_dim: 0,
        }
    }

    // ── Internal ── //

    fn init_projection(&mut self, in_dim: usize) {
        self.in_dim = in_dim;
        let mut rng = rand::rngs::StdRng::seed_from_u64(self.random_state);
        let normal = Normal::new(0.0f32, 1.0f32).unwrap();
        let scale = (in_dim as f32).sqrt();
        let uniform = Uniform::new(-2.0 * scale, 2.0 * scale);

        // Projection matrix  (in_dim × n_components)
        let mut proj = Mat::zeros(in_dim, self.n_components);
        for v in proj.data.iter_mut() {
            *v = normal.sample(&mut rng);
        }
        self.projection = Some(proj);

        // Bias vector  (n_components,)
        let bias: Vec<f32> = (0..self.n_components)
            .map(|_| uniform.sample(&mut rng))
            .collect();
        self.bias = Some(bias);
    }

    fn encode(&self, x: &Mat) -> Mat {
        let proj = self.projection.as_ref().expect("not initialised");
        let bias = self.bias.as_ref().expect("not initialised");
        let mut z = Mat::matmul(x, proj);
        for r in 0..z.rows {
            for c in 0..z.cols {
                let idx = r * z.cols + c;
                z.data[idx] = if z.data[idx] + bias[c] > 0.0 {
                    1.0
                } else {
                    -1.0
                };
            }
        }
        z
    }

    // ── Public API ── //

    /// Train the classifier on labelled data.
    ///
    /// * `x` — Feature matrix, row-major, shape `(n_samples, n_features)`.
    /// * `y` — Integer class labels, length `n_samples`.
    pub fn fit(&mut self, x: &Mat, y: &[i64]) {
        let n = x.rows;
        let d = x.cols;

        if self.projection.is_none() || d != self.in_dim {
            self.init_projection(d);
        }

        // Discover classes
        let mut cls: Vec<i64> = y.to_vec();
        cls.sort();
        cls.dedup();
        self.classes = cls;
        let nc = self.classes.len();

        // 1. Encode
        let z = self.encode(x);
        let m = z.cols;

        // 2. Encode targets
        let t = if nc <= 2 {
            let mut t = Mat::zeros(n, 1);
            for i in 0..n {
                t.data[i] = if y[i] == self.classes[1] { 1.0 } else { -1.0 };
            }
            t
        } else {
            let mut t = Mat::zeros(n, nc);
            for i in 0..n {
                for (ci, &c) in self.classes.iter().enumerate() {
                    t.set(i, ci, if y[i] == c { 1.0 } else { -1.0 });
                }
            }
            t
        };

        // 3. Solve via Primal / Dual auto-switch
        let alpha = (0.005 * n as f32).max(1e-4);

        if n < m {
            // Dual: (Z Zᵀ + αI) a = t  →  w = Zᵀ a
            let zt = z.transpose();
            let mut k = Mat::matmul(&z, &zt);
            for i in 0..n {
                let idx = i * n + i;
                k.data[idx] += alpha;
            }
            let a = k.cholesky_solve(&t);
            self.weights = Some(Mat::matmul(&zt, &a));
        } else {
            // Primal: (ZᵀZ + αI) w = Zᵀ t
            let mut ata = Mat::matmul_at_b(&z, &z);
            for i in 0..m {
                let idx = i * m + i;
                ata.data[idx] += alpha;
            }
            let atb = Mat::matmul_at_b(&z, &t);
            self.weights = Some(ata.cholesky_solve(&atb));
        }
    }

    /// Return raw decision scores for each sample.
    pub fn decision_function(&self, x: &Mat) -> Mat {
        let w = self.weights.as_ref().expect("Not fitted yet");
        let z = self.encode(x);
        Mat::matmul(&z, w)
    }

    /// Predict class labels.
    pub fn predict(&self, x: &Mat) -> Vec<i64> {
        let scores = self.decision_function(x);
        let nc = self.classes.len();
        let mut preds = Vec::with_capacity(x.rows);

        if nc <= 2 {
            for i in 0..x.rows {
                preds.push(if scores.data[i] > 0.0 {
                    self.classes[1]
                } else {
                    self.classes[0]
                });
            }
        } else {
            for i in 0..x.rows {
                let mut best_j = 0;
                let mut best_v = f32::NEG_INFINITY;
                for j in 0..nc {
                    let v = scores.get(i, j);
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                preds.push(self.classes[best_j]);
            }
        }
        preds
    }

    /// Mean accuracy on test data.
    pub fn score(&self, x: &Mat, y: &[i64]) -> f32 {
        let preds = self.predict(x);
        let correct = preds.iter().zip(y.iter()).filter(|(p, t)| p == t).count();
        correct as f32 / y.len() as f32
    }
}

impl std::fmt::Display for ArrowClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ArrowClassifier(n_components={}, random_state={})",
            self.n_components, self.random_state
        )
    }
}

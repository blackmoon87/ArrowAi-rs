//! Multi-class example — 10-class digit-like pattern.

use arrowai::{ArrowClassifier, Mat};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use std::time::Instant;

/// Generate 10-class clusters (simulating digit-like patterns).
fn generate_clusters(n: usize, n_classes: usize, dim: usize, seed: u64) -> (Mat, Vec<i64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 0.3).unwrap();

    // Each class has a random centroid
    let centroid_dist = Normal::new(0.0f32, 3.0).unwrap();
    let mut centroids = Mat::zeros(n_classes, dim);
    for c in 0..n_classes {
        for d in 0..dim {
            centroids.set(c, d, centroid_dist.sample(&mut rng));
        }
    }

    let per_class = n / n_classes;
    let mut x = Mat::zeros(n, dim);
    let mut y = Vec::with_capacity(n);

    for c in 0..n_classes {
        for i in 0..per_class {
            let row = c * per_class + i;
            for d in 0..dim {
                x.set(row, d, centroids.get(c, d) + normal.sample(&mut rng));
            }
            y.push(c as i64);
        }
    }
    (x, y)
}

fn main() {
    println!("==========================================");
    println!("  🏹 ArrowAi-rs — 10-Class Clusters");
    println!("==========================================\n");

    let dim = 20;
    let n_classes = 10;
    let (x_tr, y_tr) = generate_clusters(5000, n_classes, dim, 42);
    let (x_te, y_te) = generate_clusters(1000, n_classes, dim, 99);

    let mut model = ArrowClassifier::new(8192, 42);

    let t0 = Instant::now();
    model.fit(&x_tr, &y_tr);
    let elapsed = t0.elapsed();

    let train_acc = model.score(&x_tr, &y_tr);
    let test_acc = model.score(&x_te, &y_te);

    println!("  Features: {dim}  |  Classes: {n_classes}");
    println!("  Samples : {} train / {} test", x_tr.rows, x_te.rows);
    println!("  Time    : {:.4}s", elapsed.as_secs_f64());
    println!("  Train   : {:.2}%", train_acc * 100.0);
    println!("  Test    : {:.2}%", test_acc * 100.0);
}

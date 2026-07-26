//! ArrowAi — Quick Demo
//!
//! Trains on XOR-style data, concentric circles, and a 4-class quadrant problem.

use arrowai::{ArrowClassifier, Mat};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use std::time::Instant;

fn generate_xor(n: usize, seed: u64) -> (Mat, Vec<i64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let mut x = Mat::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let a = normal.sample(&mut rng);
        let b = normal.sample(&mut rng);
        x.set(i, 0, a);
        x.set(i, 1, b);
        y.push(if (a > 0.0) == (b > 0.0) { 1 } else { 0 });
    }
    (x, y)
}

fn generate_circles(n: usize, seed: u64) -> (Mat, Vec<i64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let mut x = Mat::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let a = normal.sample(&mut rng);
        let b = normal.sample(&mut rng);
        x.set(i, 0, a);
        x.set(i, 1, b);
        let r = (a * a + b * b).sqrt();
        y.push(if r < 1.0 { 0 } else { 1 });
    }
    (x, y)
}

fn generate_quadrants(n: usize, seed: u64) -> (Mat, Vec<i64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let mut x = Mat::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let a = normal.sample(&mut rng);
        let b = normal.sample(&mut rng);
        x.set(i, 0, a);
        x.set(i, 1, b);
        let label = if a > 0.0 { 2 } else { 0 } + if b > 0.0 { 1 } else { 0 };
        y.push(label);
    }
    (x, y)
}

fn run_test(name: &str, x_tr: &Mat, y_tr: &[i64], x_te: &Mat, y_te: &[i64], nc: usize) {
    let mut model = ArrowClassifier::new(4096, 42);

    let t0 = Instant::now();
    model.fit(x_tr, y_tr);
    let elapsed = t0.elapsed();

    let train_acc = model.score(x_tr, y_tr);
    let test_acc = model.score(x_te, y_te);

    println!("──────────────────────────────────────────");
    println!("  {name}");
    println!("──────────────────────────────────────────");
    println!("  Samples : {} train / {} test  ({nc} classes)", x_tr.rows, x_te.rows);
    println!("  Time    : {:.4}s", elapsed.as_secs_f64());
    println!("  Train   : {:.2}%", train_acc * 100.0);
    println!("  Test    : {:.2}%", test_acc * 100.0);
    println!();
}

fn main() {
    println!("==========================================");
    println!("  🏹 ArrowAi-rs — Quick Demo");
    println!("==========================================\n");

    // 1. XOR
    let (x_tr, y_tr) = generate_xor(4000, 42);
    let (x_te, y_te) = generate_xor(1000, 99);
    run_test("XOR (binary, non-linear)", &x_tr, &y_tr, &x_te, &y_te, 2);

    // 2. Circles
    let (x_tr, y_tr) = generate_circles(4000, 42);
    let (x_te, y_te) = generate_circles(1000, 99);
    run_test("Concentric Circles", &x_tr, &y_tr, &x_te, &y_te, 2);

    // 3. Quadrants (4-class)
    let (x_tr, y_tr) = generate_quadrants(4000, 42);
    let (x_te, y_te) = generate_quadrants(1000, 99);
    run_test("4-Class Quadrants", &x_tr, &y_tr, &x_te, &y_te, 4);
}

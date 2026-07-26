//! Benchmark — Nightmare 10D Parity + Concentric Shells.

use arrowai::{ArrowClassifier, Mat};
use rand::SeedableRng;
use rand_distr::{Distribution, Uniform};
use std::time::Instant;

fn generate_nightmare(n: usize, dim: usize, r: f32, seed: u64) -> (Mat, Vec<i64>) {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let uniform = Uniform::new(-r, r);
    let mut x = Mat::zeros(n, dim);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let mut sign_prod: f32 = 1.0;
        let mut norm_sq: f32 = 0.0;

        for d in 0..dim {
            let v = uniform.sample(&mut rng);
            x.set(i, d, v);
            sign_prod *= v.signum();
            norm_sq += v * v;
        }

        let parity = if sign_prod > 0.0 { 1i64 } else { 0 };
        let shell = (norm_sq.sqrt().floor() as i64) % 2;
        y.push(parity ^ shell);
    }
    (x, y)
}

fn main() {
    println!("==========================================");
    println!("  🏹 ArrowAi-rs — Nightmare 10D Benchmark");
    println!("==========================================\n");

    let (x_tr, y_tr) = generate_nightmare(8000, 10, 5.0, 42);
    let (x_te, y_te) = generate_nightmare(2000, 10, 5.0, 99);

    for &nc in &[2048usize, 4096, 8192, 12288] {
        let mut model = ArrowClassifier::new(nc, 42);

        let t0 = Instant::now();
        model.fit(&x_tr, &y_tr);
        let elapsed = t0.elapsed();

        let train_acc = model.score(&x_tr, &y_tr);
        let test_acc = model.score(&x_te, &y_te);

        println!(
            "  Components: {nc:<6} | Time: {:.3}s | Train: {:.2}% | Test: {:.2}%",
            elapsed.as_secs_f64(),
            train_acc * 100.0,
            test_acc * 100.0
        );
    }
}

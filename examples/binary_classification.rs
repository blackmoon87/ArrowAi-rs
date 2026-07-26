//! Binary classification example — Interlocking Moons.

use arrowai::{ArrowClassifier, Mat};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::time::Instant;

fn generate_moons(n: usize, noise: f32, seed: u64) -> (Mat, Vec<i64>) {
    let half = n / 2;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, noise).unwrap();
    let pi = std::f32::consts::PI;
    let uniform = Uniform::new(0.0f32, pi);

    let mut x = Mat::zeros(n, 2);
    let mut y = Vec::with_capacity(n);

    // Upper moon
    for i in 0..half {
        let angle = uniform.sample(&mut rng);
        x.set(i, 0, angle.cos() + normal.sample(&mut rng));
        x.set(i, 1, angle.sin() + normal.sample(&mut rng));
        y.push(0);
    }
    // Lower moon
    for i in half..n {
        let angle = uniform.sample(&mut rng);
        x.set(i, 0, 1.0 - angle.cos() + normal.sample(&mut rng));
        x.set(i, 1, 1.0 - angle.sin() - 0.5 + normal.sample(&mut rng));
        y.push(1);
    }
    (x, y)
}

fn main() {
    println!("==========================================");
    println!("  🏹 ArrowAi-rs — Binary Classification");
    println!("==========================================\n");

    let (x_tr, y_tr) = generate_moons(8000, 0.15, 42);
    let (x_te, y_te) = generate_moons(2000, 0.15, 99);

    let mut model = ArrowClassifier::new(4096, 42);

    let t0 = Instant::now();
    model.fit(&x_tr, &y_tr);
    let elapsed = t0.elapsed();

    println!("  Samples : {} train / {} test", x_tr.rows, x_te.rows);
    println!("  Time    : {:.4}s", elapsed.as_secs_f64());
    println!("  Train   : {:.2}%", model.score(&x_tr, &y_tr) * 100.0);
    println!("  Test    : {:.2}%", model.score(&x_te, &y_te) * 100.0);
}

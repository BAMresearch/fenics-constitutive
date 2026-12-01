//! Timings and accuracy of the spectral functions and of the Hencky models.
//!
//! Run with `cargo run --release --example bench_finite_strain -p comfe-rs`.
use std::hint::black_box;
use std::time::Instant;

use comfe::finite_strain::tensor::{
    from_spectral, half_log_pade, half_log_spectral, sym_eigen, PADE_LOG_RADIUS,
};
use comfe::finite_strain::{HenckyElasticity3D, HenckyPlasticity3D};
use comfe::interfaces::{evaluate_finite_strain_model, FiniteStrainConstitutiveModelFn};
use comfe::plasticity::IsotropicMises3D;
use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use rand::distributions::{Distribution, Standard};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Symmetric matrix with random direction and the given Frobenius norm.
fn random_symmetric(rng: &mut StdRng, norm: f64) -> Matrix3<f64> {
    let a: Matrix3<f64> = Standard.sample(rng);
    let a = a.map(|value| 2.0 * value - 1.0);
    let a = 0.5 * (a + a.transpose());
    a * (norm / a.norm())
}

/// Rotation, uniformly distributed over SO(3).
fn random_rotation(rng: &mut StdRng) -> Matrix3<f64> {
    let q: UnitQuaternion<f64> = Standard.sample(rng);
    q.to_rotation_matrix().into_inner()
}

fn time<F: FnMut()>(label: &str, n: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{:<52}{:>9.1} ns per call", label, best / n as f64 * 1e9);
    best
}

fn main() {
    let n = 200_000;
    let mut rng = StdRng::seed_from_u64(42);

    // b = I + X with |X| log-uniform in [1e-8, 0.5], arbitrary orientation
    let near_identity: Vec<Matrix3<f64>> = (0..n)
        .map(|_| {
            let norm = 10f64.powf(rng.gen_range(-8.0..-0.3));
            Matrix3::identity() + random_symmetric(&mut rng, norm)
        })
        .collect();
    // nearly degenerate matrices: two eigenvalues differing by 1e-10 relative
    let degenerate: Vec<Matrix3<f64>> = (0..n)
        .map(|_| {
            let l = rng.gen_range(0.5..1.5);
            let q = random_rotation(&mut rng);
            let a = from_spectral(&Vector3::new(l, l * (1.0 + 1e-10), 2.0 * l), &q);
            0.5 * (a + a.transpose())
        })
        .collect();

    println!("--- eigen decomposition of b - I ---");
    time("Jacobi (sym_eigen)", n, || {
        for b in &near_identity {
            black_box(sym_eigen(&black_box(b - Matrix3::identity())));
        }
    });
    time("nalgebra SymmetricEigen", n, || {
        for b in &near_identity {
            black_box((black_box(b - Matrix3::identity())).symmetric_eigen());
        }
    });

    println!("--- relative reconstruction error, nearly degenerate ---");
    let (mut jacobi_error, mut nalgebra_error): (f64, f64) = (0.0, 0.0);
    for a in &degenerate {
        let (l, q) = sym_eigen(a);
        jacobi_error = jacobi_error.max((from_spectral(&l, &q) - a).norm() / a.norm());
        let e = a.symmetric_eigen();
        nalgebra_error = nalgebra_error
            .max((from_spectral(&e.eigenvalues, &e.eigenvectors) - a).norm() / a.norm());
    }
    println!("{:<52}{:>12.1e}", "Jacobi", jacobi_error);
    println!("{:<52}{:>12.1e}", "nalgebra SymmetricEigen", nalgebra_error);

    println!("--- 1/2 ln b ---");
    time("spectral (Jacobi + ln_1p)", n, || {
        for b in &near_identity {
            black_box(half_log_spectral(black_box(b)));
        }
    });
    let inside: Vec<&Matrix3<f64>> = near_identity
        .iter()
        .filter(|b| (*b - Matrix3::identity()).norm() <= PADE_LOG_RADIUS)
        .collect();
    time("Pade [4/4] (inside the radius)", inside.len(), || {
        for b in &inside {
            black_box(half_log_pade(black_box(b)));
        }
    });

    println!("--- HenckyElasticity3D, per quadrature point ---");
    {
        let f: Vec<f64> = near_identity
            .iter()
            .zip(std::iter::repeat_with(|| random_rotation(&mut rng)))
            .flat_map(|(b, r)| {
                // F = R V with V^2 = b, i.e. an arbitrary rotation of the sampled stretch
                let (half_log, _, _) = half_log_spectral(b).unwrap();
                let f = r * comfe::finite_strain::tensor::expm_sym(&half_log);
                let mut row_major = [0.0; 9];
                for i in 0..3 {
                    for j in 0..3 {
                        row_major[3 * i + j] = f[(i, j)];
                    }
                }
                row_major
            })
            .collect();
        let mut tau = vec![0.0; 6 * n];
        let mut tangent = vec![0.0; 36 * n];
        for with_tangent in [false, true] {
            time(
                &format!("|b - I| log-uniform in [1e-8, 0.5], {} tangent", if with_tangent { "with" } else { "no" }),
                n,
                || {
                    evaluate_finite_strain_model::<0, 0, 2, 2, HenckyElasticity3D>(
                        0.0,
                        0.0,
                        &f,
                        &mut tau,
                        if with_tangent { Some(&mut tangent) } else { None },
                        &mut [],
                        &[80.77, 166.67],
                    )
                    .unwrap();
                },
            );
        }
    }

    println!("--- HenckyPlasticity3D<IsotropicMises3D>, per quadrature point ---");
    type Model = HenckyPlasticity3D<4, 4, IsotropicMises3D>;
    let parameters = [80.77, 166.67, 0.2, 10.0];
    let h = Matrix3::new(1.0, 0.3, -0.2, 0.1, -0.5, 0.2, 0.0, 0.3, -0.4);
    for (label, scale) in [("elastic", 1e-4_f64), ("plastic", 1e-2_f64)] {
        let f_point: Matrix3<f64> = random_rotation(&mut rng) * (Matrix3::identity() + h * scale);
        let f: Vec<f64> = (0..n)
            .flat_map(|_| {
                let mut row_major = [0.0; 9];
                for i in 0..3 {
                    for j in 0..3 {
                        row_major[3 * i + j] = f_point[(i, j)];
                    }
                }
                row_major
            })
            .collect();
        let history_0: Vec<f64> = (0..n).flat_map(|_| Model::initial_history()).collect();
        let mut tau = vec![0.0; 6 * n];
        let mut tangent = vec![0.0; 36 * n];
        for with_tangent in [false, true] {
            let mut history = history_0.clone();
            time(
                &format!("{} step, {} tangent", label, if with_tangent { "with" } else { "no" }),
                n,
                || {
                    history.copy_from_slice(&history_0);
                    evaluate_finite_strain_model::<2, 7, 4, 4, Model>(
                        0.0,
                        0.0,
                        &f,
                        &mut tau,
                        if with_tangent { Some(&mut tangent) } else { None },
                        &mut history,
                        &parameters,
                    )
                    .unwrap();
                },
            );
        }
    }
}

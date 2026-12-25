use colmat::{
    Mat, Par, ParShape,
    diag::{DiagMut, DiagRef},
    dyn_stack::{MemBuffer, MemStack},
    linalg::evd::{
        ComputeEigenvectors, tridiagonal_self_adjoint_evd, tridiagonal_self_adjoint_evd_scratch,
    },
};

use super::{
    SolverReal,
    deflation::{Plan, System},
    merge_tree, scale_of,
};

/// Children come before their parent, and every split happens once.
#[test]
fn tree_merges_every_boundary_after_its_children() {
    for tiles in 0..20 {
        let tree = merge_tree(tiles);
        let mut splits: Vec<_> = tree.iter().map(|x| x.split).collect();
        splits.sort_unstable();
        assert_eq!(splits, (1..tiles).collect::<Vec<_>>());
        let mut solved: Vec<_> = (0..tiles).map(|k| k..k + 1).collect();
        for node in &tree {
            for half in [node.tiles.start..node.split, node.split..node.tiles.end] {
                let child = solved.iter().position(|x| *x == half);
                solved.swap_remove(child.expect("child is solved"));
            }
            solved.push(node.tiles.clone());
        }
        assert!(solved.len() == 1 || tiles == 0);
    }
}

#[test]
fn scale_brings_the_largest_entry_near_one() {
    fn check<T: SolverReal>(entries: &[T]) {
        for &x in entries {
            let y = x * scale_of([T::ZERO, x].into_iter());
            assert!(y.magnitude() >= T::ONE && y.magnitude() < T::TWO, "{x:?}");
        }
    }
    check(&[
        1.0,
        -1.0,
        1.9,
        2.0,
        1e-300,
        1e300,
        f64::MAX,
        -f64::MIN_POSITIVE * 1e10,
        1e-307,
        f64::MIN_POSITIVE,
    ]);
    check(&[1.0_f32, -3.0, 1e-25, 1e30, f32::MAX]);
    check(&[1e-37_f32, -1.2e-38, f32::MIN_POSITIVE]);
    assert_eq!(scale_of([0.0_f64].into_iter()), 1.0);
    assert!(scale_of([5e-324_f64].into_iter()).is_finite());
}

#[test]
#[should_panic(expected = "finite")]
fn nan_is_rejected() {
    scale_of([1.0, f64::NAN].into_iter());
}

/// The merge of the two halves of a Laplacian with entries near the smallest
/// normal number.
#[test]
fn tiny_laplacian_is_not_deflated_away() {
    let (diagonal, off_diagonal) = (2e-37_f32, -1e-37_f32);
    let scale = scale_of([diagonal, off_diagonal].into_iter());
    let rho = off_diagonal * scale;
    let half = |cut: usize| {
        let mut d = [diagonal * scale; 4];
        d[cut] -= rho.abs();
        let e = [rho, rho, rho, 0.0];
        let mut values = [0.0; 4];
        let mut vectors = Mat::zeros(4, 4);
        let mut memory = MemBuffer::new(tridiagonal_self_adjoint_evd_scratch::<f32>(
            4,
            ComputeEigenvectors::Yes,
            ParShape::Seq,
            Default::default(),
        ));
        tridiagonal_self_adjoint_evd(
            DiagRef::from_slice(&d),
            DiagRef::from_slice(&e),
            DiagMut::from_slice_mut(&mut values),
            Some(vectors.as_mut()),
            Par::Seq,
            MemStack::new(&mut memory),
            Default::default(),
        )
        .expect("converges");
        // The row at the cut.
        let row: Vec<_> = (0..4).map(|j| vectors[(cut, j)]).collect();
        let system = System {
            values: values.to_vec(),
            order: (0..4).collect(),
        };
        (system, row)
    };
    let ((upper, mut z), (lower, z_lower)) = (half(3), half(0));
    z.extend(z_lower);
    let plan = Plan::new(rho, &upper, &lower, z, &[0; 8], 1, 0);
    // The halves are mirror images, so each eigenvalue appears twice.
    assert_eq!(plan.kept, 4);
}

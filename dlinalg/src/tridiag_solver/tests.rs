use super::{SolverReal, merge_tree, scale_of};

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
    ]);
    check(&[1.0_f32, -3.0, 1e-25, 1e30, f32::MAX]);
    assert_eq!(scale_of([0.0_f64].into_iter()), 1.0);
    assert!(scale_of([5e-324_f64].into_iter()).is_finite());
}

#[test]
#[should_panic(expected = "finite")]
fn nan_is_rejected() {
    scale_of([1.0, f64::NAN].into_iter());
}

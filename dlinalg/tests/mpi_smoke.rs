//! Smoke test launched under `mpiexec -n 6` with a time limit.

use mpi::collective::SystemOperation;
use mpi::environment::Threading;
use mpi::traits::*;

fn main() {
    let (universe, provided) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    assert!(provided >= Threading::Funneled);
    let world = universe.world();
    assert_eq!(world.size(), 6);
    let mut rank_sum = 0;
    world.all_reduce_into(&world.rank(), &mut rank_sum, SystemOperation::sum());
    assert_eq!(rank_sum, 15);
}

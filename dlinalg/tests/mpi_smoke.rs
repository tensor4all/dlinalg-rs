//! MPI kernel integration test, launched with 1, 4 or 6 ranks under a timeout.

use dlinalg::{
    Axis, Distribution, Matrix, Panel, PanelAxis, broadcast_panel, broadcast_panel_transposed,
    mpi::{Grid, Scalar},
};
use dlinalg_flow::{Flow, Options, Use, run};
use mpi::{collective::SystemOperation, environment::Threading, traits::*};
use num_complex::{Complex32, Complex64};
use threadteam::{Exec, Pool};

fn kernels<'env, T>(f: &mut Flow<'_, 'env>, grid: &Grid<'env>, scalar: impl Fn(i32) -> T)
where
    T: Scalar + Send + Sync + PartialEq + std::fmt::Debug + 'env,
{
    let p = grid.pipelines(f, 2).unwrap();
    let (r, c) = grid.coords();
    let (nr, nc) = grid.shape();
    let rank = r * nc + c;
    let size = nr * nc;
    for (chain, local_rank, root) in [
        (&p.row[0], c, nc - 1),
        (&p.col[1], r, nr - 1),
        (&p.full[0], rank, size - 1),
    ] {
        let value = scalar(2);
        let input = if local_rank == root {
            value
        } else {
            scalar(-1)
        };
        f.comm(
            chain,
            Use::Exclusive,
            &[],
            move |comm, _| comm.broadcast(root, vec![input]),
            move |req, _| assert_eq!(req.into_buffer(), [value]),
        );
    }
    let value = scalar(rank + 1);
    let sum = scalar(size * (size + 1) / 2);
    f.comm(
        &p.full[0],
        Use::Exclusive,
        &[],
        move |comm, _| comm.reduce(size - 1, SystemOperation::sum(), vec![value]),
        move |req, _| {
            if rank == size - 1 {
                assert_eq!(req.into_buffer(), [sum]);
            }
        },
    );
    f.comm(
        &p.full[0],
        Use::Exclusive,
        &[],
        move |comm, _| comm.all_reduce(SystemOperation::sum(), vec![value]),
        move |req, _| assert_eq!(req.into_buffer(), [sum]),
    );
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    for tag in [1, 0] {
        let sentinel = scalar(-1);
        let expected = scalar(prev * 2 + tag);
        f.comm(
            &p.full[1],
            Use::Shared,
            &[],
            move |comm, _| comm.receive(prev, tag, vec![sentinel]),
            move |req, _| assert_eq!(req.into_buffer(), [expected]),
        );
    }
    for tag in [0, 1] {
        let payload = scalar(rank * 2 + tag);
        f.comm(
            &p.full[1],
            Use::Shared,
            &[],
            move |comm, _| {
                assert!(comm.send(next, -1, vec![0]).is_err());
                if let Some(invalid) = comm.tag_upper_bound().checked_add(1) {
                    assert!(comm.receive(prev, invalid, vec![0]).is_err());
                }
                comm.send(next, tag, vec![payload])
            },
            |_, _| {},
        );
    }
}

fn panels<T: Scalar + Send + Sync + PartialEq + std::fmt::Debug>(
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    options: Options,
    n: usize,
    axis: PanelAxis,
    transposed: bool,
    scalar: impl Fn(i32) -> T,
) {
    let (nr, nc) = grid.shape();
    let (r, c) = grid.coords();
    let rows = Axis::new(n, 2, 2, nr as usize, r as usize, (nr - 1) as usize, 0);
    let cols = Axis::new(n, 2, 2, nc as usize, c as usize, (nc - 1) as usize, 0);
    let dist = Distribution { rows, cols };
    let width = n.min(2);
    let (long, mirror, rank, root, rr, cc) = match axis {
        PanelAxis::Column => (rows, cols, c, nc - 1, 0..n, 0..width),
        PanelAxis::Row => (cols, rows, r, nr - 1, 0..width, 0..n),
    };
    let expected = |global: usize, short: usize| scalar(11 + (global * width + short) as i32);
    let sentinel = scalar(-1);
    let mut panel = Panel::new(dist, axis);
    let mut view = panel.view_mut(rr, cc, sentinel);
    if rank == root {
        let mut local = view.local_mut();
        for j in 0..local.ncols() {
            for i in 0..local.nrows() {
                let (along, short) = if axis == PanelAxis::Column {
                    (i, j)
                } else {
                    (j, i)
                };
                local[(i, j)] = expected(long.global_element(along).unwrap(), short);
            }
        }
    }
    let mut targets: Vec<_> = (0..if transposed { mirror.local_tiles() } else { 0 })
        .map(|k| {
            let g = mirror.global_tile(k).unwrap();
            let len = long.tile_range(g).unwrap().len();
            let (h, w) = if axis == PanelAxis::Column {
                (len, width)
            } else {
                (width, len)
            };
            let d = Distribution {
                rows: Axis::new(h, 2, 2, 1, 0, 0, 0),
                cols: Axis::new(w, 2, 2, 1, 0, 0, 0),
            };
            Matrix::new(d, sentinel)
        })
        .collect();
    run(exec, options, |f| {
        let p = grid.pipelines(f, 2).unwrap();
        let tiles: Vec<_> = view
            .into_tiles()
            .into_iter()
            .map(|t| f.register(t))
            .collect();
        let mirrored: Vec<_> = targets
            .iter_mut()
            .enumerate()
            .map(|(k, matrix)| {
                let g = mirror.global_tile(k).unwrap();
                long.local_tile(g)
                    .is_none()
                    .then(|| f.register(matrix.view_mut().into_tiles().pop().unwrap()))
            })
            .collect();
        // Each path starts from a fresh panel, so Stage 2 cannot use values
        // left by an earlier broadcast if Stage 1 is omitted or runs too late.
        if transposed {
            broadcast_panel_transposed(f, &p, 1, axis, root, rank, long, mirror, &tiles, &mirrored);
        } else {
            broadcast_panel(f, &p, 0, axis, root, rank, &tiles);
        }
        let check =
            |f: &mut Flow<'_, '_>, tile: &dlinalg_flow::Data<dlinalg::Tile<'_, T>>, global| {
                let guard = f.wait(tile);
                let tile = guard.read().unwrap();
                let elements = long.tile_range(global).unwrap();
                for (k, g) in elements.enumerate() {
                    for short in 0..width {
                        let pos = if axis == PanelAxis::Column {
                            (k, short)
                        } else {
                            (short, k)
                        };
                        assert_eq!(tile[pos], expected(g, short));
                    }
                }
            };
        for (k, tile) in tiles.iter().enumerate() {
            check(f, tile, long.global_tile(k).unwrap());
        }
        for (k, tile) in mirrored.iter().enumerate() {
            if let Some(tile) = tile {
                check(f, tile, mirror.global_tile(k).unwrap());
            }
        }
    });
}

fn main() {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let (r, c) = match universe.world().size() {
        1 => (1, 1),
        4 => (2, 2),
        6 => (2, 3),
        n => panic!("unsupported MPI size {n}"),
    };
    std::thread::scope(|scope| {
        scope
            .spawn(|| assert!(Grid::new(&universe, r, c).is_err()))
            .join()
            .unwrap();
    });
    let grid = Grid::new(&universe, r, c).unwrap();
    if std::env::args().any(|arg| arg == "--drop-unfinished") {
        run(
            &mut Exec::serial(),
            grid.flow_options(Options::default()),
            |f| {
                let p = grid.pipelines(f, 1).unwrap();
                f.comm(
                    &p.full[0],
                    Use::Shared,
                    &[],
                    |comm, _| {
                        let rank = universe.world().rank();
                        drop(comm.receive(rank, 9, vec![0_u64])?);
                        comm.send(rank, 9, vec![42_u64])
                    },
                    |_, _| {},
                );
            },
        );
        panic!("unfinished request drop returned");
    }
    let real32 = |x| x as f32;
    let real64 = |x| x as f64;
    let complex32 = |x| Complex32::new(x as f32, -0.5 * x as f32);
    let complex64 = |x| Complex64::new(x as f64, 1.5 * x as f64);
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let mut exec = Exec::new(&pool, 2).unwrap();
    for serial in [true, false, universe.world().rank() % 2 == 0] {
        let options = grid.flow_options(Options {
            serial,
            ..Options::default()
        });
        let stats = run(&mut exec, options, |f| {
            kernels(f, &grid, real32);
            kernels(f, &grid, real64);
            kernels(f, &grid, complex32);
            kernels(f, &grid, complex64);
        });
        assert_eq!(stats.participants, if serial { 1 } else { 2 });
        for n in [1, 7] {
            for axis in [PanelAxis::Row, PanelAxis::Column] {
                for transposed in [false, true] {
                    panels(&grid, &mut exec, options, n, axis, transposed, real32);
                    panels(&grid, &mut exec, options, n, axis, transposed, real64);
                    panels(&grid, &mut exec, options, n, axis, transposed, complex32);
                    panels(&grid, &mut exec, options, n, axis, transposed, complex64);
                }
            }
        }
    }
}

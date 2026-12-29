//! Small fixed-input test of the eigensolver benchmark program, launched with
//! 1, 4 or 6 ranks under a timeout. It exercises every stage on a tiny matrix
//! and checks the settings and metadata recorded with each number.

#[path = "../benches/support/mod.rs"]
mod support;

use std::time::Duration;

use dlinalg::mpi::Grid;
use dlinalg_flow::Options;
use mpi::{environment::Threading, topology::SimpleCommunicator, traits::*};
use support::{
    Coordinator, Stage, collect_metadata, detect_ranks_per_node, measure_stage, parse_args,
    resolve_settings, thread_per_sweep, write_record,
};
use threadteam::{Exec, Pool};

fn grid_shape(ranks: i32) -> (i32, i32) {
    match ranks {
        1 => (1, 1),
        4 => (2, 2),
        6 => (2, 3),
        other => panic!("unsupported MPI size {other}"),
    }
}

fn main() {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let world = SimpleCommunicator::world();
    let ranks = world.size();
    let world_size = ranks as usize;
    let (rows, cols) = grid_shape(ranks);
    let grid = Grid::new(&universe, rows, cols).expect("construct MPI grid");
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(Duration::from_secs(2))
        .build()
        .expect("build pool");
    let mut exec = Exec::new(&pool, 2).expect("create exec");

    let metadata = (world.rank() == 0).then(collect_metadata);
    if let Some(metadata) = &metadata {
        assert!(!metadata.hostname.is_empty());
        assert!(metadata.packages.contains("dlinalg 0.1.0"));
        assert!(metadata.packages.contains("colmat "));
        assert!(!metadata.mpi_library.is_empty());
        assert!(metadata.rustc.contains("rustc "));
    }
    assert!(detect_ranks_per_node(world_size) >= 1);

    let mut band_sum = None;
    let mut thread_sum = None;
    let mut dedicated_eigenvalue_sum = None;
    let mut first_sample = None;
    for stage in Stage::ALL {
        if stage == Stage::ThreadPerSweep && world_size != 1 {
            continue;
        }
        let mut cfg = parse_args([
            "--stage".to_string(),
            stage.name().to_string(),
            "--n".to_string(),
            "9".to_string(),
            "--tile".to_string(),
            "4".to_string(),
            "--block".to_string(),
            "4".to_string(),
            "--coordinator".to_string(),
            "dedicated".to_string(),
            "--threads".to_string(),
            "2".to_string(),
            "--grid".to_string(),
            format!("{rows}x{cols}"),
            "--scalar".to_string(),
            "f64".to_string(),
            "--repeats".to_string(),
            "1".to_string(),
            "--warmup".to_string(),
            "0".to_string(),
            "--ranks-per-node".to_string(),
            world_size.to_string(),
        ])
        .expect("parse fixed benchmark arguments");
        if stage.uses_band() {
            if stage.is_full_solver() {
                // The full solver derives the band width from the tile size.
                cfg.band = None;
                cfg.chunk = None;
                cfg.distributed = None;
            } else {
                cfg.band = Some(2);
            }
        }
        if stage == Stage::BandToTridiagonal {
            cfg.chunk = Some(2);
            cfg.distributed = Some(2);
        }
        let settings =
            resolve_settings(&cfg, world_size, world_size).expect("resolve fixed settings");
        assert_eq!(settings.tile_size, 4);
        assert_eq!(settings.ranks_per_node, world_size);
        assert_eq!(settings.coordinator, Coordinator::Dedicated);
        if stage.is_full_solver() {
            assert_eq!(settings.band_width, Some(4));
            assert_eq!(settings.bulge_chunk, Some(256));
            assert_eq!(settings.bulge_distributed, Some(8192));
        }
        let samples = measure_stage::<f64>(&cfg, &settings, &grid, &mut exec, Options::default())
            .expect("measure fixed stage");
        assert_eq!(samples.len(), 1);
        let sample = &samples[0];
        assert!(sample.elapsed_seconds >= 0.0);
        assert!(sample.setup_seconds >= 0.0);
        if stage == Stage::ThreadPerSweep {
            assert!(sample.stats.is_none());
            thread_sum = sample.value;
        } else {
            assert!(sample.stats.is_some(), "{} has no stats", stage.name());
        }
        if stage == Stage::Cholesky {
            assert_eq!(sample.info, Some(0));
        }
        if let Some(value) = sample.value {
            assert!(value.is_finite(), "{} value is not finite", stage.name());
        }
        if stage == Stage::BandToTridiagonal {
            band_sum = sample.value;
        }
        if stage == Stage::HermitianEigensolver {
            dedicated_eigenvalue_sum = sample.value;
        }
        if stage == Stage::BandToTridiagonal && first_sample.is_none() {
            first_sample = Some((cfg.clone(), settings.clone(), sample.clone()));
        }
    }

    if world_size == 1 {
        let (a, b) = (
            band_sum.expect("band diagonal"),
            thread_sum.expect("sweep diagonal"),
        );
        assert!((a - b).abs() < 1e-6, "thread_per_sweep {b} != tasks {a}");
        let direct = thread_per_sweep::<f64>(9, 2, 2);
        assert_eq!(direct.len(), 9);
    }

    // Coordinator short-tasks mode runs the full solver and gives the same
    // eigenvalues as the dedicated coordinator on the same tiny matrix.
    let mut short_cfg = parse_args([
        "--stage".to_string(),
        "hermitian_eigensolver".to_string(),
        "--n".to_string(),
        "9".to_string(),
        "--tile".to_string(),
        "4".to_string(),
        "--block".to_string(),
        "4".to_string(),
        "--coordinator".to_string(),
        "short-tasks".to_string(),
        "--threads".to_string(),
        "2".to_string(),
        "--grid".to_string(),
        format!("{rows}x{cols}"),
        "--scalar".to_string(),
        "f64".to_string(),
        "--repeats".to_string(),
        "1".to_string(),
        "--ranks-per-node".to_string(),
        world_size.to_string(),
    ])
    .expect("parse short-tasks arguments");
    short_cfg.out = None;
    let short_settings =
        resolve_settings(&short_cfg, world_size, world_size).expect("resolve short-tasks settings");
    let short_samples = measure_stage::<f64>(
        &short_cfg,
        &short_settings,
        &grid,
        &mut exec,
        Options {
            coordinator_tasks: true,
            ..Options::default()
        },
    )
    .expect("measure short-tasks solver");
    assert_eq!(short_samples.len(), 1);
    assert_eq!(short_samples[0].stats.expect("stats").participants, 2);
    let short_sum = short_samples[0].value.expect("short-tasks eigenvalues");
    let dedicated_sum = dedicated_eigenvalue_sum.expect("dedicated eigenvalues");
    assert!(
        (short_sum - dedicated_sum).abs() < 1e-6,
        "short-tasks eigenvalues {short_sum} != dedicated {dedicated_sum}"
    );

    // The record written for a sample carries settings, host and versions.
    if let Some(metadata) = &metadata {
        let (cfg, settings, sample) = first_sample.expect("at least one stage");
        let mut record = Vec::new();
        write_record(
            &mut record,
            "sample",
            &sample,
            None,
            &cfg,
            &settings,
            metadata,
        )
        .expect("write record");
        let text = String::from_utf8(record).expect("utf8 record");
        for expected in [
            "\"record_kind\":\"sample\"",
            "\"tile_size\":4",
            "\"band_width\":2",
            "\"bulge_chunk\":2",
            "\"coordinator\":\"dedicated\"",
            &format!("\"ranks_per_node\":{world_size}"),
            "\"packages\":",
            "\"mpi_library\":",
            "\"hostname\":",
            "\"elapsed_seconds\":",
        ] {
            assert!(text.contains(expected), "record misses {expected}: {text}");
        }
    }

    // Full-solver overrides of derived settings are rejected.
    let bad = parse_args([
        "--stage".to_string(),
        "hermitian_eigensolver".to_string(),
        "--tile".to_string(),
        "4".to_string(),
        "--band".to_string(),
        "2".to_string(),
    ])
    .expect("parse bad override");
    assert!(resolve_settings(&bad, world_size, world_size).is_err());
}

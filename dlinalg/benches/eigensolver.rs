//! Benchmark program for every stage and the full standard and generalized
//! Hermitian eigensolver (issue #14).
//!
//! Every emitted number is a JSON line carrying the settings, host facts and
//! library versions that produced it. Run it collectively, for example:
//!
//! ```sh
//! cargo build --locked --release -p dlinalg --features mpi --bench eigensolver
//! exe=$(find target/release/deps -maxdepth 1 -name 'eigensolver-*' ! -name '*.d' | head -n 1)
//! mpiexec -n 4 "$exe" \
//!   --stage band_to_tridiagonal --n 512 --tile 64 --band 16 --chunk 64 \
//!   --coordinator dedicated --threads 2 --repeats 3 --out records.jsonl
//! ```
//!
//! The `thread_per_sweep` stage is the one-thread-per-sweep variant of band to
//! tridiagonal and runs on one rank.

#[path = "support/mod.rs"]
mod support;

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Duration,
};

use dlinalg::mpi::Grid;
use dlinalg_flow::Options;
use mpi::{
    collective::SystemOperation, environment::Threading, topology::SimpleCommunicator, traits::*,
};
use num_complex::{Complex32, Complex64};
use support::{
    Config, Coordinator, Metadata, Sample, ScalarKind, Settings, collect_metadata,
    detect_ranks_per_node, measure_stage, parse_args, resolve_settings, usage, write_record,
};
use threadteam::{Exec, Pool};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{}", usage());
        return;
    }
    let cfg = match parse_args(args) {
        Ok(cfg) => cfg,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    };

    let (universe, _) =
        mpi::initialize_with_threading(Threading::Funneled).expect("initialize MPI");
    let world = SimpleCommunicator::world();
    let world_size = world.size() as usize;
    let settings = match resolve_settings(&cfg, world_size, detect_ranks_per_node(world_size)) {
        Ok(settings) => settings,
        Err(error) => {
            eprintln!("error: {error}");
            world.abort(2);
        }
    };
    let grid = Grid::new(
        &universe,
        settings.grid_rows as i32,
        settings.grid_cols as i32,
    )
    .expect("construct MPI grid");
    let pool = Pool::builder()
        .threads(settings.threads)
        .acquire_timeout(Duration::from_secs(2))
        .build()
        .expect("build threadteam pool");
    let mut exec = Exec::new(&pool, settings.threads).expect("create threadteam exec");
    let options = Options {
        serial: settings.serial,
        coordinator_tasks: settings.coordinator == Coordinator::ShortTasks,
        ..Options::default()
    };

    let mut samples = match settings.scalar {
        ScalarKind::F64 => measure_stage::<f64>(&cfg, &settings, &grid, &mut exec, options),
        ScalarKind::F32 => measure_stage::<f32>(&cfg, &settings, &grid, &mut exec, options),
        ScalarKind::C64 => measure_stage::<Complex64>(&cfg, &settings, &grid, &mut exec, options),
        ScalarKind::C32 => measure_stage::<Complex32>(&cfg, &settings, &grid, &mut exec, options),
    }
    .unwrap_or_else(|error| {
        eprintln!("error: {error}");
        world.abort(2);
    });

    let local: Vec<f64> = samples
        .iter()
        .map(|sample| sample.elapsed_seconds)
        .collect();
    let mut slowest = vec![0.0_f64; local.len()];
    world.all_reduce_into(&local[..], &mut slowest[..], SystemOperation::max());
    for (sample, &seconds) in samples.iter_mut().zip(&slowest) {
        sample.elapsed_local_seconds = sample.elapsed_seconds;
        sample.elapsed_seconds = seconds;
    }

    if world.rank() == 0 {
        let metadata = collect_metadata();
        if let Err(error) = write_results(cfg.out.as_ref(), &samples, &cfg, &settings, &metadata) {
            eprintln!("error: {error}");
            world.abort(1);
        }
        for sample in &samples {
            eprintln!(
                "stage={} scalar={} n={} tile={} band={:?} chunk={:?} coordinator={} threads={} ranks={} repeat={} elapsed_s={:.9} setup_s={:.9}",
                settings.stage.name(),
                settings.scalar.name(),
                settings.n,
                settings.tile_size,
                settings.band_width,
                settings.bulge_chunk,
                settings.coordinator.name(),
                settings.threads,
                settings.world_size,
                sample.repeat,
                sample.elapsed_seconds,
                sample.setup_seconds,
            );
        }
    }
}

fn write_results(
    path: Option<&PathBuf>,
    samples: &[Sample],
    cfg: &Config,
    settings: &Settings,
    metadata: &Metadata,
) -> std::io::Result<()> {
    let mut file = path.map(File::create).transpose()?;
    let stdout = std::io::stdout();
    let mut stdout_lock = stdout.lock();
    let mut writer: Box<dyn Write + '_> = match file.as_mut() {
        Some(file) => Box::new(BufWriter::new(file)),
        None => Box::new(&mut stdout_lock),
    };
    for sample in samples {
        write_record(&mut writer, "sample", sample, None, cfg, settings, metadata)?;
    }
    if !samples.is_empty() {
        let mut times: Vec<f64> = samples.iter().map(|s| s.elapsed_seconds).collect();
        let median_seconds = median_of(&mut times);
        let mut local_times: Vec<f64> = samples.iter().map(|s| s.elapsed_local_seconds).collect();
        let local_median = median_of(&mut local_times);
        let count = times.len();
        let summary = Sample {
            repeat: 0,
            elapsed_seconds: median_seconds,
            elapsed_local_seconds: local_median,
            setup_seconds: samples[0].setup_seconds,
            stats: samples[0].stats,
            info: samples[0].info,
            value: samples[0].value,
        };
        write_record(
            &mut writer,
            "summary",
            &summary,
            Some((median_seconds, times[0], times[count - 1], count)),
            cfg,
            settings,
            metadata,
        )?;
    }
    writer.flush()
}

fn median_of(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let count = times.len();
    if count % 2 == 1 {
        times[count / 2]
    } else {
        0.5 * (times[count / 2 - 1] + times[count / 2])
    }
}

//! Delay of a gang member's request to the coordinator.
//!
//! One gang takes every worker; member 0 asks the coordinator to start an
//! operation that completes at once, `--tasks` times, while the others wait at
//! the barrier. Takes the arguments of `empty_task`, so that
//! `benchmarks/empty-task/submit.py` can run it with another campaign file.
//!
//! ```text
//! cargo bench -p dlinalg-flow --bench gang_request -- \
//!     --mode parallel --threads 4 --tasks 100000 --warmup 1 --repeats 5
//! ```

use dlinalg_flow::{Fatal, Options, Pending, Stats, run};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use threadteam::{Exec, Pool};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Serial,
    Parallel,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Parallel => "parallel",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "serial" => Ok(Self::Serial),
            "parallel" => Ok(Self::Parallel),
            other => Err(format!(
                "invalid --mode '{other}': expected 'serial' or 'parallel'"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskKind {
    Normal,
    Expand,
    NestedExpand,
}

impl TaskKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Expand => "expand",
            Self::NestedExpand => "nested-expand",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "normal" => Ok(Self::Normal),
            "expand" => Ok(Self::Expand),
            "nested-expand" => Ok(Self::NestedExpand),
            other => Err(format!(
                "invalid --kind '{other}': expected 'normal', 'expand', or 'nested-expand'"
            )),
        }
    }
}

#[derive(Debug)]
struct Config {
    mode: Mode,
    kind: TaskKind,
    threads: usize,
    tasks: usize,
    warmup: usize,
    repeats: usize,
    seed: u32,
    live_limit: Option<NonZeroUsize>,
    csv_out: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::Serial,
            kind: TaskKind::Normal,
            threads: 1,
            tasks: 100_000,
            warmup: 1,
            repeats: 5,
            seed: 42,
            live_limit: None,
            csv_out: None,
        }
    }
}

fn usage() -> &'static str {
    "Usage: gang_request --mode parallel --threads <N> [OPTIONS]\n\
     \n\
     Options:\n\
       --mode parallel                       Required execution mode\n\
       --threads <N>                         Participant count (>=2)\n\
       --kind normal                         Only supported task kind (default: normal)\n\
       --tasks <K>                           Gang requests per repeat (default: 100000)\n\
       --warmup <W>                          Untimed warmup runs before repeats (default: 1)\n\
       --repeats <R>                         Timed repeats (default: 5)\n\
       --seed <S>                            Deterministic u32 seed (default: 42)\n\
       --live-limit <L>                      Optional Options::live_limit (default: none)\n\
       --csv-out <PATH>                      Write raw per-repeat CSV rows to PATH\n\
       -h, --help                            Print this message"
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args() -> Result<Option<Config>, String> {
    let mut cfg = Config::default();
    let mut threads_explicit = false;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(None);
            }
            // Cargo passes `--bench` when invoked via `cargo bench`.
            "--bench" => {}
            "--mode" => {
                let raw = next_value(&mut args, "--mode")?;
                cfg.mode = Mode::parse(&raw)?;
            }
            "--threads" => {
                let raw = next_value(&mut args, "--threads")?;
                cfg.threads = raw
                    .parse()
                    .map_err(|e| format!("invalid --threads '{raw}': {e}"))?;
                threads_explicit = true;
            }
            "--kind" => {
                let raw = next_value(&mut args, "--kind")?;
                cfg.kind = TaskKind::parse(&raw)?;
            }
            "--tasks" => {
                let raw = next_value(&mut args, "--tasks")?;
                cfg.tasks = raw
                    .parse()
                    .map_err(|e| format!("invalid --tasks '{raw}': {e}"))?;
            }
            "--warmup" => {
                let raw = next_value(&mut args, "--warmup")?;
                cfg.warmup = raw
                    .parse()
                    .map_err(|e| format!("invalid --warmup '{raw}': {e}"))?;
            }
            "--repeats" => {
                let raw = next_value(&mut args, "--repeats")?;
                cfg.repeats = raw
                    .parse()
                    .map_err(|e| format!("invalid --repeats '{raw}': {e}"))?;
            }
            "--seed" => {
                let raw = next_value(&mut args, "--seed")?;
                cfg.seed = raw
                    .parse()
                    .map_err(|e| format!("invalid --seed '{raw}': {e}"))?;
            }
            "--live-limit" => {
                let raw = next_value(&mut args, "--live-limit")?;
                if raw == "none" {
                    cfg.live_limit = None;
                } else {
                    let parsed: usize = raw
                        .parse()
                        .map_err(|e| format!("invalid --live-limit '{raw}': {e}"))?;
                    cfg.live_limit = Some(
                        NonZeroUsize::new(parsed)
                            .ok_or_else(|| "--live-limit must be >= 1 or 'none'".to_string())?,
                    );
                }
            }
            "--csv-out" => {
                let raw = next_value(&mut args, "--csv-out")?;
                cfg.csv_out = Some(PathBuf::from(raw));
            }
            other => return Err(format!("unknown argument '{other}'\n\n{}", usage())),
        }
    }

    if !threads_explicit && cfg.mode == Mode::Parallel {
        return Err("--threads >= 2 is required for --mode parallel".to_string());
    }
    match cfg.mode {
        Mode::Serial if cfg.threads != 1 => {
            return Err(format!(
                "--mode serial requires --threads 1 (got {})",
                cfg.threads
            ));
        }
        Mode::Parallel if cfg.threads < 2 => {
            return Err(format!(
                "--mode parallel requires --threads >= 2 (got {})",
                cfg.threads
            ));
        }
        _ => {}
    }
    if cfg.mode != Mode::Parallel || cfg.kind != TaskKind::Normal {
        return Err("only --mode parallel --kind normal is measured".to_string());
    }
    if cfg.tasks == 0 {
        return Err("--tasks must be >= 1".to_string());
    }
    if cfg.repeats == 0 {
        return Err("--repeats must be >= 1".to_string());
    }

    Ok(Some(cfg))
}

fn cpus_allowed_list() -> String {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return "unavailable".to_string();
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return rest.trim().to_string();
        }
    }
    "unavailable".to_string()
}

/// Completes on the first poll, so only the executor's own delay is measured.
struct Ready;

impl Pending for Ready {
    fn poll(&mut self) -> Result<bool, Fatal> {
        Ok(true)
    }
}

/// Mean nanoseconds per request of one gang that makes `cfg.tasks` requests in a
/// row: until the coordinator starts it, and until the member has the reply.
fn run_once(exec: &mut Exec<'_>, cfg: &Config) -> (f64, f64, Stats) {
    let requests = cfg.tasks;
    let to_start = AtomicU64::new(0);
    let round_trip = AtomicU64::new(0);
    let stats = run(exec, Options::default(), |f| {
        let chain = f.chain(());
        let member_chain = chain.clone();
        let (to_start, round_trip) = (&to_start, &round_trip);
        f.gang(
            &[chain.exclusive()],
            |_| usize::MAX,
            move |member| {
                for _ in 0..requests {
                    // As in a panel factorization: the others wait at the
                    // barrier while one member communicates.
                    if member.index() == 0 {
                        let asked = Instant::now();
                        let started = member
                            .comm(
                                &member_chain,
                                move |_| {
                                    to_start.fetch_add(
                                        asked.elapsed().as_nanos() as u64,
                                        Ordering::Relaxed,
                                    );
                                    Ok(Ready)
                                },
                                |_| (),
                            )
                            .is_ok();
                        assert!(started);
                        round_trip.fetch_add(asked.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    assert!(member.barrier().is_ok());
                }
            },
        );
    });
    assert_eq!(stats.gangs, 1, "unexpected completed gang count");
    assert_eq!(
        stats.participants, cfg.threads,
        "unexpected participant count"
    );
    assert!(!stats.team_refused, "threadteam refused team allocation");
    let per_request = |total: AtomicU64| total.into_inner() as f64 / requests as f64;
    (per_request(to_start), per_request(round_trip), stats)
}

fn median(sorted: &[f64]) -> f64 {
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn execute(cfg: &Config) -> Result<(), String> {
    let pool = match cfg.mode {
        Mode::Serial => None,
        Mode::Parallel => Some(
            Pool::builder()
                .threads(cfg.threads)
                .acquire_timeout(Duration::from_secs(2))
                .build()
                .map_err(|e| format!("failed to build threadteam pool: {e}"))?,
        ),
    };
    let mut exec = match &pool {
        None => Exec::serial(),
        Some(pool) => Exec::new(pool, cfg.threads)
            .map_err(|e| format!("failed to create threadteam Exec: {e}"))?,
    };

    let cpus_allowed = cpus_allowed_list();
    let live_limit_str = cfg
        .live_limit
        .map_or_else(|| "none".to_string(), |v| v.get().to_string());

    println!(
        "meta mode={} kind={} threads={} tasks={} warmup={} repeats={} seed={} live_limit={} cpus_allowed={}",
        cfg.mode.as_str(),
        cfg.kind.as_str(),
        cfg.threads,
        cfg.tasks,
        cfg.warmup,
        cfg.repeats,
        cfg.seed,
        live_limit_str,
        cpus_allowed
    );

    for _ in 0..cfg.warmup {
        let _ = run_once(&mut exec, cfg);
    }

    let mut csv_writer = match &cfg.csv_out {
        Some(path) => {
            let file = File::create(path)
                .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
            let mut writer = BufWriter::new(file);
            writeln!(
                writer,
                "threads,width,requests,repeat,start_ns,round_trip_ns,cpus_allowed"
            )
            .map_err(|e| format!("failed to write CSV header: {e}"))?;
            Some(writer)
        }
        None => None,
    };

    let mut samples_ns = Vec::with_capacity(cfg.repeats);
    let mut round_trips_ns = Vec::with_capacity(cfg.repeats);
    for repeat in 1..=cfg.repeats {
        let (start_ns, round_trip_ns, stats) = run_once(&mut exec, cfg);
        samples_ns.push(start_ns);
        round_trips_ns.push(round_trip_ns);

        println!(
            "sample repeat={repeat} threads={} width={} requests={} start_ns={start_ns:.3} round_trip_ns={round_trip_ns:.3}",
            cfg.threads,
            stats.participants - 1,
            cfg.tasks
        );

        if let Some(writer) = csv_writer.as_mut() {
            writeln!(
                writer,
                "{},{},{},{repeat},{start_ns:.6},{round_trip_ns:.6},\"{}\"",
                cfg.threads,
                stats.participants - 1,
                cfg.tasks,
                cpus_allowed
            )
            .map_err(|e| format!("failed to write CSV row: {e}"))?;
        }
    }

    if let Some(writer) = csv_writer.as_mut() {
        writer
            .flush()
            .map_err(|e| format!("failed to flush CSV output: {e}"))?;
    }

    samples_ns.sort_by(f64::total_cmp);
    round_trips_ns.sort_by(f64::total_cmp);
    for (metric, samples) in [("start", samples_ns), ("round_trip", round_trips_ns)] {
        println!(
            "summary metric={metric} threads={} requests={} median_ns={:.3} min_ns={:.3} max_ns={:.3}",
            cfg.threads,
            cfg.tasks,
            median(&samples),
            samples[0],
            samples[samples.len() - 1]
        );
    }

    Ok(())
}

fn main() {
    let cfg = match parse_args() {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return,
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(2);
        }
    };
    if let Err(err) = execute(&cfg) {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

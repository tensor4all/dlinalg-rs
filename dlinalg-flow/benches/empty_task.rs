//! Empty-task scheduling overhead benchmark for `dlinalg-flow`.
//!
//! Measures wall-clock nanoseconds per empty task for a single execution mode
//! after untimed warmups, using a deterministic LCG seed and fixed task count.
//!
//! Example:
//! ```text
//! cargo bench -p dlinalg-flow --bench empty_task -- \
//!     --mode serial --threads 1 --tasks 100000 --warmup 1 --repeats 5 --seed 42
//! ```

use dlinalg_flow::{Options, Priority, Stats, run};
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process;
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

    fn expected_expansions(self, tasks: usize) -> usize {
        match self {
            Self::Normal => 0,
            Self::Expand => tasks,
            Self::NestedExpand => 2 * tasks,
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
    "Usage: empty_task [OPTIONS]\n\
     \n\
     Options:\n\
       --mode <serial|parallel>              Execution mode (default: serial)\n\
       --threads <N>                         Participant count (1 for serial, >=2 for parallel)\n\
       --kind <normal|expand|nested-expand>  Empty task shape (default: normal)\n\
       --tasks <K>                           Empty tasks per repeat (default: 100000)\n\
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

fn run_once(exec: &mut Exec<'_>, cfg: &Config) -> (Duration, Stats) {
    let options = Options {
        serial: cfg.mode == Mode::Serial,
        live_limit: cfg.live_limit,
        ..Options::default()
    };
    let tasks = cfg.tasks;
    let kind = cfg.kind;
    let seed = cfg.seed;

    let start = Instant::now();
    let stats = run(exec, options, |f| {
        let mut state = seed;
        for _ in 0..tasks {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let token = state;
            let empty = move |_: &dlinalg_flow::Context<'_>| {
                black_box(token);
            };
            match kind {
                TaskKind::Normal => f.task(Priority::Normal, &[], empty),
                TaskKind::Expand => {
                    f.expand(&[], &[], move |f, _| f.task(Priority::Normal, &[], empty));
                }
                TaskKind::NestedExpand => {
                    f.expand(&[], &[], move |f, _| {
                        f.expand(&[], &[], move |f, _| f.task(Priority::Normal, &[], empty));
                    });
                }
            }
        }
    });
    let elapsed = start.elapsed();

    assert_eq!(stats.tasks, cfg.tasks, "unexpected completed task count");
    assert_eq!(
        stats.expansions,
        cfg.kind.expected_expansions(cfg.tasks),
        "unexpected expansion count"
    );
    assert_eq!(
        stats.participants, cfg.threads,
        "unexpected participant count"
    );
    assert!(!stats.team_refused, "threadteam refused team allocation");

    (elapsed, stats)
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
                "mode,kind,threads,tasks,seed,live_limit,repeat,elapsed_ns,ns_per_task,participants,completed_tasks,expansions,peak_outer,team_refused,cpus_allowed"
            )
            .map_err(|e| format!("failed to write CSV header: {e}"))?;
            Some(writer)
        }
        None => None,
    };

    let mut samples_ns = Vec::with_capacity(cfg.repeats);
    for repeat in 1..=cfg.repeats {
        let (elapsed, stats) = run_once(&mut exec, cfg);
        let elapsed_ns = elapsed.as_nanos();
        let ns_per_task = (elapsed.as_secs_f64() * 1e9) / cfg.tasks as f64;
        samples_ns.push(ns_per_task);

        println!(
            "sample repeat={repeat} mode={} kind={} threads={} tasks={} elapsed_ns={elapsed_ns} ns_per_task={ns_per_task:.3} participants={} peak_outer={}",
            cfg.mode.as_str(),
            cfg.kind.as_str(),
            cfg.threads,
            cfg.tasks,
            stats.participants,
            stats.peak_outer
        );

        if let Some(writer) = csv_writer.as_mut() {
            writeln!(
                writer,
                "{},{},{},{},{},{},{},{},{:.6},{},{},{},{},{},\"{}\"",
                cfg.mode.as_str(),
                cfg.kind.as_str(),
                cfg.threads,
                cfg.tasks,
                cfg.seed,
                live_limit_str,
                repeat,
                elapsed_ns,
                ns_per_task,
                stats.participants,
                stats.tasks,
                stats.expansions,
                stats.peak_outer,
                stats.team_refused,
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
    let min_ns = samples_ns[0];
    let med_ns = median(&samples_ns);
    let max_ns = samples_ns[samples_ns.len() - 1];

    println!(
        "summary mode={} kind={} threads={} tasks={} warmup={} repeats={} seed={} live_limit={} median_ns={med_ns:.3} min_ns={min_ns:.3} max_ns={max_ns:.3}",
        cfg.mode.as_str(),
        cfg.kind.as_str(),
        cfg.threads,
        cfg.tasks,
        cfg.warmup,
        cfg.repeats,
        cfg.seed,
        live_limit_str
    );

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

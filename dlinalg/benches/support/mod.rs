//! Shared implementation of the eigensolver benchmark program.
//!
//! It is included by the `eigensolver` bench target and by the small MPI test
//! `mpi_benchmark`. Every timed number is emitted with the settings, host
//! facts and library versions that produced it.

use std::{
    env,
    hint::black_box,
    io::Write,
    path::PathBuf,
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use dlinalg::{
    Axis, BulgeBlocks, CholeskyScalar, Distribution, EigenvectorScalar, MatrixMut, Real,
    TridiagScalar, band_to_tridiagonal, bt_band_to_tridiagonal, bt_reduction_to_band, cholesky,
    gen_to_std, hermitian_eigensolver, hermitian_generalized_eigensolver, mpi::Grid,
    reduction_to_band, solve_lower_adjoint, tridiagonal_eigen,
};
use dlinalg_flow::{Options, Stats};
use mpi::{topology::SimpleCommunicator, traits::*};
use num_complex::{Complex32, Complex64};
use threadteam::Exec;

#[path = "../../src/band_to_tridiag/kernels.rs"]
mod kernels;

use kernels::{Reflector, Work, step};

/// The scalar types the benchmark supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarKind {
    /// `f64`.
    F64,
    /// `f32`.
    F32,
    /// Complex `f64`.
    C64,
    /// Complex `f32`.
    C32,
}

impl ScalarKind {
    /// Parse a scalar name.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "f64" => Some(Self::F64),
            "f32" => Some(Self::F32),
            "c64" => Some(Self::C64),
            "c32" => Some(Self::C32),
            _ => None,
        }
    }

    /// Name recorded in the output.
    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::C64 => "c64",
            Self::C32 => "c32",
        }
    }
}

/// Coordinator mode recorded with every number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinator {
    /// The coordinator only submits, expands and drives MPI.
    Dedicated,
    /// The coordinator also runs normal tasks; it never joins a gang.
    ShortTasks,
}

impl Coordinator {
    /// Parse a coordinator mode.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "dedicated" => Some(Self::Dedicated),
            "short-tasks" | "short_tasks" => Some(Self::ShortTasks),
            _ => None,
        }
    }

    /// Name recorded in the output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Dedicated => "dedicated",
            Self::ShortTasks => "short-tasks",
        }
    }
}

/// Stage or full solver selected by `--stage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// `reduction_to_band`.
    ReductionToBand,
    /// `band_to_tridiagonal`.
    BandToTridiagonal,
    /// The one-thread-per-sweep variant of band to tridiagonal.
    ThreadPerSweep,
    /// `tridiagonal_eigen`.
    TridiagonalEigen,
    /// `bt_band_to_tridiagonal`.
    BtBandToTridiagonal,
    /// `bt_reduction_to_band`.
    BtReductionToBand,
    /// `cholesky`.
    Cholesky,
    /// `gen_to_std`.
    GenToStd,
    /// `solve_lower_adjoint`.
    SolveLowerAdjoint,
    /// Full standard eigensolver.
    HermitianEigensolver,
    /// Full generalized eigensolver.
    HermitianGeneralizedEigensolver,
}

impl Stage {
    /// All stages in documentation order.
    pub const ALL: [Self; 11] = [
        Self::ReductionToBand,
        Self::BandToTridiagonal,
        Self::ThreadPerSweep,
        Self::TridiagonalEigen,
        Self::BtBandToTridiagonal,
        Self::BtReductionToBand,
        Self::Cholesky,
        Self::GenToStd,
        Self::SolveLowerAdjoint,
        Self::HermitianEigensolver,
        Self::HermitianGeneralizedEigensolver,
    ];

    /// Parse a stage name.
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|stage| stage.name() == value)
    }

    /// Name recorded in the output and accepted by `--stage`.
    pub fn name(self) -> &'static str {
        match self {
            Self::ReductionToBand => "reduction_to_band",
            Self::BandToTridiagonal => "band_to_tridiagonal",
            Self::ThreadPerSweep => "thread_per_sweep",
            Self::TridiagonalEigen => "tridiagonal_eigen",
            Self::BtBandToTridiagonal => "bt_band_to_tridiagonal",
            Self::BtReductionToBand => "bt_reduction_to_band",
            Self::Cholesky => "cholesky",
            Self::GenToStd => "gen_to_std",
            Self::SolveLowerAdjoint => "solve_lower_adjoint",
            Self::HermitianEigensolver => "hermitian_eigensolver",
            Self::HermitianGeneralizedEigensolver => "hermitian_generalized_eigensolver",
        }
    }

    /// Whether the stage uses a band width.
    pub fn uses_band(self) -> bool {
        matches!(
            self,
            Self::ReductionToBand
                | Self::BandToTridiagonal
                | Self::ThreadPerSweep
                | Self::BtBandToTridiagonal
                | Self::BtReductionToBand
                | Self::HermitianEigensolver
                | Self::HermitianGeneralizedEigensolver
        )
    }

    /// Whether the stage uses `BulgeBlocks`.
    pub fn uses_bulge_blocks(self) -> bool {
        matches!(self, Self::BandToTridiagonal)
    }

    /// Whether the stage is a full solver whose band width is derived from the
    /// tile size.
    pub fn is_full_solver(self) -> bool {
        matches!(
            self,
            Self::HermitianEigensolver | Self::HermitianGeneralizedEigensolver
        )
    }
}

/// Parsed command-line configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Stage to measure.
    pub stage: Stage,
    /// Matrix order.
    pub n: usize,
    /// Tile size.
    pub tile: usize,
    /// Block size of the block-cyclic distribution; defaults to `tile`.
    pub block: Option<usize>,
    /// Band width; defaults depend on the stage.
    pub band: Option<usize>,
    /// Columns per task block of the bulge chasing; default is the library default.
    pub chunk: Option<usize>,
    /// Columns a rank owns in one piece in the bulge chasing; default is the library default.
    pub distributed: Option<usize>,
    /// Coordinator mode.
    pub coordinator: Coordinator,
    /// threadteam participant count per rank.
    pub threads: usize,
    /// Process grid `(rows, columns)`; default is derived from the world size.
    pub grid: Option<(usize, usize)>,
    /// Scalar type.
    pub scalar: ScalarKind,
    /// Timed repeats.
    pub repeats: usize,
    /// Untimed warmup repeats.
    pub warmup: usize,
    /// Ranks per node; default is detected from the environment.
    pub ranks_per_node: Option<usize>,
    /// JSON Lines output path; stdout when absent.
    pub out: Option<PathBuf>,
    /// Force inline serial execution.
    pub serial: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            stage: Stage::HermitianEigensolver,
            n: 256,
            tile: 64,
            block: None,
            band: None,
            chunk: None,
            distributed: None,
            coordinator: Coordinator::Dedicated,
            threads: 1,
            grid: None,
            scalar: ScalarKind::F64,
            repeats: 1,
            warmup: 0,
            ranks_per_node: None,
            out: None,
            serial: false,
        }
    }
}

/// Command-line help.
pub fn usage() -> String {
    let stages = Stage::ALL
        .iter()
        .map(|stage| stage.name())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Usage: eigensolver --stage <STAGE> [OPTIONS]\n\
         \n\
         Stages: {stages}\n\
         \n\
         Options:\n\
           --stage <STAGE>              Stage or full solver to measure\n\
           --n <N>                      Matrix order (default: 256)\n\
           --tile <N>                   Tile size (default: 64)\n\
           --block <N>                  Block-cyclic block size (default: tile)\n\
           --band <N>                   Band width (stage dependent default)\n\
           --chunk <N>                  Columns per bulge-chasing task block\n\
           --distributed <N>            Columns a rank owns per piece in bulge chasing\n\
           --coordinator <MODE>         dedicated | short-tasks (default: dedicated)\n\
           --threads <N>                Participants per rank (default: 1)\n\
           --grid <RxC>                 Process grid (default: from world size)\n\
           --scalar <TYPE>              f64 | f32 | c64 | c32 (default: f64)\n\
           --repeats <N>                Timed repeats (default: 1)\n\
           --warmup <N>                 Untimed warmup repeats (default: 0)\n\
           --ranks-per-node <N>         Ranks per node (default: detected)\n\
           --serial                     Run inline on the coordinator\n\
           --out <PATH>                 Write JSON Lines here (default: stdout)\n\
           -h, --help                   Print this message\n\
         \n\
         The program is collective and must be launched with mpiexec/mpirun."
    )
}

fn parse_usize(value: &str, flag: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|error| format!("invalid {flag} '{value}': {error}"))
}

/// Parse command-line arguments (without the program name).
pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--stage" => {
                let raw = value()?;
                cfg.stage = Stage::parse(&raw).ok_or_else(|| {
                    format!("invalid --stage '{raw}'; stages: {}", {
                        Stage::ALL
                            .iter()
                            .map(|stage| stage.name())
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                })?;
            }
            "--n" => cfg.n = parse_usize(&value()?, "--n")?,
            "--tile" => cfg.tile = parse_usize(&value()?, "--tile")?,
            "--block" => cfg.block = Some(parse_usize(&value()?, "--block")?),
            "--band" => cfg.band = Some(parse_usize(&value()?, "--band")?),
            "--chunk" => cfg.chunk = Some(parse_usize(&value()?, "--chunk")?),
            "--distributed" => {
                cfg.distributed = Some(parse_usize(&value()?, "--distributed")?);
            }
            "--coordinator" => {
                let raw = value()?;
                cfg.coordinator = Coordinator::parse(&raw).ok_or_else(|| {
                    format!("invalid --coordinator '{raw}': expected dedicated or short-tasks")
                })?;
            }
            "--threads" => cfg.threads = parse_usize(&value()?, "--threads")?,
            "--grid" => {
                let raw = value()?;
                let (rows, cols) = raw
                    .split_once('x')
                    .ok_or_else(|| format!("invalid --grid '{raw}': expected <rows>x<columns>"))?;
                cfg.grid = Some((
                    parse_usize(rows, "--grid rows")?,
                    parse_usize(cols, "--grid columns")?,
                ));
            }
            "--scalar" => {
                let raw = value()?;
                cfg.scalar = ScalarKind::parse(&raw).ok_or_else(|| {
                    format!("invalid --scalar '{raw}': expected f64, f32, c64 or c32")
                })?;
            }
            "--repeats" => cfg.repeats = parse_usize(&value()?, "--repeats")?,
            "--warmup" => cfg.warmup = parse_usize(&value()?, "--warmup")?,
            "--ranks-per-node" => {
                cfg.ranks_per_node = Some(parse_usize(&value()?, "--ranks-per-node")?);
            }
            "--out" => cfg.out = Some(PathBuf::from(value()?)),
            "--serial" => cfg.serial = true,
            other => return Err(format!("unknown argument '{other}'\n\n{}", usage())),
        }
    }
    Ok(cfg)
}

/// Resolved settings recorded with every number.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Stage name.
    pub stage: Stage,
    /// Matrix order.
    pub n: usize,
    /// Tile size.
    pub tile_size: usize,
    /// Block size of the distribution.
    pub block_size: usize,
    /// Effective band width, when the stage uses one.
    pub band_width: Option<usize>,
    /// Effective bulge-chasing task block width, when the stage uses one.
    pub bulge_chunk: Option<usize>,
    /// Effective bulge-chasing distribution block width, when the stage uses one.
    pub bulge_distributed: Option<usize>,
    /// Coordinator mode.
    pub coordinator: Coordinator,
    /// Participants per rank.
    pub threads: usize,
    /// World size in ranks.
    pub world_size: usize,
    /// Process grid rows.
    pub grid_rows: usize,
    /// Process grid columns.
    pub grid_cols: usize,
    /// Ranks per node.
    pub ranks_per_node: usize,
    /// Scalar type.
    pub scalar: ScalarKind,
    /// Inline serial mode.
    pub serial: bool,
    /// Whether the thread-per-sweep timing includes building its blocks.
    pub setup_includes_thread_per_sweep: bool,
}

/// `getBandSize` of `dlinalg::eigensolver`, which is private there.
fn full_solver_band_size(tile: usize) -> usize {
    const MIN_BAND: usize = 100;
    let mut divisor = tile / MIN_BAND;
    while divisor > 1 {
        if tile.is_multiple_of(divisor) {
            return tile / divisor;
        }
        divisor -= 1;
    }
    tile
}

fn default_chunk(band: usize) -> usize {
    (2 * band).max(256)
}

fn default_band(tile: usize) -> usize {
    if tile.is_multiple_of(4) {
        tile / 4
    } else {
        tile
    }
}

fn parse_leading_usize(value: &str) -> Option<usize> {
    let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
    (!digits.is_empty()).then(|| digits.parse().ok()).flatten()
}

/// Detect ranks per node from common MPI and Slurm environment variables.
pub fn detect_ranks_per_node(world_size: usize) -> usize {
    for name in [
        "SLURM_NTASKS_PER_NODE",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MPI_LOCALNRANKS",
        "PMIX_LOCAL_SIZE",
    ] {
        if let Ok(value) = env::var(name)
            && let Some(parsed) = parse_leading_usize(&value)
            && parsed > 0
        {
            return parsed;
        }
    }
    world_size
}

fn default_grid(world_size: usize) -> (usize, usize) {
    let rows = (1..=world_size)
        .rev()
        .find(|rows| world_size.is_multiple_of(*rows) && *rows * *rows <= world_size)
        .unwrap_or(1);
    (rows, world_size / rows)
}

/// Resolve defaults and validate a configuration.
pub fn resolve_settings(
    cfg: &Config,
    world_size: usize,
    detected_ranks_per_node: usize,
) -> Result<Settings, String> {
    if cfg.n == 0 {
        return Err("--n must be at least 1".to_string());
    }
    if cfg.tile == 0 {
        return Err("--tile must be at least 1".to_string());
    }
    if cfg.threads == 0 {
        return Err("--threads must be at least 1".to_string());
    }
    if cfg.repeats == 0 {
        return Err("--repeats must be at least 1".to_string());
    }
    let block = cfg.block.unwrap_or(cfg.tile);
    if block == 0 || !block.is_multiple_of(cfg.tile) {
        return Err(format!(
            "--block {block} must be a positive multiple of --tile {}",
            cfg.tile
        ));
    }
    let (grid_rows, grid_cols) = cfg.grid.unwrap_or_else(|| default_grid(world_size));
    if grid_rows == 0 || grid_cols == 0 || grid_rows.checked_mul(grid_cols) != Some(world_size) {
        return Err(format!(
            "--grid {grid_rows}x{grid_cols} must multiply to the world size {world_size}"
        ));
    }
    let ranks_per_node = cfg.ranks_per_node.unwrap_or(detected_ranks_per_node);
    if ranks_per_node == 0
        || ranks_per_node > world_size
        || !world_size.is_multiple_of(ranks_per_node)
    {
        return Err(format!(
            "--ranks-per-node {ranks_per_node} must divide the world size {world_size}"
        ));
    }

    if cfg.stage == Stage::ThreadPerSweep && world_size != 1 {
        return Err(
            "the thread_per_sweep variant is defined on one rank; launch with 1 rank".to_string(),
        );
    }

    let mut band_width = None;
    let mut bulge_chunk = None;
    let mut bulge_distributed = None;

    if cfg.stage.is_full_solver() {
        let band = full_solver_band_size(cfg.tile);
        if let Some(requested) = cfg.band
            && requested != band
        {
            return Err(format!(
                "stage {} derives band width {band} from tile size {}; --band {requested} does not match",
                cfg.stage.name(),
                cfg.tile
            ));
        }
        let chunk = default_chunk(band);
        if let Some(requested) = cfg.chunk
            && requested != chunk
        {
            return Err(format!(
                "stage {} uses the library's default bulge block {chunk}; --chunk {requested} does not match",
                cfg.stage.name()
            ));
        }
        let distributed = 8192;
        if let Some(requested) = cfg.distributed
            && requested != distributed
        {
            return Err(format!(
                "stage {} uses the library's default distributed block {distributed}; --distributed {requested} does not match",
                cfg.stage.name()
            ));
        }
        band_width = Some(band);
        bulge_chunk = Some(chunk);
        bulge_distributed = Some(distributed);
    } else if cfg.stage.uses_band() {
        let band = cfg.band.unwrap_or_else(|| default_band(cfg.tile));
        if band == 0 || !cfg.tile.is_multiple_of(band) {
            return Err(format!(
                "--band {band} must be a positive divisor of --tile {}",
                cfg.tile
            ));
        }
        band_width = Some(band);
        if cfg.stage.uses_bulge_blocks() {
            let chunk = cfg.chunk.unwrap_or_else(|| default_chunk(band));
            if chunk < band {
                return Err(format!(
                    "--chunk {chunk} must be at least the band width {band}"
                ));
            }
            let distributed = cfg.distributed.unwrap_or(8192);
            if distributed == 0 {
                return Err("--distributed must be at least 1".to_string());
            }
            bulge_chunk = Some(chunk);
            bulge_distributed = Some(distributed);
        } else if cfg.chunk.is_some() || cfg.distributed.is_some() {
            return Err(format!(
                "stage {} does not use --chunk or --distributed",
                cfg.stage.name()
            ));
        }
    } else if cfg.band.is_some() || cfg.chunk.is_some() || cfg.distributed.is_some() {
        return Err(format!(
            "stage {} does not use --band, --chunk or --distributed",
            cfg.stage.name()
        ));
    }

    Ok(Settings {
        stage: cfg.stage,
        n: cfg.n,
        tile_size: cfg.tile,
        block_size: block,
        band_width,
        bulge_chunk,
        bulge_distributed,
        coordinator: cfg.coordinator,
        threads: cfg.threads,
        world_size,
        grid_rows,
        grid_cols,
        ranks_per_node,
        scalar: cfg.scalar,
        serial: cfg.serial,
        setup_includes_thread_per_sweep: cfg.stage == Stage::ThreadPerSweep,
    })
}

/// Host, compiler, MPI and locked dependency facts recorded with every number.
#[derive(Clone, Debug)]
pub struct Metadata {
    /// Short hostname.
    pub hostname: String,
    /// Kernel release.
    pub kernel: String,
    /// CPU model name.
    pub cpu_model: String,
    /// Logical CPUs reported by `nproc --all`.
    pub nproc: usize,
    /// CPUs available to this process after affinity.
    pub available_cpus: usize,
    /// CPU affinity list of this process.
    pub cpus_allowed: String,
    /// Total memory line from `/proc/meminfo`.
    pub mem_total: String,
    /// CPU frequency governor.
    pub governor: String,
    /// CPU frequency driver.
    pub scaling_driver: String,
    /// Turbo boost state.
    pub boost: String,
    /// Maximum frequency.
    pub scaling_max_freq_khz: String,
    /// Current frequency.
    pub scaling_cur_freq_khz: String,
    /// SMT state.
    pub smt_active: String,
    /// `rustc --version` output captured at build time.
    pub rustc: String,
    /// `MPI_Get_library_version` output.
    pub mpi_library: String,
    /// MPI standard version.
    pub mpi_version: String,
    /// Locked package versions embedded at build time.
    pub packages: String,
    /// Git commit embedded at build time.
    pub git_commit: String,
    /// Whether the working tree was dirty at build time.
    pub git_dirty: bool,
    /// Whether debug assertions were compiled in.
    pub debug_assertions: bool,
}

fn read_trim(path: &str) -> String {
    std::fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unavailable".to_string())
}

fn boost_state() -> String {
    let boost = read_trim("/sys/devices/system/cpu/cpufreq/boost");
    if boost != "unavailable" {
        return boost;
    }
    // intel_pstate exposes the inverted flag: no_turbo 0 means boost enabled.
    match read_trim("/sys/devices/system/cpu/intel_pstate/no_turbo").as_str() {
        "0" => "1".to_string(),
        "1" => "0".to_string(),
        other => other.to_string(),
    }
}

fn command_line(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn cpu_model() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return "unavailable".to_string();
    };
    for line in text.lines() {
        if let Some((key, value)) = line.split_once(':')
            && key.trim() == "model name"
        {
            return value.trim().to_string();
        }
    }
    "unavailable".to_string()
}

fn mem_total() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return "unavailable".to_string();
    };
    text.lines()
        .next()
        .map(|line| line.trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}

fn cpus_allowed() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/self/status") else {
        return "unavailable".to_string();
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return rest.trim().to_string();
        }
    }
    "unavailable".to_string()
}

const LOCKFILE: &str = include_str!("../../../Cargo.lock");

fn package_versions() -> String {
    const WANTED: [&str; 6] = [
        "dlinalg",
        "dlinalg-flow",
        "colmat",
        "rsmpi-rt",
        "threadteam",
        "num-complex",
    ];
    let mut found = Vec::new();
    let mut name = String::new();
    let mut version = String::new();
    let mut source = String::new();
    let mut flush = |name: &str, version: &str, source: &str| {
        if WANTED.contains(&name) {
            let entry = if source.is_empty() {
                format!("{name} {version}")
            } else {
                format!("{name} {version} ({source})")
            };
            if !found.contains(&entry) {
                found.push(entry);
            }
        }
    };
    for line in LOCKFILE.lines() {
        if line == "[[package]]" {
            if !name.is_empty() {
                flush(&name, &version, &source);
            }
            name.clear();
            version.clear();
            source.clear();
        } else if let Some(rest) = line.strip_prefix("name = ") {
            name = rest.trim_matches('"').to_string();
        } else if let Some(rest) = line.strip_prefix("version = ") {
            version = rest.trim_matches('"').to_string();
        } else if let Some(rest) = line.strip_prefix("source = ") {
            source = rest.trim_matches('"').to_string();
        }
    }
    if !name.is_empty() {
        flush(&name, &version, &source);
    }
    found.join("; ")
}

/// Collect the host and library metadata once on rank 0 before timing.
pub fn collect_metadata() -> Metadata {
    let (mpi_major, mpi_minor) = mpi::environment::version();
    let mpi_library = mpi::environment::library_version()
        .map(|text| text.trim().trim_matches('\0').trim().replace('\n', " "))
        .unwrap_or_else(|_| "unavailable".to_string());
    let nproc = command_line("nproc", &["--all"])
        .parse::<usize>()
        .unwrap_or_else(|_| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(0)
        });
    Metadata {
        hostname: read_trim("/proc/sys/kernel/hostname"),
        kernel: read_trim("/proc/sys/kernel/osrelease"),
        cpu_model: cpu_model(),
        nproc,
        available_cpus: std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(0),
        cpus_allowed: cpus_allowed(),
        mem_total: mem_total(),
        governor: read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor"),
        scaling_driver: read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_driver"),
        boost: boost_state(),
        scaling_max_freq_khz: read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq"),
        scaling_cur_freq_khz: read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq"),
        smt_active: read_trim("/sys/devices/system/cpu/smt/active"),
        rustc: env!("DLINALG_BUILD_RUSTC").to_string(),
        mpi_library,
        mpi_version: format!("{mpi_major}.{mpi_minor}"),
        packages: package_versions(),
        git_commit: env!("DLINALG_BUILD_GIT_COMMIT").to_string(),
        git_dirty: env!("DLINALG_BUILD_GIT_DIRTY") == "true",
        debug_assertions: cfg!(debug_assertions),
    }
}

fn escape_json(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Minimal JSON object builder, so the program needs no serialization dependency.
pub struct JsonObject {
    buffer: String,
}

impl JsonObject {
    /// Start an object.
    pub fn new() -> Self {
        Self {
            buffer: String::from("{"),
        }
    }

    fn key(&mut self, key: &str) {
        if self.buffer.len() > 1 {
            self.buffer.push(',');
        }
        self.buffer.push('"');
        self.buffer.push_str(&escape_json(key));
        self.buffer.push_str("\":");
    }

    /// Add a string field.
    pub fn str(&mut self, key: &str, value: &str) {
        self.key(key);
        self.buffer.push('"');
        self.buffer.push_str(&escape_json(value));
        self.buffer.push('"');
    }

    /// Add a null field.
    pub fn null(&mut self, key: &str) {
        self.key(key);
        self.buffer.push_str("null");
    }

    /// Add an unsigned integer field.
    pub fn usize(&mut self, key: &str, value: usize) {
        self.key(key);
        self.buffer.push_str(&value.to_string());
    }

    /// Add an optional unsigned integer field.
    pub fn opt_usize(&mut self, key: &str, value: Option<usize>) {
        match value {
            Some(value) => self.usize(key, value),
            None => self.null(key),
        }
    }

    /// Add a boolean field.
    pub fn bool(&mut self, key: &str, value: bool) {
        self.key(key);
        self.buffer.push_str(if value { "true" } else { "false" });
    }

    /// Add a floating-point field; non-finite values become null.
    pub fn f64(&mut self, key: &str, value: f64) {
        if value.is_finite() {
            self.key(key);
            self.buffer.push_str(&format!("{value:.9}"));
        } else {
            self.null(key);
        }
    }

    /// Add an optional floating-point field.
    pub fn opt_f64(&mut self, key: &str, value: Option<f64>) {
        match value {
            Some(value) => self.f64(key, value),
            None => self.null(key),
        }
    }

    /// Close the object.
    pub fn finish(mut self) -> String {
        self.buffer.push('}');
        self.buffer
    }
}

impl Default for JsonObject {
    fn default() -> Self {
        Self::new()
    }
}

/// One timed repeat.
#[derive(Clone, Debug)]
pub struct Sample {
    /// One-based repeat number.
    pub repeat: usize,
    /// Slowest rank's wall time for the timed operation.
    pub elapsed_seconds: f64,
    /// Rank 0's wall time for the timed operation.
    pub elapsed_local_seconds: f64,
    /// Setup time before the warmup and timed repeats.
    pub setup_seconds: f64,
    /// Execution counts when the stage returns them.
    pub stats: Option<Stats>,
    /// Cholesky pivot info when the stage returns it.
    pub info: Option<usize>,
    /// A result checksum when the stage has a meaningful scalar one.
    pub value: Option<f64>,
}

/// Write one sample or summary record as a JSON line.
pub fn write_record(
    writer: &mut impl Write,
    kind: &str,
    sample: &Sample,
    summary: Option<(f64, f64, f64, usize)>,
    cfg: &Config,
    settings: &Settings,
    metadata: &Metadata,
) -> std::io::Result<()> {
    let mut json = JsonObject::new();
    json.str("record_kind", kind);
    json.str("stage", settings.stage.name());
    json.str("scalar", settings.scalar.name());
    json.usize("n", settings.n);
    json.usize("tile_size", settings.tile_size);
    json.usize("block_size", settings.block_size);
    json.opt_usize("band_width", settings.band_width);
    json.opt_usize("bulge_chunk", settings.bulge_chunk);
    json.opt_usize("bulge_distributed", settings.bulge_distributed);
    json.str("coordinator", settings.coordinator.name());
    json.bool("serial", settings.serial);
    json.usize("threads", settings.threads);
    json.usize("world_size", settings.world_size);
    json.usize("grid_rows", settings.grid_rows);
    json.usize("grid_cols", settings.grid_cols);
    json.usize("ranks_per_node", settings.ranks_per_node);
    json.usize("repeats", cfg.repeats);
    json.usize("warmup", cfg.warmup);
    json.bool(
        "setup_includes_thread_per_sweep",
        settings.setup_includes_thread_per_sweep,
    );
    if kind == "sample" {
        json.usize("repeat", sample.repeat);
    }
    json.f64("elapsed_seconds", sample.elapsed_seconds);
    json.f64("elapsed_rank0_seconds", sample.elapsed_local_seconds);
    json.f64("setup_seconds", sample.setup_seconds);
    if let Some((median, min, max, count)) = summary {
        json.f64("median_seconds", median);
        json.f64("min_seconds", min);
        json.f64("max_seconds", max);
        json.usize("sample_count", count);
    }
    if let Some(stats) = sample.stats {
        json.usize("stats_participants", stats.participants);
        json.bool("stats_team_refused", stats.team_refused);
        json.usize("stats_tasks", stats.tasks);
        json.usize("stats_expansions", stats.expansions);
        json.usize("stats_comms", stats.comms);
        json.usize("stats_gangs", stats.gangs);
        json.usize("stats_peak_outer", stats.peak_outer);
    }
    json.opt_usize("info", sample.info);
    json.opt_f64("value", sample.value);
    json.str("hostname", &metadata.hostname);
    json.str("kernel", &metadata.kernel);
    json.str("cpu_model", &metadata.cpu_model);
    json.usize("nproc", metadata.nproc);
    json.usize("available_cpus", metadata.available_cpus);
    json.str("cpus_allowed", &metadata.cpus_allowed);
    json.str("mem_total", &metadata.mem_total);
    json.str("governor", &metadata.governor);
    json.str("scaling_driver", &metadata.scaling_driver);
    json.str("boost", &metadata.boost);
    json.str("scaling_max_freq_khz", &metadata.scaling_max_freq_khz);
    json.str("scaling_cur_freq_khz", &metadata.scaling_cur_freq_khz);
    json.str("smt_active", &metadata.smt_active);
    json.str("rustc", &metadata.rustc);
    json.str("mpi_library", &metadata.mpi_library);
    json.str("mpi_version", &metadata.mpi_version);
    json.str("packages", &metadata.packages);
    json.str("git_commit", &metadata.git_commit);
    json.bool("git_dirty", metadata.git_dirty);
    json.bool("debug_assertions", metadata.debug_assertions);
    json.usize(
        "unix_time_s",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as usize)
            .unwrap_or(0),
    );
    writeln!(writer, "{}", json.finish())
}

type StageRun<'a> = Box<dyn FnMut(&mut Exec<'_>, Options) -> (Duration, RunOutcome) + 'a>;

/// Run the configured stage and return one sample per repeat.
pub fn measure_stage<T: BenchScalar>(
    cfg: &Config,
    settings: &Settings,
    grid: &Grid<'_>,
    exec: &mut Exec<'_>,
    options: Options,
) -> Result<Vec<Sample>, String> {
    let n = settings.n;
    let tile = settings.tile_size;
    let block = settings.block_size;
    let dist = Distribution {
        rows: Axis::new(
            n,
            block,
            tile,
            settings.grid_rows,
            grid.coords().0 as usize,
            0,
            0,
        ),
        cols: Axis::new(
            n,
            block,
            tile,
            settings.grid_cols,
            grid.coords().1 as usize,
            0,
            0,
        ),
    };
    let (local_rows, _) = dist.local_shape();
    let ld = local_rows.max(1);
    let setup_start = Instant::now();
    let mut run_once: StageRun<'_> = match settings.stage {
        Stage::ReductionToBand => {
            let band = settings.band_width.expect("band width");
            let template = local_data(dist, |i, j| hermitian_entry::<T>(i, j, 1));
            let mut work = vec![T::new(0.0, 0.0); template.len()];
            Box::new(move |exec, options| {
                work.copy_from_slice(&template);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix = MatrixMut::from_scalapack(dist, &mut work, ld);
                let result = reduction_to_band(exec, options, grid, &mut matrix, band);
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(result.stats),
                        info: None,
                        value: Some(result.taus.len() as f64),
                    },
                )
            })
        }
        Stage::BandToTridiagonal => {
            let band = settings.band_width.expect("band width");
            let chunk = settings.bulge_chunk.expect("bulge chunk");
            let distributed = settings.bulge_distributed.expect("bulge distributed");
            let mut data = local_data(dist, |i, j| band_entry::<T>(band, i, j, 1));
            let blocks = BulgeBlocks {
                chunk: Some(chunk),
                distributed: Some(distributed),
            };
            Box::new(move |exec, options| {
                let matrix = MatrixMut::from_scalapack(dist, &mut data, ld);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let result = band_to_tridiagonal(exec, options, grid, &matrix, band, blocks)
                    .expect("band_to_tridiagonal");
                let elapsed = start.elapsed();
                let value = result
                    .diagonal
                    .iter()
                    .map(|&x| T::float_value(x))
                    .sum::<f64>();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(result.stats),
                        info: None,
                        value: Some(value),
                    },
                )
            })
        }
        Stage::ThreadPerSweep => {
            let band = settings.band_width.expect("band width");
            let threads = if settings.serial { 1 } else { settings.threads };
            Box::new(move |_exec, _options| {
                let start = Instant::now();
                let diagonal = thread_per_sweep::<T>(n, band, threads);
                let elapsed = start.elapsed();
                let value = diagonal.iter().map(|&x| T::float_value(x)).sum::<f64>();
                (
                    elapsed,
                    RunOutcome {
                        stats: None,
                        info: None,
                        value: Some(value),
                    },
                )
            })
        }
        Stage::TridiagonalEigen => {
            let diagonal: Vec<T::Float> = (0..n)
                .map(|i| T::float(2.0 + 0.1 * random(i, i, 1)))
                .collect();
            let off_diagonal: Vec<T::Float> = (0..n.saturating_sub(1))
                .map(|i| T::float(0.1 + 0.05 * random(i + 1, i, 2)))
                .collect();
            let template = local_data(dist, |_, _| T::new(0.0, 0.0));
            let mut work = vec![T::new(0.0, 0.0); template.len()];
            Box::new(move |exec, options| {
                work.copy_from_slice(&template);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix_z = MatrixMut::from_scalapack(dist, &mut work, ld);
                let result =
                    tridiagonal_eigen(exec, options, grid, &diagonal, &off_diagonal, &mut matrix_z);
                let elapsed = start.elapsed();
                let value = result
                    .eigenvalues
                    .iter()
                    .map(|&x| T::float_value(x))
                    .sum::<f64>();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(result.stats),
                        info: None,
                        value: Some(value),
                    },
                )
            })
        }
        Stage::BtBandToTridiagonal => {
            let band = settings.band_width.expect("band width");
            let chunk = settings.bulge_chunk.unwrap_or_else(|| default_chunk(band));
            let distributed = settings.bulge_distributed.unwrap_or(8192);
            let mut band_data = local_data(dist, |i, j| band_entry::<T>(band, i, j, 1));
            let reflectors = {
                let matrix = MatrixMut::from_scalapack(dist, &mut band_data, ld);
                let blocks = BulgeBlocks {
                    chunk: Some(chunk),
                    distributed: Some(distributed),
                };
                band_to_tridiagonal(exec, options, grid, &matrix, band, blocks)
                    .expect("band_to_tridiagonal setup")
                    .reflectors
            };
            let template = local_data(dist, |i, j| T::new(random(i, j, 3), random(i, j, 4)));
            let mut work = vec![T::new(0.0, 0.0); template.len()];
            Box::new(move |exec, options| {
                work.copy_from_slice(&template);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix_e = MatrixMut::from_scalapack(dist, &mut work, ld);
                let stats =
                    bt_band_to_tridiagonal(exec, options, grid, band, &mut matrix_e, &reflectors);
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(stats),
                        info: None,
                        value: None,
                    },
                )
            })
        }
        Stage::BtReductionToBand => {
            let band = settings.band_width.expect("band width");
            let template_v = local_data(dist, |i, j| hermitian_entry::<T>(i, j, 1));
            let mut v_data = template_v.clone();
            let taus = {
                let mut matrix = MatrixMut::from_scalapack(dist, &mut v_data, ld);
                reduction_to_band(exec, options, grid, &mut matrix, band).taus
            };
            let template_c = local_data(dist, |i, j| T::new(random(i, j, 5), random(i, j, 6)));
            let mut c_work = vec![T::new(0.0, 0.0); template_c.len()];
            Box::new(move |exec, options| {
                c_work.copy_from_slice(&template_c);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix_c = MatrixMut::from_scalapack(dist, &mut c_work, ld);
                let matrix_v = MatrixMut::from_scalapack(dist, &mut v_data, ld);
                let stats = bt_reduction_to_band(
                    exec,
                    options,
                    grid,
                    band,
                    &mut matrix_c,
                    &matrix_v,
                    &taus,
                );
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(stats),
                        info: None,
                        value: None,
                    },
                )
            })
        }
        Stage::Cholesky => {
            let template = local_data(dist, |i, j| spd_entry::<T>(n, i, j, 1));
            let mut work = vec![T::new(0.0, 0.0); template.len()];
            Box::new(move |exec, options| {
                work.copy_from_slice(&template);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix = MatrixMut::from_scalapack(dist, &mut work, ld);
                let report = cholesky(exec, options, grid, &mut matrix);
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(report.stats),
                        info: Some(report.info),
                        value: None,
                    },
                )
            })
        }
        Stage::GenToStd => {
            let template_a = local_data(dist, |i, j| hermitian_entry::<T>(i, j, 1));
            let template_b = local_data(dist, |i, j| spd_entry::<T>(n, i, j, 1));
            let mut l_data = template_b;
            {
                let mut matrix_l = MatrixMut::from_scalapack(dist, &mut l_data, ld);
                let report = cholesky(exec, options, grid, &mut matrix_l);
                assert_eq!(report.info, 0, "setup Cholesky failed");
            }
            let mut a_work = vec![T::new(0.0, 0.0); template_a.len()];
            Box::new(move |exec, options| {
                a_work.copy_from_slice(&template_a);
                let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a_work, ld);
                let mut l_matrix = MatrixMut::from_scalapack(dist, &mut l_data, ld);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let stats = gen_to_std(exec, options, grid, &mut matrix_a, &mut l_matrix);
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(stats),
                        info: None,
                        value: None,
                    },
                )
            })
        }
        Stage::SolveLowerAdjoint => {
            let template_b = local_data(dist, |i, j| spd_entry::<T>(n, i, j, 1));
            let mut l_data = template_b;
            {
                let mut matrix_l = MatrixMut::from_scalapack(dist, &mut l_data, ld);
                let report = cholesky(exec, options, grid, &mut matrix_l);
                assert_eq!(report.info, 0, "setup Cholesky failed");
            }
            let template_z = local_data(dist, |i, j| T::new(random(i, j, 7), random(i, j, 8)));
            let mut z_work = vec![T::new(0.0, 0.0); template_z.len()];
            Box::new(move |exec, options| {
                z_work.copy_from_slice(&template_z);
                let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z_work, ld);
                let mut l_matrix = MatrixMut::from_scalapack(dist, &mut l_data, ld);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let stats = solve_lower_adjoint(exec, options, grid, &mut l_matrix, &mut matrix_z);
                let elapsed = start.elapsed();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(stats),
                        info: None,
                        value: None,
                    },
                )
            })
        }
        Stage::HermitianEigensolver => {
            let template_a = local_data(dist, |i, j| hermitian_entry::<T>(i, j, 1));
            let template_z = local_data(dist, |_, _| T::new(0.0, 0.0));
            let mut a_work = vec![T::new(0.0, 0.0); template_a.len()];
            let mut z_work = vec![T::new(0.0, 0.0); template_z.len()];
            Box::new(move |exec, options| {
                a_work.copy_from_slice(&template_a);
                z_work.copy_from_slice(&template_z);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a_work, ld);
                let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z_work, ld);
                let result =
                    hermitian_eigensolver(exec, options, grid, &mut matrix_a, &mut matrix_z, 0..n)
                        .expect("hermitian_eigensolver");
                let elapsed = start.elapsed();
                let value = result
                    .eigenvalues
                    .iter()
                    .map(|&x| T::float_value(x))
                    .sum::<f64>();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(result.stats),
                        info: None,
                        value: Some(value),
                    },
                )
            })
        }
        Stage::HermitianGeneralizedEigensolver => {
            let template_a = local_data(dist, |i, j| hermitian_entry::<T>(i, j, 1));
            let template_b = local_data(dist, |i, j| spd_entry::<T>(n, i, j, 1));
            let template_z = local_data(dist, |_, _| T::new(0.0, 0.0));
            let mut a_work = vec![T::new(0.0, 0.0); template_a.len()];
            let mut b_work = vec![T::new(0.0, 0.0); template_b.len()];
            let mut z_work = vec![T::new(0.0, 0.0); template_z.len()];
            Box::new(move |exec, options| {
                a_work.copy_from_slice(&template_a);
                b_work.copy_from_slice(&template_b);
                z_work.copy_from_slice(&template_z);
                SimpleCommunicator::world().barrier();
                let start = Instant::now();
                let mut matrix_a = MatrixMut::from_scalapack(dist, &mut a_work, ld);
                let mut matrix_b = MatrixMut::from_scalapack(dist, &mut b_work, ld);
                let mut matrix_z = MatrixMut::from_scalapack(dist, &mut z_work, ld);
                let result = hermitian_generalized_eigensolver(
                    exec,
                    options,
                    grid,
                    &mut matrix_a,
                    &mut matrix_b,
                    &mut matrix_z,
                    0..n,
                )
                .expect("hermitian_generalized_eigensolver");
                let elapsed = start.elapsed();
                let value = result
                    .eigenvalues
                    .iter()
                    .map(|&x| T::float_value(x))
                    .sum::<f64>();
                (
                    elapsed,
                    RunOutcome {
                        stats: Some(result.stats),
                        info: None,
                        value: Some(value),
                    },
                )
            })
        }
    };
    let setup_seconds = setup_start.elapsed().as_secs_f64();

    for _ in 0..cfg.warmup {
        let (_, outcome) = run_once(exec, options);
        black_box(outcome);
    }
    let mut samples = Vec::with_capacity(cfg.repeats);
    for repeat in 1..=cfg.repeats {
        let (elapsed, outcome) = run_once(exec, options);
        black_box(outcome);
        let seconds = elapsed.as_secs_f64();
        samples.push(Sample {
            repeat,
            elapsed_seconds: seconds,
            elapsed_local_seconds: seconds,
            setup_seconds,
            stats: outcome.stats,
            info: outcome.info,
            value: outcome.value,
        });
    }
    Ok(samples)
}

#[derive(Clone, Copy, Debug, Default)]
struct RunOutcome {
    stats: Option<Stats>,
    info: Option<usize>,
    value: Option<f64>,
}

/// Scalar operations needed by the benchmark setup and checksums.
pub trait BenchScalar:
    EigenvectorScalar + CholeskyScalar + Default + Send + Sync + std::fmt::Debug + 'static
{
    /// Construct from real and imaginary parts.
    fn new(re: f64, im: f64) -> Self;
    /// Convert a real number to the scalar's real type.
    fn float(value: f64) -> Self::Float;
    /// Convert a real scalar value back to `f64`.
    fn float_value(value: Self::Float) -> f64;
}

macro_rules! bench_scalar {
    ($t:ty, $r:ty, $new:expr, $value:expr) => {
        impl BenchScalar for $t {
            fn new(re: f64, im: f64) -> Self {
                let new: fn($r, $r) -> $t = $new;
                new(re as $r, im as $r)
            }
            fn float(value: f64) -> Self::Float {
                value as $r
            }
            fn float_value(value: Self::Float) -> f64 {
                let f: fn($r) -> f64 = $value;
                f(value)
            }
        }
    };
}
bench_scalar!(f64, f64, |re, _| re, |x| x);
bench_scalar!(f32, f32, |re, _| re, |x| f64::from(x));
bench_scalar!(Complex64, f64, Complex64::new, |x| x);
bench_scalar!(Complex32, f32, Complex32::new, |x| f64::from(x));

/// Deterministic value in `[-0.5, 0.5)`.
fn random(i: usize, j: usize, salt: u64) -> f64 {
    let mut x = (i as u64) << 32 ^ j as u64 ^ salt << 48 ^ 0x9e37_79b9_7f4a_7c15;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

fn hermitian_entry<T: BenchScalar>(i: usize, j: usize, salt: u64) -> T {
    let (row, col) = (i.max(j), i.min(j));
    let re = random(row, col, salt);
    let im = if row == col {
        0.0
    } else {
        random(row, col, salt + 1)
    };
    if i >= j {
        T::new(re, im)
    } else {
        T::new(re, -im)
    }
}

fn spd_entry<T: BenchScalar>(n: usize, i: usize, j: usize, salt: u64) -> T {
    let (row, col) = (i.max(j), i.min(j));
    if row == col {
        T::new(n as f64 + 1.0 + random(row, col, salt), 0.0)
    } else {
        let re = random(row, col, salt);
        let im = random(row, col, salt + 1);
        if i > j {
            T::new(re, im)
        } else {
            T::new(re, -im)
        }
    }
}

fn band_entry<T: BenchScalar>(band: usize, i: usize, j: usize, salt: u64) -> T {
    if i.abs_diff(j) <= band {
        hermitian_entry::<T>(i, j, salt)
    } else {
        T::new(0.0, 0.0)
    }
}

fn local_data<T: BenchScalar>(dist: Distribution, entry: impl Fn(usize, usize) -> T) -> Vec<T> {
    let (rows, cols) = dist.local_shape();
    let ld = rows.max(1);
    let mut data = vec![T::new(0.0, 0.0); ld * cols];
    for lj in 0..cols {
        let j = dist.cols.global_element(lj).expect("local column");
        for li in 0..rows {
            let i = dist.rows.global_element(li).expect("local row");
            data[li + lj * ld] = entry(i, j);
        }
    }
    data
}

fn steps_of(n: usize, band: usize, sweep: usize) -> usize {
    if band == 1 || sweep + 2 == n {
        1
    } else {
        (n - sweep - 2).div_ceil(band)
    }
}

/// One thread per sweep at a time, waiting on the progress of the sweep before
/// it, as DLA-Future does. The band is shared under one lock per block of
/// `band` columns, which a step takes in order. Returns the diagonal.
///
/// Building the blocks is part of this function and therefore included in its
/// timing.
pub fn thread_per_sweep<T: BenchScalar>(n: usize, band: usize, threads: usize) -> Vec<T::Float> {
    let width = 2 * band;
    let num_blocks = n.div_ceil(band);
    let blocks: Vec<Mutex<Vec<T>>> = (0..num_blocks)
        .map(|block| {
            let start = block * band;
            let len = band.min(n - start);
            let mut data = vec![T::new(0.0, 0.0); len * width];
            for (j, column) in (start..).zip(data.chunks_exact_mut(width)) {
                for (i, x) in (j..n.min(j + band + 1)).zip(column) {
                    *x = band_entry::<T>(band, i, j, 1);
                }
            }
            Mutex::new(data)
        })
        .collect();
    let sweeps = n.saturating_sub(if T::COMPLEX { 1 } else { 2 });
    let done: Vec<AtomicUsize> = (0..sweeps).map(|_| AtomicUsize::new(0)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut reflector = Reflector::<T>::new(band);
                let mut work = Work::new(band);
                let mut scratch = Vec::new();
                loop {
                    let sweep = next.fetch_add(1, Ordering::Relaxed);
                    if sweep >= sweeps {
                        break;
                    }
                    let wait = |steps: usize| {
                        if sweep == 0 {
                            return;
                        }
                        let steps = steps.min(steps_of(n, band, sweep - 1));
                        let mut spins = 0u32;
                        while done[sweep - 1].load(Ordering::Acquire) < steps {
                            spins += 1;
                            if spins < 1000 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                    };
                    wait(1);
                    {
                        let mut block = blocks[sweep / band].lock().unwrap();
                        let at = sweep % band * width;
                        reflector.start(&mut block[at..at + width], band.min(n - sweep - 1));
                    }
                    for k in 0..steps_of(n, band, sweep) {
                        wait(k + 2);
                        let j = sweep + 1 + k * band;
                        let len = band.min(n - j);
                        let below = band.min(n.saturating_sub(band + j));
                        let block = j / band;
                        let at = (j - block * band) * width;
                        let mut first = blocks[block].lock().unwrap();
                        // A copy is cheaper here than split kernels, since
                        // almost every step lies across two of these blocks.
                        if at + len * width <= first.len() {
                            let window = &mut first[at..at + len * width];
                            let tail = &mut [];
                            step(
                                window,
                                tail,
                                len,
                                band,
                                len,
                                below,
                                &mut reflector,
                                &mut work,
                            );
                        } else {
                            let mut second = blocks[block + 1].lock().unwrap();
                            let split = first.len() - at;
                            scratch.clear();
                            scratch.extend_from_slice(&first[at..]);
                            scratch.extend_from_slice(&second[..len * width - split]);
                            let tail = &mut [];
                            step(
                                &mut scratch,
                                tail,
                                len,
                                band,
                                len,
                                below,
                                &mut reflector,
                                &mut work,
                            );
                            first[at..].copy_from_slice(&scratch[..split]);
                            second[..len * width - split].copy_from_slice(&scratch[split..]);
                        }
                        drop(first);
                        done[sweep].store(k + 1, Ordering::Release);
                    }
                }
            });
        }
    });
    blocks
        .iter()
        .flat_map(|block| {
            let data = block.lock().unwrap();
            data.chunks_exact(width)
                .map(|c| c[0].real_part())
                .collect::<Vec<_>>()
        })
        .collect()
}

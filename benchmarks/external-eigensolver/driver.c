#define _POSIX_C_SOURCE 200809L

/*
 * External comparison driver: solves the same standard or generalized
 * Hermitian eigenproblem as dlinalg's benchmark program with ScaLAPACK.
 *
 * It is built by build.sh against an external, pinned ScaLAPACK/LAPACK build.
 * The normal workspace build never compiles or links this file.
 */
#include "generator.h"

#if !defined(EXTERNAL_SCALAPACK_VERSION) && defined(__has_include)
#  if __has_include("build-info.h")
#    include "build-info.h"
#  endif
#endif

#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef EXTERNAL_SCALAPACK_VERSION
#define EXTERNAL_SCALAPACK_VERSION "unknown"
#endif
#ifndef EXTERNAL_SCALAPACK_LIBRARY
#define EXTERNAL_SCALAPACK_LIBRARY "unknown"
#endif
#ifndef EXTERNAL_LAPACK_VERSION
#define EXTERNAL_LAPACK_VERSION "unknown"
#endif
#ifndef EXTERNAL_BLAS_VERSION
#define EXTERNAL_BLAS_VERSION "unknown"
#endif
#ifndef EXTERNAL_COMPILER
#define EXTERNAL_COMPILER "unknown"
#endif
#ifndef EXTERNAL_PACKAGES
#define EXTERNAL_PACKAGES "unknown"
#endif
#ifndef EXTERNAL_GIT_COMMIT
#define EXTERNAL_GIT_COMMIT "unknown"
#endif
#ifndef EXTERNAL_GIT_DIRTY
#define EXTERNAL_GIT_DIRTY "unknown"
#endif

/* C-callable entry points implemented in scalapack_wrapper.f90. */
extern void scalapack_grid_init(int nprow, int npcol, int *myrow, int *mycol);
extern void scalapack_local_shape(int n, int block, int *local_rows, int *local_cols);
extern void scalapack_setup(int scalar, int generalized, int n, int block, int ld,
                            void *a, void *b, void *z, void *w, int *info);
extern void scalapack_solve_f64(void *a, void *b, void *z, void *w, int *info);
extern void scalapack_solve_f32(void *a, void *b, void *z, void *w, int *info);
extern void scalapack_solve_c64(void *a, void *b, void *z, void *w, int *info);
extern void scalapack_solve_c32(void *a, void *b, void *z, void *w, int *info);
extern void scalapack_grid_exit(void);

typedef struct {
    double re;
    double im;
} c64_t;

typedef struct {
    float re;
    float im;
} c32_t;

typedef struct {
    const char *name;
    int code; /* 0 f64, 1 f32, 2 c64, 3 c32 */
    size_t elem_size;
    int eval_is_double;
    void (*fill)(void *dst, int spd, int n, int ld, int lrows, int lcols,
                 int block, int myrow, int mycol, int nprow, int npcol, uint64_t salt);
    void (*solve)(void *a, void *b, void *z, void *w, int *info);
    double (*sum)(const void *w, int n);
} ScalarOps;

#define DEFINE_FILL_REAL(NAME, TYPE)                                                     \
    static void NAME(void *dst, int spd, int n, int ld, int lrows, int lcols,            \
                     int block, int myrow, int mycol, int nprow, int npcol,              \
                     uint64_t salt) {                                                    \
        TYPE *data = (TYPE *)dst;                                                        \
        for (int lj = 0; lj < lcols; ++lj) {                                             \
            int j = dl_local_to_global(lj, block, mycol, npcol);                         \
            for (int li = 0; li < lrows; ++li) {                                         \
                int i = dl_local_to_global(li, block, myrow, nprow);                     \
                double re, im;                                                           \
                if (spd) {                                                               \
                    dl_spd_entry(n, i, j, salt, &re, &im);                               \
                } else {                                                                 \
                    dl_hermitian_entry(i, j, salt, &re, &im);                            \
                }                                                                        \
                data[(size_t)li + (size_t)lj * (size_t)ld] = (TYPE)re;                   \
            }                                                                            \
        }                                                                                \
    }

#define DEFINE_FILL_COMPLEX(NAME, TYPE, COMP)                                            \
    static void NAME(void *dst, int spd, int n, int ld, int lrows, int lcols,            \
                     int block, int myrow, int mycol, int nprow, int npcol,              \
                     uint64_t salt) {                                                    \
        TYPE *data = (TYPE *)dst;                                                        \
        for (int lj = 0; lj < lcols; ++lj) {                                             \
            int j = dl_local_to_global(lj, block, mycol, npcol);                         \
            for (int li = 0; li < lrows; ++li) {                                         \
                int i = dl_local_to_global(li, block, myrow, nprow);                     \
                double re, im;                                                           \
                if (spd) {                                                               \
                    dl_spd_entry(n, i, j, salt, &re, &im);                               \
                } else {                                                                 \
                    dl_hermitian_entry(i, j, salt, &re, &im);                            \
                }                                                                        \
                size_t idx = (size_t)li + (size_t)lj * (size_t)ld;                       \
                data[idx].re = (COMP)re;                                                 \
                data[idx].im = (COMP)im;                                                 \
            }                                                                            \
        }                                                                                \
    }

DEFINE_FILL_REAL(fill_f64, double)
DEFINE_FILL_REAL(fill_f32, float)
DEFINE_FILL_COMPLEX(fill_c64, c64_t, double)
DEFINE_FILL_COMPLEX(fill_c32, c32_t, float)

static double sum_double(const void *w, int n) {
    const double *values = (const double *)w;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += values[i];
    }
    return sum;
}

static double sum_float(const void *w, int n) {
    const float *values = (const float *)w;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double)values[i];
    }
    return sum;
}

static const ScalarOps OPS_F64 = {
    "f64", 0, sizeof(double), 1, fill_f64, scalapack_solve_f64, sum_double};
static const ScalarOps OPS_F32 = {
    "f32", 1, sizeof(float), 0, fill_f32, scalapack_solve_f32, sum_float};
static const ScalarOps OPS_C64 = {
    "c64", 2, sizeof(c64_t), 1, fill_c64, scalapack_solve_c64, sum_double};
static const ScalarOps OPS_C32 = {
    "c32", 3, sizeof(c32_t), 0, fill_c32, scalapack_solve_c32, sum_float};

typedef struct {
    int generalized;
    int n;
    int tile;
    int block;
    int grid_rows;
    int grid_cols;
    int has_grid;
    int threads;
    int repeats;
    int warmup;
    int ranks_per_node;
    int has_ranks_per_node;
    const ScalarOps *ops;
    const char *out;
} Config;

static void usage(void) {
    printf(
        "Usage: driver --stage <hermitian_eigensolver|hermitian_generalized_eigensolver>\n"
        "              [--backend scalapack] [OPTIONS]\n"
        "\n"
        "Options:\n"
        "  --stage <STAGE>        Standard or generalized eigensolver\n"
        "  --backend <NAME>       External solver backend (only scalapack)\n"
        "  --n <N>                Matrix order (default: 256)\n"
        "  --tile <N>             Tile size (default: 64)\n"
        "  --block <N>            Block-cyclic block size (default: tile)\n"
        "  --grid <RxC>           Process grid (default: from world size)\n"
        "  --scalar <TYPE>        f64 | f32 | c64 | c32 (default: f64)\n"
        "  --threads <N>          BLAS threads per rank recorded with the run (default: 1)\n"
        "  --repeats <N>          Timed repeats (default: 1)\n"
        "  --warmup <N>           Untimed warmup repeats (default: 0)\n"
        "  --ranks-per-node <N>   Ranks per node (default: detected)\n"
        "  --out <PATH>           Write JSON Lines here (default: stdout)\n"
        "  -h, --help             Print this message\n"
        "\n"
        "The program is collective and must be launched with mpiexec/mpirun.\n"
        "Set OMP_NUM_THREADS/OPENBLAS_NUM_THREADS to --threads for BLAS threading.\n");
}

static int parse_int(const char *value, const char *flag, int *out) {
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed <= 0 || parsed > 1000000000L) {
        fprintf(stderr, "error: invalid %s '%s'\n", flag, value);
        return 0;
    }
    *out = (int)parsed;
    return 1;
}

static int parse_args(int argc, char **argv, Config *cfg) {
    cfg->generalized = 0;
    cfg->n = 256;
    cfg->tile = 64;
    cfg->block = 0;
    cfg->has_grid = 0;
    cfg->grid_rows = 0;
    cfg->grid_cols = 0;
    cfg->threads = 1;
    cfg->repeats = 1;
    cfg->warmup = 0;
    cfg->has_ranks_per_node = 0;
    cfg->ranks_per_node = 0;
    cfg->ops = &OPS_F64;
    cfg->out = NULL;
    int have_stage = 0;

    for (int i = 1; i < argc; ++i) {
        const char *flag = argv[i];
        if (strcmp(flag, "-h") == 0 || strcmp(flag, "--help") == 0) {
            usage();
            exit(0);
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "error: missing value for %s\n", flag);
            return 0;
        }
        const char *value = argv[++i];
        if (strcmp(flag, "--stage") == 0) {
            if (strcmp(value, "hermitian_eigensolver") == 0) {
                cfg->generalized = 0;
            } else if (strcmp(value, "hermitian_generalized_eigensolver") == 0) {
                cfg->generalized = 1;
            } else {
                fprintf(stderr, "error: external driver supports only "
                                "hermitian_eigensolver and "
                                "hermitian_generalized_eigensolver, got '%s'\n",
                        value);
                return 0;
            }
            have_stage = 1;
        } else if (strcmp(flag, "--backend") == 0) {
            if (strcmp(value, "scalapack") != 0) {
                fprintf(stderr, "error: unsupported --backend '%s' (only scalapack)\n",
                        value);
                return 0;
            }
        } else if (strcmp(flag, "--n") == 0) {
            if (!parse_int(value, flag, &cfg->n)) return 0;
        } else if (strcmp(flag, "--tile") == 0) {
            if (!parse_int(value, flag, &cfg->tile)) return 0;
        } else if (strcmp(flag, "--block") == 0) {
            if (!parse_int(value, flag, &cfg->block)) return 0;
        } else if (strcmp(flag, "--grid") == 0) {
            int rows, cols;
            char tail;
            if (sscanf(value, "%dx%d%c", &rows, &cols, &tail) != 2 || rows <= 0 || cols <= 0) {
                fprintf(stderr, "error: invalid --grid '%s': expected <rows>x<columns>\n",
                        value);
                return 0;
            }
            cfg->has_grid = 1;
            cfg->grid_rows = rows;
            cfg->grid_cols = cols;
        } else if (strcmp(flag, "--scalar") == 0) {
            if (strcmp(value, "f64") == 0) {
                cfg->ops = &OPS_F64;
            } else if (strcmp(value, "f32") == 0) {
                cfg->ops = &OPS_F32;
            } else if (strcmp(value, "c64") == 0) {
                cfg->ops = &OPS_C64;
            } else if (strcmp(value, "c32") == 0) {
                cfg->ops = &OPS_C32;
            } else {
                fprintf(stderr, "error: invalid --scalar '%s': expected f64, f32, c64 or c32\n",
                        value);
                return 0;
            }
        } else if (strcmp(flag, "--threads") == 0) {
            if (!parse_int(value, flag, &cfg->threads)) return 0;
        } else if (strcmp(flag, "--repeats") == 0) {
            if (!parse_int(value, flag, &cfg->repeats)) return 0;
        } else if (strcmp(flag, "--warmup") == 0) {
            char *end = NULL;
            long parsed = strtol(value, &end, 10);
            if (end == value || *end != '\0' || parsed < 0 || parsed > 1000000000L) {
                fprintf(stderr, "error: invalid --warmup '%s'\n", value);
                return 0;
            }
            cfg->warmup = (int)parsed;
        } else if (strcmp(flag, "--ranks-per-node") == 0) {
            if (!parse_int(value, flag, &cfg->ranks_per_node)) return 0;
            cfg->has_ranks_per_node = 1;
        } else if (strcmp(flag, "--out") == 0) {
            cfg->out = value;
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", flag);
            return 0;
        }
    }
    if (!have_stage) {
        fprintf(stderr, "error: --stage is required\n");
        return 0;
    }
    if (cfg->block == 0) {
        cfg->block = cfg->tile;
    }
    if (cfg->block % cfg->tile != 0) {
        fprintf(stderr, "error: --block %d must be a positive multiple of --tile %d\n",
                cfg->block, cfg->tile);
        return 0;
    }
    return 1;
}

static int parse_leading_int(const char *value) {
    if (value == NULL) return 0;
    while (*value == ' ' || *value == '\t') value++;
    if (*value < '0' || *value > '9') return 0;
    long parsed = strtol(value, NULL, 10);
    return parsed > 0 && parsed <= 1000000000L ? (int)parsed : 0;
}

static int detect_ranks_per_node(int world_size) {
    const char *names[] = {
        "SLURM_NTASKS_PER_NODE",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MPI_LOCALNRANKS",
        "PMIX_LOCAL_SIZE",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        int parsed = parse_leading_int(getenv(names[i]));
        if (parsed > 0) return parsed;
    }
    return world_size;
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------- metadata ---------- */

static void read_trim(const char *path, char *buf, size_t size) {
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        snprintf(buf, size, "unavailable");
        return;
    }
    if (fgets(buf, (int)size, file) == NULL) {
        fclose(file);
        snprintf(buf, size, "unavailable");
        return;
    }
    fclose(file);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' ||
                       buf[len - 1] == ' ' || buf[len - 1] == '\t')) {
        buf[--len] = '\0';
    }
    if (len == 0) snprintf(buf, size, "unavailable");
}

static void command_line(const char *command, char *buf, size_t size) {
    FILE *pipe = popen(command, "r");
    if (pipe == NULL) {
        snprintf(buf, size, "unavailable");
        return;
    }
    if (fgets(buf, (int)size, pipe) == NULL) {
        pclose(pipe);
        snprintf(buf, size, "unavailable");
        return;
    }
    pclose(pipe);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' ||
                       buf[len - 1] == ' ' || buf[len - 1] == '\t')) {
        buf[--len] = '\0';
    }
    if (len == 0) snprintf(buf, size, "unavailable");
}

static void boost_state(char *buf, size_t size) {
    read_trim("/sys/devices/system/cpu/cpufreq/boost", buf, size);
    if (strcmp(buf, "unavailable") != 0) return;
    char raw[64];
    read_trim("/sys/devices/system/cpu/intel_pstate/no_turbo", raw, sizeof(raw));
    if (strcmp(raw, "0") == 0) {
        snprintf(buf, size, "1");
    } else if (strcmp(raw, "1") == 0) {
        snprintf(buf, size, "0");
    } else {
        snprintf(buf, size, "%s", raw);
    }
}

static void cpu_model(char *buf, size_t size) {
    snprintf(buf, size, "unavailable");
    FILE *file = fopen("/proc/cpuinfo", "r");
    if (file == NULL) return;
    char line[512];
    while (fgets(line, sizeof(line), file) != NULL) {
        char *colon = strchr(line, ':');
        if (colon == NULL) continue;
        *colon = '\0';
        char *key = line;
        while (*key == ' ' || *key == '\t') key++;
        size_t key_len = strlen(key);
        while (key_len > 0 && (key[key_len - 1] == ' ' || key[key_len - 1] == '\t')) {
            key[--key_len] = '\0';
        }
        if (strcmp(key, "model name") == 0) {
            char *value = colon + 1;
            while (*value == ' ' || *value == '\t') value++;
            size_t len = strlen(value);
            while (len > 0 && (value[len - 1] == '\n' || value[len - 1] == '\r' ||
                               value[len - 1] == ' ')) {
                value[--len] = '\0';
            }
            snprintf(buf, size, "%s", value);
            break;
        }
    }
    fclose(file);
}

static void mem_total(char *buf, size_t size) {
    read_trim("/proc/meminfo", buf, size);
}

static void cpus_allowed(char *buf, size_t size) {
    snprintf(buf, size, "unavailable");
    FILE *file = fopen("/proc/self/status", "r");
    if (file == NULL) return;
    char line[512];
    while (fgets(line, sizeof(line), file) != NULL) {
        if (strncmp(line, "Cpus_allowed_list:", 18) == 0) {
            char *value = line + 18;
            while (*value == ' ' || *value == '\t') value++;
            size_t len = strlen(value);
            while (len > 0 && (value[len - 1] == '\n' || value[len - 1] == '\r')) {
                value[--len] = '\0';
            }
            snprintf(buf, size, "%s", value);
            break;
        }
    }
    fclose(file);
}

static int count_cpu_list(const char *list) {
    int count = 0;
    const char *p = list;
    while (*p != '\0') {
        char *end = NULL;
        long start = strtol(p, &end, 10);
        if (end == p) break;
        long last = start;
        p = end;
        if (*p == '-') {
            p++;
            last = strtol(p, &end, 10);
            if (end == p) break;
            p = end;
        }
        if (last >= start) count += (int)(last - start + 1);
        if (*p == ',') p++;
    }
    return count;
}

static int nproc_all(void) {
    char text[64];
    command_line("nproc --all 2>/dev/null", text, sizeof(text));
    char *end = NULL;
    long parsed = strtol(text, &end, 10);
    if (end != text && parsed > 0) return (int)parsed;
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 ? (int)online : 0;
}

typedef struct {
    char hostname[256];
    char kernel[128];
    char cpu_model[256];
    int nproc;
    int available_cpus;
    char cpus_allowed[256];
    char mem_total[256];
    char governor[128];
    char scaling_driver[128];
    char boost[64];
    char scaling_max_freq_khz[64];
    char scaling_cur_freq_khz[64];
    char smt_active[64];
    char mpi_library[MPI_MAX_LIBRARY_VERSION_STRING];
    char mpi_version[64];
} Metadata;

static void collect_metadata(Metadata *meta) {
    memset(meta, 0, sizeof(*meta));
    read_trim("/proc/sys/kernel/hostname", meta->hostname, sizeof(meta->hostname));
    if (strcmp(meta->hostname, "unavailable") == 0) {
        if (gethostname(meta->hostname, sizeof(meta->hostname) - 1) != 0) {
            snprintf(meta->hostname, sizeof(meta->hostname), "unavailable");
        }
    }
    read_trim("/proc/sys/kernel/osrelease", meta->kernel, sizeof(meta->kernel));
    cpu_model(meta->cpu_model, sizeof(meta->cpu_model));
    meta->nproc = nproc_all();
    cpus_allowed(meta->cpus_allowed, sizeof(meta->cpus_allowed));
    int available = count_cpu_list(meta->cpus_allowed);
    if (available <= 0) {
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        available = online > 0 ? (int)online : 0;
    }
    meta->available_cpus = available;
    mem_total(meta->mem_total, sizeof(meta->mem_total));
    read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor",
              meta->governor, sizeof(meta->governor));
    read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_driver",
              meta->scaling_driver, sizeof(meta->scaling_driver));
    boost_state(meta->boost, sizeof(meta->boost));
    read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq",
              meta->scaling_max_freq_khz, sizeof(meta->scaling_max_freq_khz));
    read_trim("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq",
              meta->scaling_cur_freq_khz, sizeof(meta->scaling_cur_freq_khz));
    read_trim("/sys/devices/system/cpu/smt/active", meta->smt_active,
              sizeof(meta->smt_active));

    char raw[MPI_MAX_LIBRARY_VERSION_STRING] = {0};
    int raw_len = 0;
    if (MPI_Get_library_version(raw, &raw_len) != MPI_SUCCESS || raw_len < 0) {
        snprintf(raw, sizeof(raw), "unavailable");
        raw_len = (int)strlen(raw);
    }
    if (raw_len > (int)sizeof(raw) - 1) raw_len = (int)sizeof(raw) - 1;
    raw[raw_len] = '\0';
    /* Match the Rust record: trim trailing NULs, replace newlines with spaces. */
    size_t len = strlen(raw);
    while (len > 0 && (raw[len - 1] == '\0' || raw[len - 1] == '\n' ||
                       raw[len - 1] == '\r' || raw[len - 1] == ' ')) {
        raw[--len] = '\0';
    }
    for (size_t i = 0; i < len; ++i) {
        if (raw[i] == '\n' || raw[i] == '\r') raw[i] = ' ';
    }
    snprintf(meta->mpi_library, sizeof(meta->mpi_library), "%s",
             len > 0 ? raw : "unavailable");
    int major = 0, minor = 0;
    MPI_Get_version(&major, &minor);
    snprintf(meta->mpi_version, sizeof(meta->mpi_version), "%d.%d", major, minor);
}

/* ---------- JSON output ---------- */

typedef struct {
    FILE *out;
    int first;
} Json;

static void json_escape(Json *json, const char *value) {
    fputc('"', json->out);
    for (const unsigned char *p = (const unsigned char *)value; *p != '\0'; ++p) {
        switch (*p) {
        case '"': fputs("\\\"", json->out); break;
        case '\\': fputs("\\\\", json->out); break;
        case '\n': fputs("\\n", json->out); break;
        case '\r': fputs("\\r", json->out); break;
        case '\t': fputs("\\t", json->out); break;
        default:
            if (*p < 0x20) {
                fprintf(json->out, "\\u%04x", (unsigned)*p);
            } else {
                fputc(*p, json->out);
            }
        }
    }
    fputc('"', json->out);
}

static void json_key(Json *json, const char *key) {
    if (!json->first) fputc(',', json->out);
    json->first = 0;
    json_escape(json, key);
    fputc(':', json->out);
}

static void json_str(Json *json, const char *key, const char *value) {
    json_key(json, key);
    json_escape(json, value);
}

static void json_null(Json *json, const char *key) {
    json_key(json, key);
    fputs("null", json->out);
}

static void json_usize(Json *json, const char *key, unsigned long long value) {
    json_key(json, key);
    fprintf(json->out, "%llu", value);
}

static void json_opt_int(Json *json, const char *key, int present, int value) {
    if (present) {
        json_key(json, key);
        fprintf(json->out, "%d", value);
    } else {
        json_null(json, key);
    }
}

static void json_bool(Json *json, const char *key, int value) {
    json_key(json, key);
    fputs(value ? "true" : "false", json->out);
}

static void json_f64(Json *json, const char *key, double value) {
    if (isfinite(value)) {
        json_key(json, key);
        fprintf(json->out, "%.9f", value);
    } else {
        json_null(json, key);
    }
}

static void json_opt_f64(Json *json, const char *key, int present, double value) {
    if (present) {
        json_f64(json, key, value);
    } else {
        json_null(json, key);
    }
}

typedef struct {
    int repeat;
    double elapsed_seconds;
    double elapsed_rank0_seconds;
    double setup_seconds;
    int info;
    double value;
} Sample;

static void write_record(FILE *out, const char *kind, const Sample *sample,
                         int has_summary, double median, double min, double max,
                         int count, const Config *cfg, int world_size, int grid_rows,
                         int grid_cols, int ranks_per_node, const Metadata *meta) {
    Json json = {out, 1};
    fputc('{', out);
    json_str(&json, "record_kind", kind);
    json_str(&json, "stage", cfg->generalized ? "hermitian_generalized_eigensolver"
                                             : "hermitian_eigensolver");
    json_str(&json, "scalar", cfg->ops->name);
    json_usize(&json, "n", (unsigned long long)cfg->n);
    json_usize(&json, "tile_size", (unsigned long long)cfg->tile);
    json_usize(&json, "block_size", (unsigned long long)cfg->block);
    json_null(&json, "band_width");
    json_null(&json, "bulge_chunk");
    json_null(&json, "bulge_distributed");
    json_str(&json, "coordinator", "none");
    json_bool(&json, "serial", 0);
    json_usize(&json, "threads", (unsigned long long)cfg->threads);
    json_usize(&json, "world_size", (unsigned long long)world_size);
    json_usize(&json, "grid_rows", (unsigned long long)grid_rows);
    json_usize(&json, "grid_cols", (unsigned long long)grid_cols);
    json_usize(&json, "ranks_per_node", (unsigned long long)ranks_per_node);
    json_usize(&json, "repeats", (unsigned long long)cfg->repeats);
    json_usize(&json, "warmup", (unsigned long long)cfg->warmup);
    json_bool(&json, "setup_includes_thread_per_sweep", 0);
    if (strcmp(kind, "sample") == 0) {
        json_usize(&json, "repeat", (unsigned long long)sample->repeat);
    }
    json_f64(&json, "elapsed_seconds", sample->elapsed_seconds);
    json_f64(&json, "elapsed_rank0_seconds", sample->elapsed_rank0_seconds);
    json_f64(&json, "setup_seconds", sample->setup_seconds);
    if (has_summary) {
        json_f64(&json, "median_seconds", median);
        json_f64(&json, "min_seconds", min);
        json_f64(&json, "max_seconds", max);
        json_usize(&json, "sample_count", (unsigned long long)count);
    }
    json_opt_int(&json, "info", 1, sample->info);
    json_opt_f64(&json, "value", 1, sample->value);
    json_str(&json, "hostname", meta->hostname);
    json_str(&json, "kernel", meta->kernel);
    json_str(&json, "cpu_model", meta->cpu_model);
    json_usize(&json, "nproc", (unsigned long long)meta->nproc);
    json_usize(&json, "available_cpus", (unsigned long long)meta->available_cpus);
    json_str(&json, "cpus_allowed", meta->cpus_allowed);
    json_str(&json, "mem_total", meta->mem_total);
    json_str(&json, "governor", meta->governor);
    json_str(&json, "scaling_driver", meta->scaling_driver);
    json_str(&json, "boost", meta->boost);
    json_str(&json, "scaling_max_freq_khz", meta->scaling_max_freq_khz);
    json_str(&json, "scaling_cur_freq_khz", meta->scaling_cur_freq_khz);
    json_str(&json, "smt_active", meta->smt_active);
    json_str(&json, "rustc", "n/a");
    json_str(&json, "mpi_library", meta->mpi_library);
    json_str(&json, "mpi_version", meta->mpi_version);
    json_str(&json, "packages", EXTERNAL_PACKAGES);
    json_str(&json, "git_commit", EXTERNAL_GIT_COMMIT);
    json_bool(&json, "git_dirty", strcmp(EXTERNAL_GIT_DIRTY, "true") == 0);
#ifdef NDEBUG
    json_bool(&json, "debug_assertions", 0);
#else
    json_bool(&json, "debug_assertions", 1);
#endif
    json_usize(&json, "unix_time_s", (unsigned long long)time(NULL));
    json_str(&json, "backend", "scalapack");
    json_str(&json, "solver", "scalapack");
    json_str(&json, "solver_version", EXTERNAL_SCALAPACK_VERSION);
    json_str(&json, "solver_library", EXTERNAL_SCALAPACK_LIBRARY);
    json_str(&json, "lapack_version", EXTERNAL_LAPACK_VERSION);
    json_str(&json, "blas_version", EXTERNAL_BLAS_VERSION);
    json_str(&json, "compiler", EXTERNAL_COMPILER);
    fputs("}\n", out);
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_of(double *values, int count) {
    qsort(values, (size_t)count, sizeof(double), compare_double);
    if (count % 2 == 1) return values[count / 2];
    return 0.5 * (values[count / 2 - 1] + values[count / 2]);
}

static void require_zero_solve_info(int rank, const char *phase, int iteration,
                                    int info) {
    int local_abs = info < 0 ? -info : info;
    int max_abs = 0;
    MPI_Allreduce(&local_abs, &max_abs, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (max_abs != 0) {
        if (local_abs != 0) {
            fprintf(stderr,
                    "error: ScaLAPACK solve failed during %s %d on rank %d: info %d\n",
                    phase, iteration, rank, info);
            fflush(stderr);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
}

int main(int argc, char **argv) {
    Config cfg;
    if (!parse_args(argc, argv, &cfg)) {
        return 2;
    }

    MPI_Init(&argc, &argv);
    int rank = 0, world_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (!cfg.has_grid) {
        cfg.grid_rows = dl_default_grid_rows(world_size);
        cfg.grid_cols = world_size / cfg.grid_rows;
    }
    if (cfg.grid_rows * cfg.grid_cols != world_size) {
        if (rank == 0) {
            fprintf(stderr,
                    "error: --grid %dx%d must multiply to the world size %d\n",
                    cfg.grid_rows, cfg.grid_cols, world_size);
        }
        MPI_Finalize();
        return 2;
    }
    int ranks_per_node = cfg.has_ranks_per_node ? cfg.ranks_per_node
                                                : detect_ranks_per_node(world_size);
    if (ranks_per_node <= 0 || ranks_per_node > world_size ||
        world_size % ranks_per_node != 0) {
        if (rank == 0) {
            fprintf(stderr,
                    "error: --ranks-per-node %d must divide the world size %d\n",
                    ranks_per_node, world_size);
        }
        MPI_Finalize();
        return 2;
    }

    int myrow = 0, mycol = 0;
    scalapack_grid_init(cfg.grid_rows, cfg.grid_cols, &myrow, &mycol);
    if (myrow < 0 || mycol < 0) {
        if (rank == 0) {
            fprintf(stderr, "error: BLACS grid initialization failed for requested %dx%d\n",
                    cfg.grid_rows, cfg.grid_cols);
        }
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    int local_rows = 0, local_cols = 0;
    scalapack_local_shape(cfg.n, cfg.block, &local_rows, &local_cols);
    int expected_rows = dl_axis_local_len(cfg.n, cfg.block, myrow, cfg.grid_rows);
    int expected_cols = dl_axis_local_len(cfg.n, cfg.block, mycol, cfg.grid_cols);
    if (local_rows != expected_rows || local_cols != expected_cols) {
        fprintf(stderr,
                "error: rank %d local shape %dx%d differs from dlinalg %dx%d\n",
                rank, local_rows, local_cols, expected_rows, expected_cols);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    int ld = local_rows > 0 ? local_rows : 1;
    size_t local_elems = (size_t)ld * (size_t)(local_cols > 0 ? local_cols : 1);
    size_t eval_count = cfg.n > 0 ? (size_t)cfg.n : 1;
    size_t eval_size = cfg.ops->eval_is_double ? sizeof(double) : sizeof(float);
    void *template_a = calloc(local_elems, cfg.ops->elem_size);
    void *template_b = calloc(local_elems, cfg.ops->elem_size);
    void *work_a = calloc(local_elems, cfg.ops->elem_size);
    void *work_b = calloc(local_elems, cfg.ops->elem_size);
    void *work_z = calloc(local_elems, cfg.ops->elem_size);
    void *evals = calloc(eval_count, eval_size);
    if (!template_a || !template_b || !work_a || !work_b || !work_z || !evals) {
        fprintf(stderr, "error: rank %d allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double setup_start = now_seconds();
    cfg.ops->fill(template_a, 0, cfg.n, ld, local_rows, local_cols, cfg.block,
                  myrow, mycol, cfg.grid_rows, cfg.grid_cols, 1);
    if (cfg.generalized) {
        cfg.ops->fill(template_b, 1, cfg.n, ld, local_rows, local_cols, cfg.block,
                      myrow, mycol, cfg.grid_rows, cfg.grid_cols, 1);
    } else {
        memset(template_b, 0, local_elems * cfg.ops->elem_size);
    }
    memset(work_z, 0, local_elems * cfg.ops->elem_size);

    int setup_info = 0;
    scalapack_setup(cfg.ops->code, cfg.generalized, cfg.n, cfg.block, ld,
                    template_a, template_b, work_z, evals, &setup_info);
    double setup_seconds = now_seconds() - setup_start;
    if (setup_info != 0) {
        if (rank == 0) {
            fprintf(stderr, "error: ScaLAPACK setup failed with info %d\n", setup_info);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int w = 0; w < cfg.warmup; ++w) {
        memcpy(work_a, template_a, local_elems * cfg.ops->elem_size);
        if (cfg.generalized) {
            memcpy(work_b, template_b, local_elems * cfg.ops->elem_size);
        }
        memset(work_z, 0, local_elems * cfg.ops->elem_size);
        MPI_Barrier(MPI_COMM_WORLD);
        int info = 0;
        cfg.ops->solve(work_a, cfg.generalized ? work_b : template_b, work_z,
                       evals, &info);
        require_zero_solve_info(rank, "warmup", w + 1, info);
    }

    Sample *samples = calloc((size_t)cfg.repeats, sizeof(Sample));
    if (!samples) {
        fprintf(stderr, "error: rank %d sample allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int repeat = 1; repeat <= cfg.repeats; ++repeat) {
        memcpy(work_a, template_a, local_elems * cfg.ops->elem_size);
        if (cfg.generalized) {
            memcpy(work_b, template_b, local_elems * cfg.ops->elem_size);
        }
        memset(work_z, 0, local_elems * cfg.ops->elem_size);
        MPI_Barrier(MPI_COMM_WORLD);
        int info = 0;
        double start = now_seconds();
        cfg.ops->solve(work_a, cfg.generalized ? work_b : template_b, work_z,
                       evals, &info);
        double local_elapsed = now_seconds() - start;
        require_zero_solve_info(rank, "repeat", repeat, info);
        double slowest = 0.0;
        MPI_Allreduce(&local_elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0) {
            double value = cfg.ops->sum(evals, cfg.n);
            samples[repeat - 1] = (Sample){
                .repeat = repeat,
                .elapsed_seconds = slowest,
                .elapsed_rank0_seconds = local_elapsed,
                .setup_seconds = setup_seconds,
                .info = info,
                .value = value,
            };
        }
    }

    if (rank == 0) {
        Metadata meta;
        collect_metadata(&meta);
        FILE *out = stdout;
        if (cfg.out != NULL) {
            out = fopen(cfg.out, "w");
            if (out == NULL) {
                fprintf(stderr, "error: cannot open --out '%s'\n", cfg.out);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        for (int i = 0; i < cfg.repeats; ++i) {
            write_record(out, "sample", &samples[i], 0, 0.0, 0.0, 0.0, 0, &cfg,
                         world_size, cfg.grid_rows, cfg.grid_cols, ranks_per_node,
                         &meta);
        }
        if (cfg.repeats > 0) {
            double *times = malloc((size_t)cfg.repeats * sizeof(double));
            double *rank0_times = malloc((size_t)cfg.repeats * sizeof(double));
            if (times == NULL || rank0_times == NULL) {
                free(times);
                free(rank0_times);
                fprintf(stderr, "error: allocation failed\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            double min = samples[0].elapsed_seconds;
            double max = samples[0].elapsed_seconds;
            for (int i = 0; i < cfg.repeats; ++i) {
                times[i] = samples[i].elapsed_seconds;
                rank0_times[i] = samples[i].elapsed_rank0_seconds;
                if (times[i] < min) min = times[i];
                if (times[i] > max) max = times[i];
            }
            double median = median_of(times, cfg.repeats);
            double rank0_median = median_of(rank0_times, cfg.repeats);
            free(times);
            free(rank0_times);
            Sample summary = samples[0];
            summary.repeat = 0;
            summary.elapsed_seconds = median;
            summary.elapsed_rank0_seconds = rank0_median;
            summary.info = 0;
            write_record(out, "summary", &summary, 1, median, min, max, cfg.repeats,
                         &cfg, world_size, cfg.grid_rows, cfg.grid_cols,
                         ranks_per_node, &meta);
        }
        if (out != stdout) fclose(out);
        for (int i = 0; i < cfg.repeats; ++i) {
            fprintf(stderr,
                    "backend=scalapack stage=%s scalar=%s n=%d tile=%d block=%d "
                    "grid=%dx%d threads=%d ranks=%d repeat=%d elapsed_s=%.9f "
                    "setup_s=%.9f info=%d\n",
                    cfg.generalized ? "hermitian_generalized_eigensolver"
                                    : "hermitian_eigensolver",
                    cfg.ops->name, cfg.n, cfg.tile, cfg.block, cfg.grid_rows,
                    cfg.grid_cols, cfg.threads, world_size, samples[i].repeat,
                    samples[i].elapsed_seconds, samples[i].setup_seconds,
                    samples[i].info);
        }
    }

    free(samples);
    free(template_a);
    free(template_b);
    free(work_a);
    free(work_b);
    free(work_z);
    free(evals);
    scalapack_grid_exit();
    MPI_Finalize();
    return 0;
}

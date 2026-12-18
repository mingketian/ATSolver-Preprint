#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
/* getrusage's ru_maxrss is a BSD extension that _POSIX_C_SOURCE hides on Darwin. */
#define _DARWIN_C_SOURCE 1
#endif

#include <slu_mt_ddefs.h>

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if SUPERLU_MT_MAJOR_VERSION != 4 || SUPERLU_MT_MINOR_VERSION != 0 || \
    SUPERLU_MT_PATCH_VERSION != 0
#error "AutoPCG requires exactly SuperLU_MT 4.0.0"
#endif
#ifdef _LONGINT
#error "AutoPCG SuperLU_MT v1 requires the pinned 32-bit index build"
#endif

_Static_assert(sizeof(int_t) == 4,
               "AutoPCG SuperLU_MT v1 requires 32-bit int_t");
_Static_assert(sizeof(double) == 8,
               "AutoPCG SuperLU_MT v1 requires 64-bit double");
_Static_assert(sizeof(void *) == 8,
               "AutoPCG SuperLU_MT v1 requires a 64-bit host ABI");

static const unsigned char INPUT_MAGIC[16] = {
    'A', 'U', 'T', 'O', 'P', 'C', 'G', 'S',
    'L', 'U', 'M', 'T', 'I', 'N', '0', '1'};
static const char *RESULT_SCHEMA = "autopcg-superlu-mt-native-result-v2";

typedef struct {
    const char *input;
    const char *result;
    const char *solution;
    int_t threads;
    colperm_t column_ordering;
    int equilibration;
    int symmetric_mode;
    double diagonal_pivot_threshold;
    int_t panel_size;
    int_t relax;
    int start_gate_fd;
} Args;

typedef struct {
    int_t rows;
    int_t nnz;
    int_t *column_pointers;
    int_t *row_indices;
    double *values;
    double *rhs;
} Input;

typedef struct {
    const char *status;
    int64_t info;
    double setup_time_sec;
    double solve_time_sec;
    int64_t solution_length;
    int has_factor_metrics;
    int64_t nnz_l;
    int64_t nnz_u;
    int64_t nnz_l_plus_u;
    double fill_ratio;
    double factor_memory_bytes;
    double total_memory_bytes;
    int64_t memory_expansions;
    double reciprocal_pivot_growth;
    double reciprocal_condition_number;
    int has_solve_metrics;
    double forward_error;
    double backward_error;
    int64_t threads_requested;
    int64_t openmp_threads_observed;
} Result;

static void fail(const char *message) {
    fprintf(stderr, "autopcg-superlu-mt-solver: %s\n", message);
    exit(2);
}

static void fail_errno(const char *message) {
    fprintf(stderr, "autopcg-superlu-mt-solver: %s: %s\n", message,
            strerror(errno));
    exit(2);
}

static int host_is_little_endian(void) {
    const uint16_t value = 1U;
    return *((const unsigned char *)&value) == 1U;
}

static int parse_bool(const char *text, const char *label) {
    if (strcmp(text, "0") == 0) return 0;
    if (strcmp(text, "1") == 0) return 1;
    fprintf(stderr, "autopcg-superlu-mt-solver: %s must be 0 or 1\n", label);
    exit(2);
}

static int_t parse_positive_int_t(const char *text, const char *label) {
    char *end = NULL;
    long value;
    errno = 0;
    value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 1L ||
        value > INT_MAX) {
        fprintf(stderr,
                "autopcg-superlu-mt-solver: %s must be an integer in "
                "[1, INT_MAX]\n",
                label);
        exit(2);
    }
    return (int_t)value;
}

static double parse_pivot_threshold(const char *text) {
    char *end = NULL;
    double value;
    errno = 0;
    value = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(value) ||
        value < 0.0 || value > 1.0) {
        fail("--diagonal-pivot-threshold must be finite and in [0, 1]");
    }
    return value;
}

static colperm_t parse_column_ordering(const char *text) {
    if (strcmp(text, "natural") == 0) return NATURAL;
    if (strcmp(text, "mmd_ata") == 0) return MMD_ATA;
    if (strcmp(text, "mmd_at_plus_a") == 0) return MMD_AT_PLUS_A;
    if (strcmp(text, "colamd") == 0) return COLAMD;
    fail("unsupported --column-ordering");
    return COLAMD;
}

static Args parse_args(int argc, char **argv) {
    Args args;
    uint32_t seen = 0U;
    int i;
    memset(&args, 0, sizeof(args));
    args.start_gate_fd = -1;
    if (argc < 3 || argc % 2 == 0) {
        fail("every option requires exactly one value");
    }
    for (i = 1; i < argc; i += 2) {
        const char *key = argv[i];
        const char *value = argv[i + 1];
        uint32_t bit = 0U;
        if (strcmp(key, "--input") == 0) {
            bit = 1U << 0;
            args.input = value;
        } else if (strcmp(key, "--result") == 0) {
            bit = 1U << 1;
            args.result = value;
        } else if (strcmp(key, "--solution") == 0) {
            bit = 1U << 2;
            args.solution = value;
        } else if (strcmp(key, "--threads") == 0) {
            bit = 1U << 3;
            args.threads = parse_positive_int_t(value, key);
        } else if (strcmp(key, "--column-ordering") == 0) {
            bit = 1U << 4;
            args.column_ordering = parse_column_ordering(value);
        } else if (strcmp(key, "--equilibration") == 0) {
            bit = 1U << 5;
            args.equilibration = parse_bool(value, key);
        } else if (strcmp(key, "--symmetric-mode") == 0) {
            bit = 1U << 6;
            args.symmetric_mode = parse_bool(value, key);
        } else if (strcmp(key, "--diagonal-pivot-threshold") == 0) {
            bit = 1U << 7;
            args.diagonal_pivot_threshold = parse_pivot_threshold(value);
        } else if (strcmp(key, "--panel-size") == 0) {
            bit = 1U << 8;
            args.panel_size = parse_positive_int_t(value, key);
        } else if (strcmp(key, "--relax") == 0) {
            bit = 1U << 9;
            args.relax = parse_positive_int_t(value, key);
        } else if (strcmp(key, "--start-gate-fd") == 0) {
            bit = 1U << 10;
            args.start_gate_fd = (int)parse_positive_int_t(value, key);
        } else {
            fprintf(stderr, "autopcg-superlu-mt-solver: unknown option: %s\n",
                    key);
            exit(2);
        }
        if ((seen & bit) != 0U) fail("duplicate command-line option");
        seen |= bit;
    }
    if ((seen & 0x3ffU) != 0x3ffU) fail("all ten native options are required");
    if (args.threads > 1024) fail("--threads must not exceed 1024");
    if (args.panel_size > 1024) {
        fail("--panel-size must not exceed 1024");
    }
    if (args.relax > 1024) fail("--relax must not exceed 1024");
    return args;
}

static void wait_for_start_gate(int descriptor) {
    unsigned char byte = 0U;
    ssize_t received;
    if (descriptor < 0) return;
    do {
        received = read(descriptor, &byte, 1U);
    } while (received < 0 && errno == EINTR);
    if (close(descriptor) != 0 || received != 1 || byte != 0x47U) {
        fail("trusted start gate was not released");
    }
}

static int validate_openmp_threads(int_t requested) {
    const char *environment = getenv("OMP_NUM_THREADS");
    int_t encoded;
    int observed = 0;
    if (environment == NULL) {
        fail("OMP_NUM_THREADS must be explicitly set");
    }
    encoded = parse_positive_int_t(environment, "OMP_NUM_THREADS");
    if (encoded != requested) {
        fail("OMP_NUM_THREADS must match --threads");
    }
    omp_set_dynamic(0);
    omp_set_num_threads((int)requested);
#pragma omp parallel num_threads(requested)
    {
#pragma omp single
        observed = omp_get_num_threads();
    }
    if (observed != (int)requested) {
        fail("OpenMP runtime did not create the requested thread team");
    }
    return observed;
}

static void read_exact(FILE *stream, void *destination, size_t width,
                       size_t count, const char *label) {
    if (count != 0U && fread(destination, width, count, stream) != count) {
        if (ferror(stream)) fail_errno(label);
        fprintf(stderr, "autopcg-superlu-mt-solver: truncated %s\n", label);
        exit(2);
    }
}

static uint64_t checked_add_size(uint64_t current, uint64_t count,
                                 uint64_t width) {
    if (count > (UINT64_MAX - current) / width) {
        fail("native input byte size overflows");
    }
    return current + count * width;
}

static Input read_input(const char *path) {
    Input input;
    struct stat file_info;
    FILE *stream;
    unsigned char magic[16];
    uint64_t rows_u64;
    uint64_t nnz_u64;
    uint64_t expected_size = 32U;
    size_t rows;
    size_t nnz;
    size_t i;
    int64_t encoded_index;

    memset(&input, 0, sizeof(input));
    if (!host_is_little_endian()) {
        fail("v1 native input requires a little-endian host");
    }
    if (stat(path, &file_info) != 0) fail_errno("cannot stat native input");
    if (!S_ISREG(file_info.st_mode) || file_info.st_size < 0) {
        fail("native input must be a regular file");
    }
    stream = fopen(path, "rb");
    if (stream == NULL) fail_errno("cannot open native input");
    read_exact(stream, magic, 1U, sizeof(magic), "native input header");
    read_exact(stream, &rows_u64, sizeof(rows_u64), 1U, "row count");
    read_exact(stream, &nnz_u64, sizeof(nnz_u64), 1U, "nonzero count");
    if (memcmp(magic, INPUT_MAGIC, sizeof(magic)) != 0) {
        fail("unsupported native input schema");
    }
    if (rows_u64 == 0U || rows_u64 > (uint64_t)INT_MAX || nnz_u64 == 0U ||
        nnz_u64 > (uint64_t)INT_MAX / 50U ||
        rows_u64 > (uint64_t)(SIZE_MAX - 1U) || nnz_u64 > (uint64_t)SIZE_MAX) {
        fail("native input dimensions exceed the SuperLU_MT v1 limits");
    }
    expected_size = checked_add_size(expected_size, rows_u64 + 1U, 8U);
    expected_size = checked_add_size(expected_size, nnz_u64, 8U);
    expected_size = checked_add_size(expected_size, nnz_u64, 8U);
    expected_size = checked_add_size(expected_size, rows_u64, 8U);
    if ((uint64_t)file_info.st_size != expected_size) {
        fail("native input byte size disagrees with its header");
    }
    rows = (size_t)rows_u64;
    nnz = (size_t)nnz_u64;
    input.rows = (int_t)rows_u64;
    input.nnz = (int_t)nnz_u64;
    input.column_pointers = (int_t *)malloc((rows + 1U) * sizeof(int_t));
    input.row_indices = (int_t *)malloc(nnz * sizeof(int_t));
    input.values = (double *)malloc(nnz * sizeof(double));
    input.rhs = (double *)malloc(rows * sizeof(double));
    if (input.column_pointers == NULL || input.row_indices == NULL ||
        input.values == NULL || input.rhs == NULL) {
        fail("cannot allocate native input arrays");
    }
    for (i = 0; i < rows + 1U; ++i) {
        read_exact(stream, &encoded_index, sizeof(encoded_index), 1U,
                   "CSC column pointers");
        if (encoded_index < 0 || (uint64_t)encoded_index > nnz_u64) {
            fail("CSC column pointer is out of range");
        }
        input.column_pointers[i] = (int_t)encoded_index;
    }
    for (i = 0; i < nnz; ++i) {
        read_exact(stream, &encoded_index, sizeof(encoded_index), 1U,
                   "CSC row indices");
        if (encoded_index < 0 || (uint64_t)encoded_index >= rows_u64) {
            fail("CSC row index is out of range");
        }
        input.row_indices[i] = (int_t)encoded_index;
    }
    read_exact(stream, input.values, sizeof(double), nnz, "CSC values");
    read_exact(stream, input.rhs, sizeof(double), rows, "RHS values");
    if (fclose(stream) != 0) fail_errno("cannot close native input");
    if (input.column_pointers[0] != 0 ||
        input.column_pointers[rows] != input.nnz) {
        fail("CSC column pointers disagree with nnz");
    }
    for (i = 0; i < rows; ++i) {
        int_t cursor;
        if (input.column_pointers[i] > input.column_pointers[i + 1U]) {
            fail("CSC column pointers are not monotone");
        }
        for (cursor = input.column_pointers[i] + 1;
             cursor < input.column_pointers[i + 1U]; ++cursor) {
            if (input.row_indices[cursor - 1] >= input.row_indices[cursor]) {
                fail("CSC row indices must be strictly sorted within columns");
            }
        }
    }
    for (i = 0; i < nnz; ++i) {
        if (!isfinite(input.values[i]) || input.values[i] == 0.0) {
            fail("native matrix contains a zero or non-finite stored value");
        }
    }
    for (i = 0; i < rows; ++i) {
        if (!isfinite(input.rhs[i])) fail("native RHS contains a non-finite value");
    }
    return input;
}

static uint64_t checked_u64_add(uint64_t left, uint64_t right,
                                const char *label) {
    if (right > UINT64_MAX - left) fail(label);
    return left + right;
}

static uint64_t checked_u64_mul(uint64_t left, uint64_t right,
                                const char *label) {
    if (left != 0U && right > UINT64_MAX / left) fail(label);
    return left * right;
}

/* Pinned v4.0.0 evaluates several allocation lengths in signed 32-bit int_t
   before malloc.  Validate those exact regular-build expressions before any
   ordering or factorization call so oversized inputs fail cleanly. */
static void validate_operational_envelope(const Input *input, const Args *args) {
    const uint64_t n = (uint64_t)input->rows;
    const uint64_t nnz = (uint64_t)input->nnz;
    const uint64_t panel = (uint64_t)args->panel_size;
    const uint64_t threads = (uint64_t)args->threads;
    uint64_t integer_workspace;
    uint64_t temporary_vectors;
    uint64_t double_elements;
    uint64_t double_workspace;
    uint64_t global_workspace;
    uint64_t total_workspace;

    if (checked_u64_mul(50U, nnz, "initial-fill size overflows") > INT_MAX) {
        fail("matrix nnz exceeds the safe pinned initial-fill envelope");
    }
    if (checked_u64_add(checked_u64_mul(3U, n, "3*n overflows"), 2U,
                        "3*n+2 overflows") > INT_MAX ||
        checked_u64_add(checked_u64_mul(9U, n, "9*n overflows"), 5U,
                        "9*n+5 overflows") > INT_MAX) {
        fail("matrix order exceeds the safe pinned integer envelope");
    }
    if (checked_u64_mul(n, panel, "n*panel_size overflows") > INT_MAX) {
        fail("matrix/options exceed the safe pinned workspace envelope");
    }
    integer_workspace = checked_u64_mul(
        checked_u64_mul(checked_u64_add(checked_u64_mul(2U, panel,
                                                        "2*panel overflows"),
                                        8U, "2*panel+8 overflows"),
                        n, "integer workspace elements overflow"),
        4U, "integer workspace bytes overflow");
    temporary_vectors = 2U * n > 400U * panel ? 2U * n : 400U * panel;
    double_elements = checked_u64_add(
        checked_u64_mul(n, panel, "double workspace product overflows"),
        temporary_vectors, "double workspace elements overflow");
    double_workspace = checked_u64_mul(
        double_elements, 8U, "double workspace bytes overflow");
    global_workspace = checked_u64_mul(
        checked_u64_mul(14U, n, "global workspace elements overflow"), 4U,
        "global workspace bytes overflow");
    total_workspace = checked_u64_add(
        global_workspace,
        checked_u64_mul(threads,
                        checked_u64_add(integer_workspace, double_workspace,
                                        "per-thread workspace overflows"),
                        "thread workspace overflows"),
        "total workspace overflows");
    if (integer_workspace > INT_MAX || double_elements > INT_MAX ||
        double_workspace > INT_MAX || global_workspace > INT_MAX ||
        total_workspace > INT_MAX) {
        fail("matrix/options exceed the safe pinned workspace envelope");
    }
    if (args->column_ordering == COLAMD) {
        uint64_t colamd_bound = checked_u64_add(
            checked_u64_add(checked_u64_mul(2U, nnz, "COLAMD nnz overflows"),
                            nnz / 5U, "COLAMD elbow room overflows"),
            checked_u64_add(checked_u64_mul(12U, n, "COLAMD n overflows"),
                            64U, "COLAMD constant overflows"),
            "COLAMD workspace overflows");
        if (colamd_bound >= INT_MAX) {
            fail("matrix exceeds the safe pinned COLAMD workspace envelope");
        }
    } else if (args->column_ordering == MMD_ATA) {
        uint64_t *row_degrees =
            (uint64_t *)calloc((size_t)input->rows, sizeof(uint64_t));
        uint64_t ata_work = 0U;
        int_t column;
        if (row_degrees == NULL) fail("cannot allocate MMD_ATA safety workspace");
        for (column = 0; column < input->rows; ++column) {
            int_t cursor;
            for (cursor = input->column_pointers[column];
                 cursor < input->column_pointers[column + 1]; ++cursor) {
                ++row_degrees[input->row_indices[cursor]];
            }
        }
        for (column = 0; column < input->rows; ++column) {
            const uint64_t degree = row_degrees[column];
            ata_work = checked_u64_add(
                ata_work,
                checked_u64_mul(degree, degree, "MMD_ATA work overflows"),
                "MMD_ATA work overflows");
            if (ata_work > INT_MAX) break;
        }
        free(row_degrees);
        if (ata_work > INT_MAX) {
            fail("matrix exceeds the safe pinned MMD_ATA structural envelope");
        }
    }
}

static double monotonic_seconds(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        fail_errno("clock_gettime failed");
    }
    return (double)value.tv_sec + (double)value.tv_nsec * 1.0e-9;
}

static void write_json_string(FILE *out, const char *text) {
    const unsigned char *cursor = (const unsigned char *)text;
    fputc('"', out);
    while (*cursor != '\0') {
        unsigned char value = *cursor++;
        if (value == '"' || value == '\\') {
            fputc('\\', out);
            fputc((int)value, out);
        } else if (value < 0x20U) {
            fprintf(out, "\\u%04x", (unsigned int)value);
        } else {
            fputc((int)value, out);
        }
    }
    fputc('"', out);
}

static void write_optional_double(FILE *out, int present, double value) {
    if (present) fprintf(out, "%.17g", value);
    else fputs("null", out);
}

static void write_optional_int64(FILE *out, int present, int64_t value) {
    if (present) fprintf(out, "%" PRId64, value);
    else fputs("null", out);
}

/* Peak resident set of this process.  Reported alongside SuperLU_MT's own
   factor-memory metrics so the direct lane and the HYPRE iterative lane can be
   compared on one identically-defined number. */
static int64_t peak_rss_bytes(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) {
        fail_errno("getrusage(RUSAGE_SELF) failed");
    }
    if ((uint64_t)usage.ru_maxrss > (uint64_t)INT64_MAX / 1024U) {
        fail("peak RSS byte conversion overflows");
    }
#if defined(__APPLE__)
    return (int64_t)usage.ru_maxrss; /* Darwin reports bytes */
#else
    return (int64_t)usage.ru_maxrss * 1024; /* Linux reports kilobytes */
#endif
}

static void write_result(const Args *args, const Result *result) {
    FILE *out = fopen(args->result, "wb");
    if (out == NULL) fail_errno("cannot create native result");
    fputs("{\"backward_error\":", out);
    write_optional_double(out, result->has_solve_metrics, result->backward_error);
    fputs(",\"blas_backend\":\"bundled-c-no-vendor-blas\"", out);
    fputs(",\"factor_memory_bytes\":", out);
    write_optional_double(out, result->has_factor_metrics,
                          result->factor_memory_bytes);
    fputs(",\"factor_nnz_l\":", out);
    write_optional_int64(out, result->has_factor_metrics, result->nnz_l);
    fputs(",\"factor_nnz_l_plus_u\":", out);
    write_optional_int64(out, result->has_factor_metrics,
                         result->nnz_l_plus_u);
    fputs(",\"factor_nnz_u\":", out);
    write_optional_int64(out, result->has_factor_metrics, result->nnz_u);
    fputs(",\"fill_ratio\":", out);
    write_optional_double(out, result->has_factor_metrics, result->fill_ratio);
    fputs(",\"forward_error\":", out);
    write_optional_double(out, result->has_solve_metrics, result->forward_error);
    fputs(",\"memory_expansions\":", out);
    write_optional_int64(out, result->has_factor_metrics,
                         result->memory_expansions);
    fputs(",\"native_status\":", out);
    write_json_string(out, result->status);
    fprintf(out, ",\"openmp_threads_observed\":%" PRId64,
            result->openmp_threads_observed);
    fprintf(out, ",\"openmp_version_macro\":%d", _OPENMP);
    fprintf(out, ",\"peak_rss_bytes\":%" PRId64, peak_rss_bytes());
    fputs(",\"reciprocal_condition_number\":", out);
    write_optional_double(out, result->has_factor_metrics,
                          result->reciprocal_condition_number);
    fputs(",\"reciprocal_pivot_growth\":", out);
    write_optional_double(out, result->has_factor_metrics,
                          result->reciprocal_pivot_growth);
    fputs(",\"schema_version\":", out);
    write_json_string(out, RESULT_SCHEMA);
    fprintf(out, ",\"setup_time_sec\":%.17g", result->setup_time_sec);
    fputs(",\"solution_file\":", out);
    write_json_string(out, args->solution);
    fprintf(out, ",\"solution_length\":%" PRId64,
            result->solution_length);
    fprintf(out, ",\"solve_time_sec\":%.17g", result->solve_time_sec);
    fprintf(out, ",\"superlu_info\":%" PRId64, result->info);
    fputs(",\"superlu_mt_version\":\"4.0.0\"", out);
    fputs(",\"threading_backend\":\"openmp\"", out);
    fprintf(out, ",\"threads_requested\":%" PRId64,
            result->threads_requested);
    fputs(",\"index_width_bits\":32", out);
    fputs(",\"total_memory_bytes\":", out);
    write_optional_double(out, result->has_factor_metrics,
                          result->total_memory_bytes);
    fputs("}\n", out);
    if (fclose(out) != 0) fail_errno("cannot finish native result");
}

static void write_npy(const char *path, const double *values, size_t count) {
    char shape[96];
    char *header;
    size_t base_length;
    size_t header_length;
    size_t padding;
    uint16_t encoded_length;
    unsigned char length_bytes[2];
    FILE *out;
    int shape_length = snprintf(shape, sizeof(shape),
                                "{'descr': '<f8', 'fortran_order': False, "
                                "'shape': (%zu,), }",
                                count);
    if (shape_length < 0 || (size_t)shape_length >= sizeof(shape)) {
        fail("NPY header is too large");
    }
    base_length = (size_t)shape_length;
    padding = 16U - ((10U + base_length + 1U) % 16U);
    header_length = base_length + padding + 1U;
    if (header_length > UINT16_MAX) fail("NPY header is too large");
    header = (char *)malloc(header_length);
    if (header == NULL) fail("cannot allocate NPY header");
    memcpy(header, shape, base_length);
    memset(header + base_length, ' ', padding);
    header[header_length - 1U] = '\n';
    encoded_length = (uint16_t)header_length;
    length_bytes[0] = (unsigned char)(encoded_length & 0xffU);
    length_bytes[1] = (unsigned char)((encoded_length >> 8U) & 0xffU);
    out = fopen(path, "wb");
    if (out == NULL) fail_errno("cannot create solution file");
    if (fwrite("\x93NUMPY", 1U, 6U, out) != 6U ||
        fwrite("\x01\x00", 1U, 2U, out) != 2U ||
        fwrite(length_bytes, 1U, 2U, out) != 2U ||
        fwrite(header, 1U, header_length, out) != header_length ||
        fwrite(values, sizeof(double), count, out) != count) {
        fail_errno("cannot write solution file");
    }
    free(header);
    if (fclose(out) != 0) fail_errno("cannot finish solution file");
}

static const char *failure_status(int_t info, int_t rows) {
    if (info > 0 && info <= rows) return "singular";
    if (info > rows + 1) return "memory_failure";
    return NULL;
}

int main(int argc, char **argv) {
    Args args = parse_args(argc, argv);
    wait_for_start_gate(args.start_gate_fd);
    int observed_threads = validate_openmp_threads(args.threads);
    Input input = read_input(args.input);
    validate_operational_envelope(&input, &args);
    Result result;
    SuperMatrix matrix = {0};
    SuperMatrix factor_l = {0};
    SuperMatrix factor_u = {0};
    SuperMatrix rhs_matrix = {0};
    SuperMatrix solution_matrix = {0};
    superlumt_options_t options;
    superlu_memusage_t memory_usage;
    int_t *perm_r = NULL;
    int_t *perm_c = NULL;
    double *row_scale = NULL;
    double *column_scale = NULL;
    double *solution = NULL;
    double forward_error = 0.0;
    double backward_error = 0.0;
    double reciprocal_pivot_growth = 0.0;
    double reciprocal_condition_number = 0.0;
    double start;
    int_t info = 0;
    int_t setup_info = 0;
    const char *status;
    equed_t equed = NOEQUIL;
    size_t i;
    void *zero_allocation_probe;

    memset(&result, 0, sizeof(result));
    memset(&options, 0, sizeof(options));
    memset(&memory_usage, 0, sizeof(memory_usage));
    result.status = "internal_error";
    result.threads_requested = (int64_t)args.threads;
    result.openmp_threads_observed = observed_threads;

    /* The v4.0.0 pdgssvx split-factorization path allocates zero bytes when
       B.ncol is zero. ISO C permits malloc(0) to return NULL, which upstream
       treats as fatal. Probe the active allocator and fail cleanly instead of
       entering that upstream abort path on an incompatible C runtime. */
    zero_allocation_probe = malloc(0U);
    if (zero_allocation_probe == NULL) {
        fail("the C runtime cannot support v1 split pdgssvx timing");
    }
    free(zero_allocation_probe);
    perm_r = intMalloc(input.rows);
    perm_c = intMalloc(input.rows);
    row_scale = doubleMalloc(input.rows);
    column_scale = doubleMalloc(input.rows);
    solution = doubleCalloc(input.rows);
    if (perm_r == NULL || perm_c == NULL || row_scale == NULL ||
        column_scale == NULL || solution == NULL) {
        fail("cannot allocate SuperLU_MT solve arrays");
    }

    dCreate_CompCol_Matrix(&matrix, input.rows, input.rows, input.nnz,
                           input.values, input.row_indices,
                           input.column_pointers, SLU_NC, SLU_D, SLU_GE);
    dCreate_Dense_Matrix(&rhs_matrix, input.rows, 1, input.rhs, input.rows,
                         SLU_DN, SLU_D, SLU_GE);
    dCreate_Dense_Matrix(&solution_matrix, input.rows, 1, solution, input.rows,
                         SLU_DN, SLU_D, SLU_GE);
    input.values = NULL;
    input.row_indices = NULL;
    input.column_pointers = NULL;

    /* Column ordering is part of a direct solve's setup cost, exactly as
       coarsening/interpolation are part of the AMG lane's setup.  Start the
       setup clock before get_perm_c so the two lanes' setup boundaries agree;
       the option-struct assignments in between cost nanoseconds. */
    start = monotonic_seconds();
    get_perm_c((int_t)args.column_ordering, &matrix, perm_c);
    options.nprocs = args.threads;
    options.fact = args.equilibration ? EQUILIBRATE : DOFACT;
    options.trans = NOTRANS;
    options.refact = NO;
    options.panel_size = args.panel_size;
    options.relax = args.relax;
    options.diag_pivot_thresh = args.diagonal_pivot_threshold;
    options.drop_tol = 0.0;
    options.ColPerm = args.column_ordering;
    options.usepr = NO;
    options.SymmetricMode = args.symmetric_mode ? YES : NO;
    options.PrintStat = NO;
    options.perm_c = perm_c;
    options.perm_r = perm_r;
    options.work = NULL;
    options.lwork = 0;
    options.etree = intMalloc(input.rows);
    options.colcnt_h = intMalloc(input.rows);
    options.part_super_h = intMalloc(input.rows);
    if (options.etree == NULL || options.colcnt_h == NULL ||
        options.part_super_h == NULL) {
        fail("cannot allocate SuperLU_MT symbolic arrays");
    }

    rhs_matrix.ncol = 0;
    solution_matrix.ncol = 0;
    pdgssvx(args.threads, &options, &matrix, perm_c, perm_r, &equed,
            row_scale, column_scale, &factor_l, &factor_u, &rhs_matrix,
            &solution_matrix, &reciprocal_pivot_growth,
            &reciprocal_condition_number, &forward_error, &backward_error,
            &memory_usage, &info);
    result.setup_time_sec = monotonic_seconds() - start;
    setup_info = info;
    result.info = (int64_t)info;
    status = failure_status(info, input.rows);
    if (info < 0) fail("pdgssvx rejected an internal setup argument");
    if (status != NULL) {
        result.status = status;
        write_result(&args, &result);
        goto cleanup;
    }
    if (factor_l.Store == NULL || factor_u.Store == NULL) {
        fail("pdgssvx returned no factors after successful setup");
    }
    {
        const SCPformat *l_store = (const SCPformat *)factor_l.Store;
        const NCPformat *u_store = (const NCPformat *)factor_u.Store;
        result.has_factor_metrics = 1;
        result.nnz_l = (int64_t)l_store->nnz;
        result.nnz_u = (int64_t)u_store->nnz;
        result.nnz_l_plus_u =
            (int64_t)l_store->nnz + (int64_t)u_store->nnz - input.rows;
        if (result.nnz_l_plus_u < 0) fail("pdgssvx returned invalid factor nnz");
        result.fill_ratio = (double)result.nnz_l_plus_u / (double)input.nnz;
        result.factor_memory_bytes = (double)memory_usage.for_lu;
        result.total_memory_bytes = (double)memory_usage.total_needed;
        result.memory_expansions = (int64_t)memory_usage.expansions;
        result.reciprocal_pivot_growth = reciprocal_pivot_growth;
        result.reciprocal_condition_number = reciprocal_condition_number;
    }

    options.fact = FACTORED;
    rhs_matrix.ncol = 1;
    solution_matrix.ncol = 1;
    start = monotonic_seconds();
    pdgssvx(args.threads, &options, &matrix, perm_c, perm_r, &equed,
            row_scale, column_scale, &factor_l, &factor_u, &rhs_matrix,
            &solution_matrix, &reciprocal_pivot_growth,
            &reciprocal_condition_number, &forward_error, &backward_error,
            &memory_usage, &info);
    result.solve_time_sec = monotonic_seconds() - start;
    result.info = (int64_t)info;
    status = failure_status(info, input.rows);
    if (info < 0) fail("pdgssvx rejected an internal solve argument");
    if (status != NULL) {
        result.status = status;
        write_result(&args, &result);
        goto cleanup;
    }
    result.info = setup_info != 0 ? (int64_t)setup_info : (int64_t)info;
    for (i = 0; i < (size_t)input.rows; ++i) {
        if (!isfinite(solution[i])) fail("pdgssvx returned a non-finite solution");
    }
    result.status = "success";
    result.solution_length = (int64_t)input.rows;
    result.has_solve_metrics = 1;
    result.forward_error = forward_error;
    result.backward_error = backward_error;
    write_npy(args.solution, solution, (size_t)input.rows);
    write_result(&args, &result);

cleanup:
    if (factor_l.Store != NULL) Destroy_SuperNode_SCP(&factor_l);
    if (factor_u.Store != NULL) Destroy_CompCol_NCP(&factor_u);
    if (matrix.Store != NULL) Destroy_CompCol_Matrix(&matrix);
    if (rhs_matrix.Store != NULL) Destroy_SuperMatrix_Store(&rhs_matrix);
    if (solution_matrix.Store != NULL) Destroy_SuperMatrix_Store(&solution_matrix);
    SUPERLU_FREE(input.values);
    SUPERLU_FREE(input.row_indices);
    SUPERLU_FREE(input.column_pointers);
    SUPERLU_FREE(input.rhs);
    SUPERLU_FREE(solution);
    SUPERLU_FREE(perm_r);
    SUPERLU_FREE(perm_c);
    SUPERLU_FREE(options.etree);
    SUPERLU_FREE(options.colcnt_h);
    SUPERLU_FREE(options.part_super_h);
    SUPERLU_FREE(row_scale);
    SUPERLU_FREE(column_scale);
    return 0;
}

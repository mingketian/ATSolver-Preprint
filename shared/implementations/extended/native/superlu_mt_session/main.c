#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
/* getrusage's ru_maxrss is a BSD extension that _POSIX_C_SOURCE hides on Darwin. */
#define _DARWIN_C_SOURCE 1
#endif

#include <slu_mt_ddefs.h>
#include <colamd.h>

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
#error "AutoPCG session requires the pinned 32-bit SuperLU_MT build"
#endif

#ifndef AUTOPCG_SESSION_SOURCE_SHA256
#define AUTOPCG_SESSION_SOURCE_SHA256 "unknown"
#endif
#ifndef AUTOPCG_SESSION_RECIPE_SHA256
#define AUTOPCG_SESSION_RECIPE_SHA256 "unknown"
#endif

#define FRAME_VERSION 1U
#define FRAME_HEADER_BYTES 72U
#define BUILD_PAYLOAD_BYTES 40U
#define SOLVE_PREFIX_BYTES 16U
#define BLOCK_RESULT_PREFIX_BYTES 80U
#define MAX_CONTROL_PAYLOAD_BYTES 4096U
#define MAX_TUNING_VALUE 1024U

static const unsigned char MATRIX_MAGIC[16] = {
    'A','U','T','O','P','C','G','S','L','U','M','T','M','A','0','1'};
static const unsigned char FRAME_MAGIC[8] = {'A','P','S','L','U','S','E','1'};
static const unsigned char START_GATE_BYTE = 0xa5U;

enum CommandType {
    COMMAND_SETUP = 1,
    COMMAND_SOLVE_BLOCK = 2,
    COMMAND_DROP = 3,
    COMMAND_CLOSE = 4
};

enum EventType {
    EVENT_HELLO = 101,
    EVENT_PHASE = 102,
    EVENT_SETUP_RESULT = 103,
    EVENT_BLOCK_RESULT = 104,
    EVENT_DROPPED = 105,
    EVENT_CLOSED = 106,
    EVENT_ERROR = 199
};

enum SetupOperation {
    SETUP_BUILD = 0,
    SETUP_REUSE = 1,
    SETUP_REBUILD = 2
};

enum NativeStatus {
    STATUS_SUCCESS = 0,
    STATUS_SINGULAR = 1,
    STATUS_MEMORY_FAILURE = 2
};

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    unsigned char buffer[64];
    size_t buffer_size;
} Sha256;

typedef struct {
    uint32_t type;
    uint64_t sequence;
    uint64_t payload_size;
    unsigned char *payload;
} Frame;

typedef struct {
    int matrix_fd;
    int command_fd;
    int event_fd;
    int_t threads;
} Args;

typedef struct {
    int_t n;
    int_t nnz;
    int_t *column_pointers;
    int_t *row_indices;
    double *original_values;
    double *working_values;
} MatrixData;

typedef struct {
    uint32_t ordering;
    int equilibration;
    int symmetric_mode;
    int_t panel_size;
    int_t relax;
    double pivot_threshold;
} SetupConfig;

typedef struct {
    MatrixData input;
    SuperMatrix matrix;
    SuperMatrix factor_l;
    SuperMatrix factor_u;
    superlumt_options_t options;
    superlu_memusage_t memory_usage;
    int_t *perm_r;
    int_t *perm_c;
    double *row_scale;
    double *column_scale;
    equed_t equed;
    SetupConfig config;
    int active;
    uint64_t generation;
    int_t setup_info;
    double setup_time_sec;
    double reciprocal_pivot_growth;
    double reciprocal_condition_number;
    int_t threads;
} SessionState;

static void fatal(const char *message) {
    fprintf(stderr, "autopcg-superlu-mt-session: %s\n", message);
    exit(2);
}

static void fatal_errno(const char *message) {
    fprintf(stderr, "autopcg-superlu-mt-session: %s: %s\n", message,
            strerror(errno));
    exit(2);
}

static uint32_t rotate_right(uint32_t value, uint32_t count) {
    return (value >> count) | (value << (32U - count));
}

static void sha256_transform(Sha256 *context, const unsigned char block[64]) {
    static const uint32_t constants[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,
        0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,
        0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,
        0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,
        0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,
        0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,
        0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,
        0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,
        0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
    uint32_t words[64];
    uint32_t a, b, c, d, e, f, g, h;
    size_t i;
    for (i = 0; i < 16U; ++i) {
        size_t offset = i * 4U;
        words[i] = ((uint32_t)block[offset] << 24U) |
                   ((uint32_t)block[offset + 1U] << 16U) |
                   ((uint32_t)block[offset + 2U] << 8U) |
                   (uint32_t)block[offset + 3U];
    }
    for (i = 16U; i < 64U; ++i) {
        uint32_t x = words[i - 15U];
        uint32_t y = words[i - 2U];
        uint32_t s0 = rotate_right(x, 7U) ^ rotate_right(x, 18U) ^ (x >> 3U);
        uint32_t s1 = rotate_right(y, 17U) ^ rotate_right(y, 19U) ^ (y >> 10U);
        words[i] = words[i - 16U] + s0 + words[i - 7U] + s1;
    }
    a=context->state[0]; b=context->state[1]; c=context->state[2];
    d=context->state[3]; e=context->state[4]; f=context->state[5];
    g=context->state[6]; h=context->state[7];
    for (i = 0; i < 64U; ++i) {
        uint32_t s1 = rotate_right(e,6U)^rotate_right(e,11U)^rotate_right(e,25U);
        uint32_t choice = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + choice + constants[i] + words[i];
        uint32_t s0 = rotate_right(a,2U)^rotate_right(a,13U)^rotate_right(a,22U);
        uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + majority;
        h=g; g=f; f=e; e=d+temp1; d=c; c=b; b=a; a=temp1+temp2;
    }
    context->state[0]+=a; context->state[1]+=b; context->state[2]+=c;
    context->state[3]+=d; context->state[4]+=e; context->state[5]+=f;
    context->state[6]+=g; context->state[7]+=h;
}

static void sha256_init(Sha256 *context) {
    static const uint32_t initial[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
    memcpy(context->state, initial, sizeof(initial));
    context->bit_count = 0U;
    context->buffer_size = 0U;
}

static void sha256_update(Sha256 *context, const void *data_value, size_t size) {
    const unsigned char *data = (const unsigned char *)data_value;
    size_t offset = 0U;
    if (size > (UINT64_MAX - context->bit_count) / 8U) fatal("SHA-256 input too large");
    context->bit_count += (uint64_t)size * 8U;
    while (offset < size) {
        size_t available = 64U - context->buffer_size;
        size_t take = size - offset < available ? size - offset : available;
        memcpy(context->buffer + context->buffer_size, data + offset, take);
        context->buffer_size += take;
        offset += take;
        if (context->buffer_size == 64U) {
            sha256_transform(context, context->buffer);
            context->buffer_size = 0U;
        }
    }
}

static void sha256_final(Sha256 *context, unsigned char output[32]) {
    size_t i;
    context->buffer[context->buffer_size++] = 0x80U;
    if (context->buffer_size > 56U) {
        memset(context->buffer + context->buffer_size, 0, 64U - context->buffer_size);
        sha256_transform(context, context->buffer);
        context->buffer_size = 0U;
    }
    memset(context->buffer + context->buffer_size, 0, 56U - context->buffer_size);
    for (i = 0; i < 8U; ++i) {
        context->buffer[63U - i] = (unsigned char)(context->bit_count >> (8U * i));
    }
    sha256_transform(context, context->buffer);
    for (i = 0; i < 8U; ++i) {
        output[i*4U]=(unsigned char)(context->state[i]>>24U);
        output[i*4U+1U]=(unsigned char)(context->state[i]>>16U);
        output[i*4U+2U]=(unsigned char)(context->state[i]>>8U);
        output[i*4U+3U]=(unsigned char)context->state[i];
    }
}

static uint32_t get_u32(const unsigned char *buffer) {
    return (uint32_t)buffer[0] | ((uint32_t)buffer[1] << 8U) |
           ((uint32_t)buffer[2] << 16U) | ((uint32_t)buffer[3] << 24U);
}

static uint64_t get_u64(const unsigned char *buffer) {
    uint64_t value = 0U;
    size_t i;
    for (i = 0; i < 8U; ++i) value |= (uint64_t)buffer[i] << (8U*i);
    return value;
}

static double get_f64(const unsigned char *buffer) {
    uint64_t bits = get_u64(buffer);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void put_u32(unsigned char *buffer, uint32_t value) {
    size_t i;
    for (i = 0; i < 4U; ++i) buffer[i]=(unsigned char)(value>>(8U*i));
}

static void put_i32(unsigned char *buffer, int32_t value) {
    put_u32(buffer, (uint32_t)value);
}

static void put_u64(unsigned char *buffer, uint64_t value) {
    size_t i;
    for (i = 0; i < 8U; ++i) buffer[i]=(unsigned char)(value>>(8U*i));
}

static void put_f64(unsigned char *buffer, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    put_u64(buffer, bits);
}

static void read_full(int fd, void *destination, size_t size) {
    unsigned char *cursor=(unsigned char *)destination;
    size_t complete=0U;
    while (complete<size) {
        ssize_t got=read(fd,cursor+complete,size-complete);
        if (got==0) fatal("unexpected EOF on control channel");
        if (got<0) {
            if (errno==EINTR) continue;
            fatal_errno("control-channel read failed");
        }
        complete+=(size_t)got;
    }
}

static void write_full(int fd, const void *source, size_t size) {
    const unsigned char *cursor=(const unsigned char *)source;
    size_t complete=0U;
    while (complete<size) {
        ssize_t wrote=write(fd,cursor+complete,size-complete);
        if (wrote<0) {
            if (errno==EINTR) continue;
            fatal_errno("event-channel write failed");
        }
        complete+=(size_t)wrote;
    }
}

static int host_is_little_endian(void) {
    const uint16_t value=1U;
    return *((const unsigned char *)&value)==1U;
}

static Frame read_frame(int fd) {
    unsigned char header[FRAME_HEADER_BYTES];
    unsigned char expected_digest[32];
    unsigned char actual_digest[32];
    Sha256 digest;
    Frame frame;
    memset(&frame,0,sizeof(frame));
    read_full(fd,header,sizeof(header));
    if (memcmp(header,FRAME_MAGIC,sizeof(FRAME_MAGIC))!=0 ||
        get_u32(header+8U)!=FRAME_VERSION || get_u32(header+36U)!=0U) {
        fatal("invalid control frame header");
    }
    frame.type=get_u32(header+12U);
    frame.sequence=get_u64(header+16U);
    frame.payload_size=get_u64(header+24U);
    if (get_u32(header+32U)!=0U || frame.payload_size>(uint64_t)SIZE_MAX) {
        fatal("unsupported control frame flags or length");
    }
    memcpy(expected_digest,header+40U,32U);
    if (frame.payload_size>0U) {
        frame.payload=(unsigned char *)malloc((size_t)frame.payload_size);
        if (frame.payload==NULL) fatal("cannot allocate control frame");
        read_full(fd,frame.payload,(size_t)frame.payload_size);
    }
    sha256_init(&digest);
    sha256_update(&digest,frame.payload,(size_t)frame.payload_size);
    sha256_final(&digest,actual_digest);
    if (memcmp(expected_digest,actual_digest,32U)!=0) fatal("control frame SHA-256 mismatch");
    return frame;
}

typedef struct { const void *data; size_t size; } Part;

static void write_frame(int fd, uint32_t type, uint64_t sequence,
                        const Part *parts, size_t part_count) {
    unsigned char header[FRAME_HEADER_BYTES];
    unsigned char digest_bytes[32];
    Sha256 digest;
    uint64_t payload_size=0U;
    size_t i;
    memset(header,0,sizeof(header));
    sha256_init(&digest);
    for (i=0U;i<part_count;++i) {
        if ((uint64_t)parts[i].size>UINT64_MAX-payload_size) fatal("event frame too large");
        payload_size+=(uint64_t)parts[i].size;
        sha256_update(&digest,parts[i].data,parts[i].size);
    }
    sha256_final(&digest,digest_bytes);
    memcpy(header,FRAME_MAGIC,sizeof(FRAME_MAGIC));
    put_u32(header+8U,FRAME_VERSION);
    put_u32(header+12U,type);
    put_u64(header+16U,sequence);
    put_u64(header+24U,payload_size);
    put_u32(header+32U,0U);
    put_u32(header+36U,0U);
    memcpy(header+40U,digest_bytes,32U);
    write_full(fd,header,sizeof(header));
    for (i=0U;i<part_count;++i) write_full(fd,parts[i].data,parts[i].size);
}

static void write_json_event(int fd, uint32_t type, uint64_t sequence,
                             const char *json) {
    Part part={json,strlen(json)};
    write_frame(fd,type,sequence,&part,1U);
}

static int parse_fd(const char *text, const char *label) {
    char *end=NULL;
    long value;
    errno=0;
    value=strtol(text,&end,10);
    if (errno!=0 || end==text || *end!='\0' || value<0 || value>INT_MAX) {
        fprintf(stderr,"autopcg-superlu-mt-session: invalid %s\n",label);
        exit(2);
    }
    return (int)value;
}

static int_t parse_threads(const char *text) {
    int value=parse_fd(text,"--threads");
    if (value<1 || value>1024) fatal("--threads must be in [1, 1024]");
    return (int_t)value;
}

static Args parse_session_args(int argc, char **argv) {
    Args args;
    uint32_t seen=0U;
    int i;
    memset(&args,0,sizeof(args));
    if (argc!=10 || strcmp(argv[1],"--session")!=0) fatal("invalid session invocation");
    for (i=2;i<argc;i+=2) {
        const char *key=argv[i];
        const char *value=argv[i+1];
        uint32_t bit=0U;
        if (strcmp(key,"--matrix-fd")==0) { bit=1U; args.matrix_fd=parse_fd(value,key); }
        else if (strcmp(key,"--command-fd")==0) { bit=2U; args.command_fd=parse_fd(value,key); }
        else if (strcmp(key,"--event-fd")==0) { bit=4U; args.event_fd=parse_fd(value,key); }
        else if (strcmp(key,"--threads")==0) { bit=8U; args.threads=parse_threads(value); }
        else fatal("unknown session option");
        if ((seen&bit)!=0U) fatal("duplicate session option");
        seen|=bit;
    }
    if (seen!=15U) fatal("all session options are required");
    if (args.command_fd==args.event_fd || args.matrix_fd==args.command_fd ||
        args.matrix_fd==args.event_fd) fatal("session descriptors must be distinct");
    return args;
}

static int validate_openmp_threads(int_t requested) {
    const char *text=getenv("OMP_NUM_THREADS");
    int observed=0;
    if (text==NULL || parse_threads(text)!=requested) fatal("OMP_NUM_THREADS must match --threads");
    omp_set_dynamic(0);
    omp_set_num_threads((int)requested);
#pragma omp parallel num_threads(requested)
    {
#pragma omp single
        observed=omp_get_num_threads();
    }
    if (observed!=(int)requested) fatal("OpenMP team probe disagrees with --threads");
    return observed;
}

static uint64_t checked_add_u64(uint64_t left, uint64_t right) {
    if (right>UINT64_MAX-left) fatal("wire-size addition overflow");
    return left+right;
}

static uint64_t checked_mul_u64(uint64_t left, uint64_t right) {
    if (left!=0U && right>UINT64_MAX/left) fatal("wire-size multiplication overflow");
    return left*right;
}

static MatrixData read_matrix(int fd) {
    MatrixData matrix;
    struct stat info;
    unsigned char header[32];
    uint64_t n64,nnz64,expected;
    size_t i;
    int64_t encoded;
    memset(&matrix,0,sizeof(matrix));
    if (!host_is_little_endian()) fatal("session requires a little-endian host");
    if (fstat(fd,&info)!=0) fatal_errno("cannot stat matrix descriptor");
    if (!S_ISREG(info.st_mode) || info.st_size<0) fatal("matrix descriptor must name a regular file");
    if (lseek(fd,0,SEEK_SET)<0) fatal_errno("cannot rewind matrix descriptor");
    read_full(fd,header,sizeof(header));
    if (memcmp(header,MATRIX_MAGIC,sizeof(MATRIX_MAGIC))!=0) fatal("unsupported matrix wire schema");
    n64=get_u64(header+16U);
    nnz64=get_u64(header+24U);
    if (n64<1U || n64>(uint64_t)INT_MAX || nnz64<1U ||
        nnz64>(uint64_t)(INT_MAX/50)) fatal("matrix exceeds audited 32-bit SuperLU_MT bounds");
    if (n64>(uint64_t)((INT_MAX-5)/9) || 3U*n64+2U>(uint64_t)INT_MAX) {
        fatal("matrix row count exceeds audited upstream arithmetic bounds");
    }
    expected=32U;
    expected=checked_add_u64(expected,checked_mul_u64(n64+1U,8U));
    expected=checked_add_u64(expected,checked_mul_u64(nnz64,16U));
    if ((uint64_t)info.st_size!=expected) fatal("matrix descriptor size disagrees with header");
    matrix.n=(int_t)n64;
    matrix.nnz=(int_t)nnz64;
    matrix.column_pointers=(int_t *)malloc((size_t)(n64+1U)*sizeof(int_t));
    matrix.row_indices=(int_t *)malloc((size_t)nnz64*sizeof(int_t));
    matrix.original_values=(double *)malloc((size_t)nnz64*sizeof(double));
    matrix.working_values=(double *)malloc((size_t)nnz64*sizeof(double));
    if (matrix.column_pointers==NULL || matrix.row_indices==NULL ||
        matrix.original_values==NULL || matrix.working_values==NULL) fatal("cannot allocate matrix arrays");
    for (i=0U;i<(size_t)n64+1U;++i) {
        unsigned char bytes[8];
        read_full(fd,bytes,8U);
        encoded=(int64_t)get_u64(bytes);
        if (encoded<0 || (uint64_t)encoded>nnz64) fatal("CSC pointer out of range");
        matrix.column_pointers[i]=(int_t)encoded;
    }
    for (i=0U;i<(size_t)nnz64;++i) {
        unsigned char bytes[8];
        read_full(fd,bytes,8U);
        encoded=(int64_t)get_u64(bytes);
        if (encoded<0 || (uint64_t)encoded>=n64) fatal("CSC row index out of range");
        matrix.row_indices[i]=(int_t)encoded;
    }
    read_full(fd,matrix.original_values,(size_t)nnz64*sizeof(double));
    if (matrix.column_pointers[0]!=0 || matrix.column_pointers[n64]!=matrix.nnz) {
        fatal("CSC endpoints disagree with nnz");
    }
    for (i=0U;i<(size_t)n64;++i) {
        int_t cursor;
        if (matrix.column_pointers[i]>matrix.column_pointers[i+1U]) fatal("CSC pointers are not monotone");
        for (cursor=matrix.column_pointers[i]+1;cursor<matrix.column_pointers[i+1U];++cursor) {
            if (matrix.row_indices[cursor-1]>=matrix.row_indices[cursor]) fatal("CSC row indices are not strictly sorted");
        }
    }
    for (i=0U;i<(size_t)nnz64;++i) {
        if (!isfinite(matrix.original_values[i]) || matrix.original_values[i]==0.0) {
            fatal("matrix contains a zero or non-finite stored value");
        }
    }
    memcpy(matrix.working_values,matrix.original_values,(size_t)nnz64*sizeof(double));
    return matrix;
}

static double monotonic_seconds(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC,&value)!=0) fatal_errno("clock_gettime failed");
    return (double)value.tv_sec+(double)value.tv_nsec*1.0e-9;
}

static uint64_t peak_rss_bytes(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF,&usage)!=0 || usage.ru_maxrss<0) fatal("cannot measure peak RSS");
#if defined(__APPLE__)
    /* Darwin reports ru_maxrss in bytes; Linux reports kilobytes. */
    return (uint64_t)usage.ru_maxrss;
#else
    return (uint64_t)usage.ru_maxrss*1024U;
#endif
}

static int same_config(const SetupConfig *left, const SetupConfig *right) {
    return left->ordering==right->ordering && left->equilibration==right->equilibration &&
           left->symmetric_mode==right->symmetric_mode && left->panel_size==right->panel_size &&
           left->relax==right->relax && left->pivot_threshold==right->pivot_threshold;
}

static SetupConfig parse_setup_config(const unsigned char *payload, uint32_t *operation) {
    SetupConfig config;
    *operation=get_u32(payload);
    config.ordering=get_u32(payload+4U);
    config.equilibration=(int)get_u32(payload+8U);
    config.symmetric_mode=(int)get_u32(payload+12U);
    config.panel_size=(int_t)get_u32(payload+16U);
    config.relax=(int_t)get_u32(payload+20U);
    config.pivot_threshold=get_f64(payload+32U);
    if (*operation>SETUP_REBUILD || config.ordering>3U ||
        (config.equilibration!=0 && config.equilibration!=1) ||
        (config.symmetric_mode!=0 && config.symmetric_mode!=1) ||
        config.panel_size<1 || config.panel_size>(int_t)MAX_TUNING_VALUE ||
        config.relax<1 || config.relax>(int_t)MAX_TUNING_VALUE ||
        !isfinite(config.pivot_threshold) || config.pivot_threshold<0.0 ||
        config.pivot_threshold>1.0 || get_u32(payload+24U)!=0U ||
        get_u32(payload+28U)!=0U) fatal("invalid setup payload");
    return config;
}

static void validate_setup_arithmetic(const SessionState *state, const SetupConfig *config) {
    uint64_t n=(uint64_t)state->input.n;
    uint64_t p=(uint64_t)config->panel_size;
    uint64_t np=checked_mul_u64(n,p);
    uint64_t integer_elements=checked_mul_u64(checked_add_u64(checked_mul_u64(2U,p),8U),n);
    uint64_t temp_elements=checked_add_u64(np,
        checked_mul_u64(400U,p)>checked_mul_u64(2U,n) ? checked_mul_u64(400U,p) : checked_mul_u64(2U,n));
    uint64_t integer_bytes=checked_mul_u64(integer_elements,4U);
    uint64_t double_bytes=checked_mul_u64(temp_elements,8U);
    uint64_t global_bytes=checked_mul_u64(checked_mul_u64(14U,n),4U);
    uint64_t total_workspace=checked_add_u64(global_bytes,
        checked_mul_u64((uint64_t)state->threads,
                        checked_add_u64(integer_bytes,double_bytes)));
    if (np>(uint64_t)INT_MAX || integer_bytes>(uint64_t)INT_MAX ||
        double_bytes>(uint64_t)INT_MAX || global_bytes>(uint64_t)INT_MAX ||
        total_workspace>(uint64_t)INT_MAX) {
        fatal("setup parameters overflow pinned SuperLU_MT work-size arithmetic");
    }
    if (config->ordering==1U) {
        uint64_t *row_degrees=(uint64_t *)calloc((size_t)n,sizeof(uint64_t));
        uint64_t ata_bound=0U;
        int_t cursor;
        if (row_degrees==NULL) fatal("cannot allocate MMD_ATA audit workspace");
        for (cursor=0;cursor<state->input.nnz;++cursor) {
            uint64_t row=(uint64_t)state->input.row_indices[cursor];
            row_degrees[row]=checked_add_u64(row_degrees[row],1U);
        }
        for (cursor=0;cursor<state->input.n;++cursor) {
            ata_bound=checked_add_u64(ata_bound,
                checked_mul_u64(row_degrees[cursor],row_degrees[cursor]));
        }
        free(row_degrees);
        if (ata_bound>(uint64_t)INT_MAX) {
            fatal("MMD_ATA structural upper bound exceeds 32-bit int_t");
        }
    }
    if (config->ordering==2U && checked_mul_u64((uint64_t)state->input.nnz,2U)>(uint64_t)INT_MAX) {
        fatal("MMD_AT_PLUS_A structural upper bound exceeds 32-bit int_t");
    }
    if (config->ordering==3U) {
        size_t recommended=COLAMD_recommended(state->input.nnz,state->input.n,state->input.n);
        if (recommended==0U || recommended>=(size_t)INT_MAX) fatal("COLAMD workspace exceeds 32-bit int_t");
    }
}

static colperm_t ordering_value(uint32_t ordering) {
    if (ordering==0U) return NATURAL;
    if (ordering==1U) return MMD_ATA;
    if (ordering==2U) return MMD_AT_PLUS_A;
    return COLAMD;
}

static void drop_setup(SessionState *state) {
    if (state->factor_l.Store!=NULL) Destroy_SuperNode_SCP(&state->factor_l);
    if (state->factor_u.Store!=NULL) Destroy_CompCol_NCP(&state->factor_u);
    memset(&state->factor_l,0,sizeof(state->factor_l));
    memset(&state->factor_u,0,sizeof(state->factor_u));
    SUPERLU_FREE(state->perm_r); state->perm_r=NULL;
    SUPERLU_FREE(state->perm_c); state->perm_c=NULL;
    SUPERLU_FREE(state->row_scale); state->row_scale=NULL;
    SUPERLU_FREE(state->column_scale); state->column_scale=NULL;
    SUPERLU_FREE(state->options.etree); state->options.etree=NULL;
    SUPERLU_FREE(state->options.colcnt_h); state->options.colcnt_h=NULL;
    SUPERLU_FREE(state->options.part_super_h); state->options.part_super_h=NULL;
    state->active=0;
}

static const char *status_name(int_t info, int_t n) {
    if (info>0 && info<=n) return "singular";
    if (info>n+1) return "memory_failure";
    return "success";
}

static void emit_phase(int fd, uint64_t sequence, uint32_t phase,
                       uint64_t generation, uint64_t rhs_start, uint32_t count) {
    unsigned char payload[32];
    Part part;
    memset(payload,0,sizeof(payload));
    put_u32(payload,phase);
    put_u64(payload+8U,generation);
    put_u64(payload+16U,rhs_start);
    put_u32(payload+24U,count);
    part.data=payload; part.size=sizeof(payload);
    write_frame(fd,EVENT_PHASE,sequence,&part,1U);
}

static void emit_setup_result(int fd, uint64_t sequence, const SessionState *state,
                              const char *operation, const char *status) {
    char json[1024];
    int length=snprintf(json,sizeof(json),
        "{\"factor_memory_bytes\":%.17g,\"factor_nnz_l\":%" PRId64
        ",\"factor_nnz_l_plus_u\":%" PRId64 ",\"factor_nnz_u\":%" PRId64
        ",\"fill_ratio\":%.17g,\"generation\":%" PRIu64
        ",\"info\":%" PRId64 ",\"memory_expansions\":%" PRId64
        ",\"operation\":\"%s\",\"peak_rss_bytes\":%" PRIu64
        ",\"reciprocal_condition_number\":%.17g"
        ",\"reciprocal_pivot_growth\":%.17g,\"setup_time_sec\":%.17g"
        ",\"status\":\"%s\",\"total_memory_bytes\":%.17g}",
        state->active ? (double)state->memory_usage.for_lu : 0.0,
        state->active ? (int64_t)((SCPformat *)state->factor_l.Store)->nnz : 0,
        state->active ? (int64_t)((SCPformat *)state->factor_l.Store)->nnz+
            (int64_t)((NCPformat *)state->factor_u.Store)->nnz-state->input.n : 0,
        state->active ? (int64_t)((NCPformat *)state->factor_u.Store)->nnz : 0,
        state->active ? ((double)((SCPformat *)state->factor_l.Store)->nnz+
            (double)((NCPformat *)state->factor_u.Store)->nnz-(double)state->input.n)/
            (double)state->input.nnz : 0.0,
        state->generation,(int64_t)state->setup_info,
        state->active ? (int64_t)state->memory_usage.expansions : 0,
        operation,peak_rss_bytes(),state->reciprocal_condition_number,
        state->reciprocal_pivot_growth,state->setup_time_sec,status,
        state->active ? (double)state->memory_usage.total_needed : 0.0);
    if (length<0 || (size_t)length>=sizeof(json)) fatal("setup result JSON overflow");
    write_json_event(fd,EVENT_SETUP_RESULT,sequence,json);
}

static void build_setup(SessionState *state, const SetupConfig *config,
                        uint64_t sequence, int event_fd, const char *operation) {
    SuperMatrix rhs={0},solution={0};
    double dummy_rhs=0.0,dummy_solution=0.0,dummy_ferr=0.0,dummy_berr=0.0;
    double start;
    int_t info=0;
    validate_setup_arithmetic(state,config);
    drop_setup(state);
    memcpy(state->input.working_values,state->input.original_values,
           (size_t)state->input.nnz*sizeof(double));
    state->perm_r=intMalloc(state->input.n);
    state->perm_c=intMalloc(state->input.n);
    state->row_scale=doubleMalloc(state->input.n);
    state->column_scale=doubleMalloc(state->input.n);
    if (state->perm_r==NULL || state->perm_c==NULL || state->row_scale==NULL ||
        state->column_scale==NULL) fatal("cannot allocate setup arrays");
    memset(&state->options,0,sizeof(state->options));
    state->options.nprocs=state->threads;
    state->options.fact=config->equilibration ? EQUILIBRATE : DOFACT;
    state->options.trans=NOTRANS;
    state->options.refact=NO;
    state->options.panel_size=config->panel_size;
    state->options.relax=config->relax;
    state->options.diag_pivot_thresh=config->pivot_threshold;
    state->options.drop_tol=0.0;
    state->options.ColPerm=ordering_value(config->ordering);
    state->options.usepr=NO;
    state->options.SymmetricMode=config->symmetric_mode ? YES : NO;
    state->options.PrintStat=NO;
    state->options.perm_c=state->perm_c;
    state->options.perm_r=state->perm_r;
    state->options.work=NULL;
    state->options.lwork=0;
    state->options.etree=intMalloc(state->input.n);
    state->options.colcnt_h=intMalloc(state->input.n);
    state->options.part_super_h=intMalloc(state->input.n);
    if (state->options.etree==NULL || state->options.colcnt_h==NULL ||
        state->options.part_super_h==NULL) fatal("cannot allocate symbolic arrays");
    state->equed=NOEQUIL;
    memset(&state->memory_usage,0,sizeof(state->memory_usage));
    dCreate_Dense_Matrix(&rhs,state->input.n,0,&dummy_rhs,state->input.n,SLU_DN,SLU_D,SLU_GE);
    dCreate_Dense_Matrix(&solution,state->input.n,0,&dummy_solution,state->input.n,SLU_DN,SLU_D,SLU_GE);
    emit_phase(event_fd,sequence,1U,state->generation+1U,0U,0U);
    start=monotonic_seconds();
    get_perm_c((int_t)ordering_value(config->ordering),&state->matrix,state->perm_c);
    pdgssvx(state->options.nprocs,&state->options,&state->matrix,state->perm_c,
            state->perm_r,&state->equed,state->row_scale,state->column_scale,
            &state->factor_l,&state->factor_u,&rhs,&solution,
            &state->reciprocal_pivot_growth,&state->reciprocal_condition_number,
            &dummy_ferr,&dummy_berr,&state->memory_usage,&info);
    state->setup_time_sec=monotonic_seconds()-start;
    state->setup_info=info;
    state->generation+=1U;
    state->config=*config;
    Destroy_SuperMatrix_Store(&rhs);
    Destroy_SuperMatrix_Store(&solution);
    if (info<0) fatal("pdgssvx rejected an internally validated setup");
    state->active=(info==0 || info==state->input.n+1) &&
                  state->factor_l.Store!=NULL && state->factor_u.Store!=NULL;
    emit_setup_result(event_fd,sequence,state,operation,status_name(info,state->input.n));
    if (!state->active) drop_setup(state);
}

static void handle_setup(SessionState *state, const Frame *frame, int event_fd) {
    uint32_t operation;
    SetupConfig config;
    if (frame->payload_size!=BUILD_PAYLOAD_BYTES) fatal("setup frame has wrong length");
    config=parse_setup_config(frame->payload,&operation);
    if (operation==SETUP_REUSE) {
        if (!state->active || !same_config(&state->config,&config)) fatal("invalid setup reuse request");
        state->setup_time_sec=0.0;
        emit_setup_result(event_fd,frame->sequence,state,"reuse","success");
        return;
    }
    if (operation==SETUP_BUILD && state->active) fatal("build requires no active setup");
    build_setup(state,&config,frame->sequence,event_fd,
                operation==SETUP_REBUILD ? "rebuild" : "build");
}

static uint32_t block_status_code(int_t info, int_t n) {
    if (info>0 && info<=n) return STATUS_SINGULAR;
    if (info>n+1) return STATUS_MEMORY_FAILURE;
    return STATUS_SUCCESS;
}

static void handle_solve(SessionState *state, const Frame *frame, int event_fd) {
    uint64_t rhs_start,nrhs64,elements,expected,solution_count=0U;
    int_t nrhs,info=0;
    double *rhs_values,*solution_values=NULL,*ferr=NULL,*berr=NULL;
    SuperMatrix rhs={0},solution={0};
    double rpg=0.0,rcond=0.0,start,elapsed;
    superlu_memusage_t memory_usage;
    unsigned char prefix[BLOCK_RESULT_PREFIX_BYTES];
    Part parts[4];
    uint32_t status;
    size_t i;
    if (!state->active) fatal("solve requires an active setup");
    if (frame->payload_size<SOLVE_PREFIX_BYTES) fatal("solve frame is truncated");
    rhs_start=get_u64(frame->payload);
    nrhs64=(uint64_t)get_u32(frame->payload+8U);
    if (get_u32(frame->payload+12U)!=0U || nrhs64<1U || nrhs64>(uint64_t)INT_MAX) {
        fatal("invalid solve block header");
    }
    elements=checked_mul_u64((uint64_t)state->input.n,nrhs64);
    if (elements>(uint64_t)INT_MAX) fatal("n*block_nrhs exceeds audited dgstrs bound");
    expected=checked_add_u64(SOLVE_PREFIX_BYTES,checked_mul_u64(elements,8U));
    if (frame->payload_size!=expected) fatal("solve frame length disagrees with dimensions");
    nrhs=(int_t)nrhs64;
    rhs_values=(double *)(void *)(frame->payload+SOLVE_PREFIX_BYTES);
    for (i=0U;i<(size_t)elements;++i) if (!isfinite(rhs_values[i])) fatal("RHS block contains a non-finite value");
    solution_values=(double *)calloc((size_t)elements,sizeof(double));
    ferr=(double *)calloc((size_t)nrhs,sizeof(double));
    berr=(double *)calloc((size_t)nrhs,sizeof(double));
    if (solution_values==NULL || ferr==NULL || berr==NULL) fatal("cannot allocate block solve arrays");
    dCreate_Dense_Matrix(&rhs,state->input.n,nrhs,rhs_values,state->input.n,SLU_DN,SLU_D,SLU_GE);
    dCreate_Dense_Matrix(&solution,state->input.n,nrhs,solution_values,state->input.n,SLU_DN,SLU_D,SLU_GE);
    memset(&memory_usage,0,sizeof(memory_usage));
    state->options.fact=FACTORED;
    emit_phase(event_fd,frame->sequence,2U,state->generation,rhs_start,(uint32_t)nrhs);
    start=monotonic_seconds();
    pdgssvx(state->options.nprocs,&state->options,&state->matrix,state->perm_c,
            state->perm_r,&state->equed,state->row_scale,state->column_scale,
            &state->factor_l,&state->factor_u,&rhs,&solution,&rpg,&rcond,
            ferr,berr,&memory_usage,&info);
    elapsed=monotonic_seconds()-start;
    if (info<0) fatal("pdgssvx rejected an internally validated block solve");
    status=block_status_code(info,state->input.n);
    if (status==STATUS_SUCCESS) {
        solution_count=elements;
        /* Numerical validity is a per-column outcome.  Preserve every output
         * column and let the trusted verifier reject only the affected RHS;
         * one non-finite column must not erase valid neighbours in the same
         * native dense block. */
    }
    memset(prefix,0,sizeof(prefix));
    put_u32(prefix,status);
    put_i32(prefix+4U,(int32_t)info);
    put_u64(prefix+8U,state->generation);
    put_u64(prefix+16U,rhs_start);
    put_u32(prefix+24U,(uint32_t)nrhs);
    put_f64(prefix+32U,elapsed);
    put_u64(prefix+40U,peak_rss_bytes());
    put_f64(prefix+48U,rpg);
    put_f64(prefix+56U,rcond);
    put_u64(prefix+64U,status==STATUS_SUCCESS ? nrhs64 : 0U);
    put_u64(prefix+72U,solution_count);
    parts[0].data=prefix; parts[0].size=sizeof(prefix);
    parts[1].data=ferr; parts[1].size=status==STATUS_SUCCESS ? (size_t)nrhs*sizeof(double) : 0U;
    parts[2].data=berr; parts[2].size=status==STATUS_SUCCESS ? (size_t)nrhs*sizeof(double) : 0U;
    parts[3].data=solution_values; parts[3].size=status==STATUS_SUCCESS ? (size_t)elements*sizeof(double) : 0U;
    write_frame(event_fd,EVENT_BLOCK_RESULT,frame->sequence,parts,4U);
    Destroy_SuperMatrix_Store(&rhs);
    Destroy_SuperMatrix_Store(&solution);
    free(solution_values);
    free(ferr);
    free(berr);
}

static void print_identity(void) {
    printf("{\"blas_backend\":\"bundled-c-no-vendor-blas\","
           "\"index_width_bits\":32,\"openmp_version_macro\":%d,"
           "\"protocol_version\":%u,\"recipe_sha256\":\"%s\","
           "\"schema_version\":\"autopcg-superlu-mt-session-identity-v1\","
           "\"source_commit\":\"c6dfbd441ae7f9b82927e8903a39d79788a3131a\","
           "\"source_sha256\":\"%s\",\"superlu_mt_version\":\"4.0.0\","
           "\"threading_backend\":\"openmp\"}\n",
           _OPENMP,FRAME_VERSION,AUTOPCG_SESSION_RECIPE_SHA256,
           AUTOPCG_SESSION_SOURCE_SHA256);
}

static void cleanup_state(SessionState *state) {
    drop_setup(state);
    if (state->matrix.Store!=NULL) Destroy_SuperMatrix_Store(&state->matrix);
    free(state->input.column_pointers);
    free(state->input.row_indices);
    free(state->input.original_values);
    free(state->input.working_values);
}

int main(int argc, char **argv) {
    Args args;
    SessionState state;
    uint64_t expected_sequence=1U;
    int observed_threads;
    char hello[1024];
    void *zero_probe;
    unsigned char start_gate=0U;
    if (argc==2 && strcmp(argv[1],"--identity-json")==0) {
        print_identity();
        return 0;
    }
    args=parse_session_args(argc,argv);
    /* The parent releases this byte only after an optional cgroup/process-group
       guard has attached.  No matrix or solver allocation occurs before it. */
    read_full(args.command_fd,&start_gate,1U);
    if (start_gate!=START_GATE_BYTE) fatal("invalid session start gate");
    observed_threads=validate_openmp_threads(args.threads);
    zero_probe=malloc(0U);
    if (zero_probe==NULL) fatal("C allocator cannot support zero-RHS setup call");
    free(zero_probe);
    memset(&state,0,sizeof(state));
    state.threads=args.threads;
    state.input=read_matrix(args.matrix_fd);
    dCreate_CompCol_Matrix(&state.matrix,state.input.n,state.input.n,state.input.nnz,
        state.input.working_values,state.input.row_indices,state.input.column_pointers,
        SLU_NC,SLU_D,SLU_GE);
    {
        int length=snprintf(hello,sizeof(hello),
            "{\"blas_backend\":\"bundled-c-no-vendor-blas\","
            "\"index_width_bits\":32,\"n\":%" PRId64 ",\"nnz\":%" PRId64
            ",\"openmp_team_probe\":%d,\"openmp_version_macro\":%d,"
            "\"protocol_version\":%u,\"recipe_sha256\":\"%s\","
            "\"schema_version\":\"autopcg-superlu-mt-session-hello-v1\","
            "\"source_commit\":\"c6dfbd441ae7f9b82927e8903a39d79788a3131a\","
            "\"source_sha256\":\"%s\",\"superlu_mt_version\":\"4.0.0\","
            "\"threads_requested\":%" PRId64 ",\"threading_backend\":\"openmp\"}",
            (int64_t)state.input.n,(int64_t)state.input.nnz,observed_threads,_OPENMP,
            FRAME_VERSION,AUTOPCG_SESSION_RECIPE_SHA256,AUTOPCG_SESSION_SOURCE_SHA256,
            (int64_t)args.threads);
        if (length<0 || (size_t)length>=sizeof(hello)) fatal("hello JSON overflow");
    }
    write_json_event(args.event_fd,EVENT_HELLO,0U,hello);
    for (;;) {
        Frame frame=read_frame(args.command_fd);
        if (frame.sequence!=expected_sequence) fatal("control frame sequence is not strictly monotone");
        expected_sequence+=1U;
        if (frame.type==COMMAND_SETUP) handle_setup(&state,&frame,args.event_fd);
        else if (frame.type==COMMAND_SOLVE_BLOCK) handle_solve(&state,&frame,args.event_fd);
        else if (frame.type==COMMAND_DROP) {
            if (frame.payload_size!=0U) fatal("drop frame must be empty");
            drop_setup(&state);
            write_json_event(args.event_fd,EVENT_DROPPED,frame.sequence,
                "{\"status\":\"dropped\"}");
        } else if (frame.type==COMMAND_CLOSE) {
            if (frame.payload_size!=0U) fatal("close frame must be empty");
            write_json_event(args.event_fd,EVENT_CLOSED,frame.sequence,
                "{\"status\":\"closed\"}");
            free(frame.payload);
            break;
        } else fatal("unknown control frame type");
        free(frame.payload);
    }
    cleanup_state(&state);
    return 0;
}

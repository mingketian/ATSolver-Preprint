#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_krylov.h>
#include <HYPRE_parcsr_ls.h>
#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>
// HYPRE defines HYPRE_SEQUENTIAL when it is built without MPI; in that mode it
// typedefs MPI_Comm itself and never includes <mpi.h>.  Follow the same switch
// so this wrapper builds against either flavour of the pinned library.
#ifdef HYPRE_SEQUENTIAL
#ifndef MPI_COMM_WORLD
#define MPI_COMM_WORLD ((MPI_Comm)0)
#endif
#define MPI_THREAD_SINGLE 0
#define MPI_THREAD_FUNNELED 1
static inline int MPI_Initialized(int *flag) { *flag = 1; return 0; }
static inline int MPI_Init(int *, char ***) { return 0; }
static inline int MPI_Init_thread(int *, char ***, int required, int *provided) {
  *provided = required;
  return 0;
}
static inline int MPI_Finalize(void) { return 0; }
static inline int MPI_Comm_size(MPI_Comm, int *size) {
  *size = 1;
  return 0;
}
#else
#include <mpi.h>
#endif

// A serial build has no OpenMP runtime.  The wrapper uses these two probes only
// to assert that execution really is single-threaded, which is trivially true.
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_num_threads(void) { return 1; }
static inline int omp_get_max_threads(void) { return 1; }
static inline void omp_set_dynamic(int) {}
static inline void omp_set_num_threads(int) {}
#endif
#include <sys/resource.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#include "sha256.hpp"

#ifndef AUTOPCG_HYPRE_COMMIT
#define AUTOPCG_HYPRE_COMMIT "unknown"
#endif

namespace {

constexpr char kInputMagic[16] = {'A', 'U', 'T', 'O', 'P', 'C', 'G', 'H',
                                  'Y', 'P', 'N', 'A', 'T', '0', '1', '\0'};
constexpr const char* kNativeSchema = "autopcg-hypre-native-result-v1";
constexpr const char* kBackendVersion = "autopcg-hypre-native-backend-v1";
constexpr double kRhsNormFloor = 1.0e-30;

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (const unsigned char byte : value) {
    switch (byte) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (byte < 0x20U) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<unsigned int>(byte) << std::dec;
        } else {
          out << static_cast<char>(byte);
        }
    }
  }
  return out.str();
}

struct Args {
  std::string input;
  std::string result;
  std::string solution;
  std::string phase_file;
  std::string solver;
  std::string preconditioner;
  std::string initial_guess_policy;
  HYPRE_Int rhs_per_setup = 0;
  HYPRE_Int max_iter = 0;
  HYPRE_Int krylov_dim = 0;
  HYPRE_Int trusted_spd = 0;
  double rtol = -1.0;
  double atol = -1.0;
  double rhs_norm_floor = kRhsNormFloor;

  HYPRE_Int amg_coarsen_type = 10;
  HYPRE_Int amg_interp_type = 6;
  HYPRE_Int amg_restriction_type = 0;
  HYPRE_Int amg_p_max = 4;
  HYPRE_Int amg_agg_levels = 0;
  HYPRE_Int amg_relax_down = 13;
  HYPRE_Int amg_relax_up = 14;
  HYPRE_Int amg_relax_coarse = 9;
  HYPRE_Int amg_num_sweeps = 1;
  HYPRE_Int amg_max_levels = 25;
  double amg_strong_threshold = 0.25;
  double amg_trunc_factor = 0.0;

  HYPRE_Int ilu_type = 0;
  HYPRE_Int ilu_fill_level = 0;
  HYPRE_Int ilu_max_nnz_row = 200;
  HYPRE_Int ilu_reordering = 0;
  HYPRE_Int ilu_tri_solve = 1;
  HYPRE_Int ilu_lower_jacobi_iters = 5;
  HYPRE_Int ilu_upper_jacobi_iters = 5;
  HYPRE_Int ilu_schur_max_iter = 3;
  double ilu_drop_threshold = 1.0e-2;
  double ilu_nsh_drop_threshold = 1.0e-2;

  HYPRE_Int fsai_algo_type = 1;
  HYPRE_Int fsai_max_steps = 5;
  HYPRE_Int fsai_max_step_size = 3;
  HYPRE_Int fsai_max_nnz_row = 15;
  HYPRE_Int fsai_num_levels = 1;
  HYPRE_Int fsai_eig_max_iters = 5;
  double fsai_threshold = 1.0e-3;
  double fsai_kap_tolerance = 1.0e-3;
};

constexpr char kSessionFrameMagic[8] = {'A', 'P', 'H', 'Y', 'P', 'S', 'E', '5'};
constexpr char kSessionMatrixMagic[16] = {'A', 'U', 'T', 'O', 'P', 'C', 'G', 'H',
                                         'Y', 'P', 'M', 'A', 'T', '0', '5', '\0'};
constexpr char kRhsFrameMagic[8] = {'A', 'P', 'H', 'Y', 'P', 'R', 'H', '5'};
constexpr const char* kSessionMatrixSchema = "AUTOPCGHYPMAT05";
constexpr const char* kRhsTransportSchema = "autopcg-hypre-rhs-frame-v5";
constexpr std::uint32_t kSessionProtocolVersion = 5;
constexpr std::uint32_t kCommandBuild = 1;
constexpr std::uint32_t kCommandSolve = 2;
constexpr std::uint32_t kCommandAcknowledge = 3;
constexpr std::uint32_t kCommandDrop = 4;
constexpr std::uint32_t kCommandClose = 5;
constexpr std::uint32_t kCommandAdvanceMatrix = 6;
constexpr std::uint32_t kEventHello = 101;
constexpr std::uint32_t kEventBuildResult = 102;
constexpr std::uint32_t kEventSolveResult = 103;
constexpr std::uint32_t kEventAcknowledged = 104;
constexpr std::uint32_t kEventDropped = 105;
constexpr std::uint32_t kEventClosed = 106;
constexpr std::uint32_t kEventMatrixAdvanced = 107;
constexpr std::uint32_t kEventError = 199;
constexpr std::uint64_t kMaximumSessionCommandBytes = 1024 * 1024;

#pragma pack(push, 1)
struct SessionFrameHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t type;
  std::uint64_t sequence;
  std::uint64_t payload_size;
  unsigned char payload_sha256[32];
};

struct SessionMatrixHeader {
  char magic[16];
  std::uint32_t version;
  std::uint32_t reserved;
  std::uint64_t n;
  std::uint64_t nnz;
  unsigned char operator_sha256[32];
};

struct SolveCommandPayload {
  std::int64_t rhs_ordinal;
  std::int64_t initial_guess_source_rhs;
  std::uint64_t element_count;
  std::uint64_t payload_size;
  unsigned char rhs_sha256[32];
};

struct AdvanceMatrixCommandPayload {
  std::int64_t target_sequence_position;
  std::uint64_t n;
  std::uint64_t nnz;
  std::uint32_t reuse_preconditioner_setup;
  std::uint32_t recycle_dimension;
  unsigned char operator_sha256[32];
};

struct RhsFrameHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t reserved;
  std::int64_t rhs_ordinal;
  std::uint64_t element_count;
  std::uint64_t payload_size;
  unsigned char rhs_sha256[32];
};
#pragma pack(pop)
static_assert(sizeof(SessionFrameHeader) == 64, "session frame header drifted");
static_assert(sizeof(SessionMatrixHeader) == 72, "session matrix header drifted");
static_assert(sizeof(SolveCommandPayload) == 64, "solve command payload drifted");
static_assert(sizeof(AdvanceMatrixCommandPayload) == 64,
              "advance-matrix command payload drifted");
static_assert(sizeof(RhsFrameHeader) == 72, "RHS frame header drifted");

struct SessionStartup {
  HYPRE_Int input_fd = -1;
  HYPRE_Int matrix_fd = -1;
  HYPRE_Int rhs_fd = -1;
  HYPRE_Int command_fd = -1;
  HYPRE_Int event_fd = -1;
  HYPRE_Int gate_fd = -1;
  std::int64_t initial_sequence_position = 0;
  std::string phase_file;
};

long long parse_integer(const std::string& text, const char* label) {
  std::size_t consumed = 0;
  long long value = 0;
  try {
    value = std::stoll(text, &consumed, 10);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(label) + " must be an integer");
  }
  if (consumed != text.size()) {
    throw std::runtime_error(std::string(label) + " must be an integer");
  }
  return value;
}

HYPRE_Int parse_hypre_int(const std::string& text, const char* label) {
  const long long value = parse_integer(text, label);
  if (value < std::numeric_limits<HYPRE_Int>::min() ||
      value > std::numeric_limits<HYPRE_Int>::max()) {
    throw std::runtime_error(std::string(label) + " exceeds HYPRE_Int");
  }
  return static_cast<HYPRE_Int>(value);
}

bool one_of(HYPRE_Int value, std::initializer_list<HYPRE_Int> choices) {
  return std::find(choices.begin(), choices.end(), value) != choices.end();
}

double parse_double(const std::string& text, const char* label) {
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(text, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(label) + " must be a number");
  }
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::runtime_error(std::string(label) + " must be finite");
  }
  return value;
}

Args parse_args(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--identity-json") return Args{};
  if ((argc - 1) % 2 != 0) {
    throw std::runtime_error("every option requires exactly one value");
  }
  std::map<std::string, std::string> values;
  for (int index = 1; index < argc; index += 2) {
    const std::string key(argv[index]);
    if (key.rfind("--", 0) != 0 || key.size() < 3) {
      throw std::runtime_error("invalid option name");
    }
    if (!values.emplace(key, argv[index + 1]).second) {
      throw std::runtime_error("duplicate option: " + key);
    }
  }
  const auto take = [&values](const char* name) {
    const auto found = values.find(name);
    if (found == values.end()) throw std::runtime_error(std::string("missing ") + name);
    const std::string result = found->second;
    values.erase(found);
    return result;
  };
  const auto optional = [&values](const char* name, const std::string& fallback) {
    const auto found = values.find(name);
    if (found == values.end()) return fallback;
    const std::string result = found->second;
    values.erase(found);
    return result;
  };

  Args args;
  args.input = take("--input");
  args.result = take("--result");
  args.solution = take("--solution");
  args.phase_file = take("--phase-file");
  args.solver = take("--solver");
  args.preconditioner = take("--preconditioner");
  args.initial_guess_policy = take("--initial-guess-policy");
  args.rhs_per_setup = parse_hypre_int(take("--rhs-per-setup"), "rhs-per-setup");
  args.max_iter = parse_hypre_int(take("--max-iter"), "max-iter");
  args.krylov_dim = parse_hypre_int(optional("--krylov-dim", "30"), "krylov-dim");
  args.trusted_spd = parse_hypre_int(take("--trusted-spd"), "trusted-spd");
  args.rtol = parse_double(take("--rtol"), "rtol");
  args.atol = parse_double(take("--atol"), "atol");
  args.rhs_norm_floor = parse_double(
      optional("--rhs-norm-floor", "1e-30"), "rhs-norm-floor");

  if (args.preconditioner == "amg") {
    args.amg_coarsen_type = parse_hypre_int(take("--amg-coarsen-type"), "amg-coarsen-type");
    args.amg_interp_type = parse_hypre_int(take("--amg-interp-type"), "amg-interp-type");
    args.amg_restriction_type = parse_hypre_int(take("--amg-restriction-type"), "amg-restriction-type");
    args.amg_p_max = parse_hypre_int(take("--amg-p-max"), "amg-p-max");
    args.amg_agg_levels = parse_hypre_int(take("--amg-agg-levels"), "amg-agg-levels");
    args.amg_relax_down = parse_hypre_int(take("--amg-relax-down"), "amg-relax-down");
    args.amg_relax_up = parse_hypre_int(take("--amg-relax-up"), "amg-relax-up");
    args.amg_relax_coarse = parse_hypre_int(take("--amg-relax-coarse"), "amg-relax-coarse");
    args.amg_num_sweeps = parse_hypre_int(take("--amg-num-sweeps"), "amg-num-sweeps");
    args.amg_max_levels = parse_hypre_int(take("--amg-max-levels"), "amg-max-levels");
    args.amg_strong_threshold = parse_double(take("--amg-strong-threshold"), "amg-strong-threshold");
    args.amg_trunc_factor = parse_double(take("--amg-trunc-factor"), "amg-trunc-factor");
  } else if (args.preconditioner == "ilu") {
    args.ilu_type = parse_hypre_int(take("--ilu-type"), "ilu-type");
    args.ilu_fill_level = parse_hypre_int(take("--ilu-fill-level"), "ilu-fill-level");
    args.ilu_max_nnz_row = parse_hypre_int(take("--ilu-max-nnz-row"), "ilu-max-nnz-row");
    args.ilu_reordering = parse_hypre_int(take("--ilu-reordering"), "ilu-reordering");
    args.ilu_tri_solve = parse_hypre_int(take("--ilu-tri-solve"), "ilu-tri-solve");
    args.ilu_lower_jacobi_iters = parse_hypre_int(take("--ilu-lower-jacobi-iters"), "ilu-lower-jacobi-iters");
    args.ilu_upper_jacobi_iters = parse_hypre_int(take("--ilu-upper-jacobi-iters"), "ilu-upper-jacobi-iters");
    args.ilu_schur_max_iter = parse_hypre_int(take("--ilu-schur-max-iter"), "ilu-schur-max-iter");
    args.ilu_drop_threshold = parse_double(take("--ilu-drop-threshold"), "ilu-drop-threshold");
    args.ilu_nsh_drop_threshold = parse_double(take("--ilu-nsh-drop-threshold"), "ilu-nsh-drop-threshold");
  } else if (args.preconditioner == "fsai") {
    args.fsai_algo_type = parse_hypre_int(take("--fsai-algo-type"), "fsai-algo-type");
    args.fsai_max_steps = parse_hypre_int(take("--fsai-max-steps"), "fsai-max-steps");
    args.fsai_max_step_size = parse_hypre_int(take("--fsai-max-step-size"), "fsai-max-step-size");
    args.fsai_max_nnz_row = parse_hypre_int(take("--fsai-max-nnz-row"), "fsai-max-nnz-row");
    args.fsai_num_levels = parse_hypre_int(take("--fsai-num-levels"), "fsai-num-levels");
    args.fsai_eig_max_iters = parse_hypre_int(take("--fsai-eig-max-iters"), "fsai-eig-max-iters");
    args.fsai_threshold = parse_double(take("--fsai-threshold"), "fsai-threshold");
    args.fsai_kap_tolerance = parse_double(take("--fsai-kap-tolerance"), "fsai-kap-tolerance");
  } else if (args.preconditioner != "none") {
    throw std::runtime_error("preconditioner must be none, amg, ilu, or fsai");
  }
  if (!values.empty()) throw std::runtime_error("unknown option: " + values.begin()->first);
  if (args.solver != "pcg" && args.solver != "gmres" &&
      args.solver != "fgmres" && args.solver != "bicgstab") {
    throw std::runtime_error("solver must be pcg, gmres, fgmres, or bicgstab");
  }
  if (args.initial_guess_policy != "zero" &&
      args.initial_guess_policy != "previous_verified_else_zero") {
    throw std::runtime_error("unsupported initial-guess policy");
  }
  if (args.rhs_per_setup < 1 || args.max_iter < 1 || args.krylov_dim < 1 ||
      args.krylov_dim > 1000 || !one_of(args.trusted_spd, {0, 1}) ||
      args.rtol < 0.0 || args.atol < 0.0 || args.rhs_norm_floor <= 0.0 ||
      (args.rtol == 0.0 && args.atol == 0.0)) {
    throw std::runtime_error("invalid solve limits");
  }
  if ((args.solver == "pcg" || args.preconditioner == "fsai") &&
      args.trusted_spd != 1) {
    throw std::runtime_error("PCG and FSAI require trusted-spd=1");
  }
  if (args.solver == "pcg" && args.preconditioner == "ilu") {
    throw std::runtime_error("standalone ILU is not accepted as a PCG preconditioner");
  }
  if (args.preconditioner == "amg") {
    if (!one_of(args.amg_coarsen_type, {0, 1, 3, 6, 8, 10}) ||
        !one_of(args.amg_interp_type, {0, 3, 4, 6, 8, 14, 16, 17, 18, 100}) ||
        !one_of(args.amg_restriction_type, {0, 1, 2, 3, 4, 5, 15}) ||
        !one_of(args.amg_relax_down, {0, 3, 5, 6, 7, 8, 11, 12, 13, 15, 16, 18, 89}) ||
        !one_of(args.amg_relax_up, {0, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 18, 89}) ||
        !one_of(args.amg_relax_coarse, {0, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 18, 89, 99, 199}) ||
        args.amg_p_max < 0 || args.amg_p_max > 1000 ||
        args.amg_agg_levels < 0 || args.amg_agg_levels > 25 ||
        args.amg_num_sweeps < 1 || args.amg_num_sweeps > 10 ||
        args.amg_max_levels < 1 || args.amg_max_levels > 100 ||
        args.amg_strong_threshold < 0.0 || args.amg_strong_threshold > 1.0 ||
        args.amg_trunc_factor < 0.0 || args.amg_trunc_factor > 1.0) {
      throw std::runtime_error("AMG option is outside the safe surface");
    }
    if (args.solver == "pcg") {
      const bool symmetric_pair =
          (args.amg_relax_down == args.amg_relax_up &&
           one_of(args.amg_relax_down, {0, 6, 7, 8, 16, 18, 89})) ||
          (args.amg_relax_down == 3 && args.amg_relax_up == 4) ||
          (args.amg_relax_down == 13 && args.amg_relax_up == 14);
      if (args.amg_restriction_type != 0 || !symmetric_pair ||
          !one_of(args.amg_relax_coarse, {0, 6, 7, 8, 9, 16, 18, 89, 99, 199})) {
        throw std::runtime_error(
            "PCG with AMG requires transpose restriction and a symmetric relaxation cycle");
      }
    }
  } else if (args.preconditioner == "ilu") {
    if (!one_of(args.ilu_type, {0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50}) ||
        args.ilu_fill_level < 0 || args.ilu_fill_level > 20 ||
        args.ilu_max_nnz_row < 1 || args.ilu_max_nnz_row > 5000 ||
        !one_of(args.ilu_reordering, {0, 1}) || !one_of(args.ilu_tri_solve, {0, 1}) ||
        args.ilu_lower_jacobi_iters < 1 || args.ilu_lower_jacobi_iters > 50 ||
        args.ilu_upper_jacobi_iters < 1 || args.ilu_upper_jacobi_iters > 50 ||
        args.ilu_schur_max_iter < 1 || args.ilu_schur_max_iter > 100 ||
        args.ilu_drop_threshold < 0.0 || args.ilu_drop_threshold > 1.0 ||
        args.ilu_nsh_drop_threshold < 0.0 || args.ilu_nsh_drop_threshold > 1.0) {
      throw std::runtime_error("ILU option is outside the safe surface");
    }
  } else if (args.preconditioner == "fsai" &&
             (!one_of(args.fsai_algo_type, {1, 3}) ||
              args.fsai_max_steps < 1 || args.fsai_max_steps > 30 ||
              args.fsai_max_step_size < 1 || args.fsai_max_step_size > 10 ||
              args.fsai_max_nnz_row < 1 || args.fsai_max_nnz_row > 500 ||
              args.fsai_num_levels < 1 || args.fsai_num_levels > 10 ||
              args.fsai_eig_max_iters < 0 || args.fsai_eig_max_iters > 100 ||
              args.fsai_threshold < 0.0 || args.fsai_threshold > 1.0 ||
              args.fsai_kap_tolerance < 0.0 ||
              args.fsai_kap_tolerance > 1.0)) {
    throw std::runtime_error("FSAI option is outside the safe surface");
  }
  return args;
}

autopcg::Sha256::Digest effective_configuration_sha256(const Args& args) {
  static constexpr char prefix[] =
      "autopcg-hypre-effective-native-configuration-v1";
  autopcg::Sha256 digest;
  digest.update(prefix, sizeof(prefix));
  const auto add_string = [&digest](const std::string& value) {
    if (value.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("configuration string length overflows");
    }
    const auto size = static_cast<std::uint32_t>(value.size());
    digest.update(&size, sizeof(size));
    digest.update(value.data(), value.size());
  };
  const auto add_int = [&digest](HYPRE_Int value) {
    const auto encoded = static_cast<std::int32_t>(value);
    digest.update(&encoded, sizeof(encoded));
  };
  const auto add_real = [&digest](double value) {
    digest.update(&value, sizeof(value));
  };
  add_string(args.solver);
  add_int(args.max_iter);
  if (args.solver == "gmres" || args.solver == "fgmres") {
    add_int(args.krylov_dim);
  }
  add_string(args.preconditioner);
  if (args.preconditioner == "amg") {
    for (HYPRE_Int value : {args.amg_coarsen_type, args.amg_interp_type,
                            args.amg_restriction_type, args.amg_p_max,
                            args.amg_agg_levels, args.amg_relax_down,
                            args.amg_relax_up, args.amg_relax_coarse,
                            args.amg_num_sweeps, args.amg_max_levels}) {
      add_int(value);
    }
    add_real(args.amg_strong_threshold);
    add_real(args.amg_trunc_factor);
  } else if (args.preconditioner == "ilu") {
    for (HYPRE_Int value : {args.ilu_type, args.ilu_fill_level,
                            args.ilu_max_nnz_row, args.ilu_reordering,
                            args.ilu_tri_solve, args.ilu_lower_jacobi_iters,
                            args.ilu_upper_jacobi_iters,
                            args.ilu_schur_max_iter}) {
      add_int(value);
    }
    add_real(args.ilu_drop_threshold);
    add_real(args.ilu_nsh_drop_threshold);
  } else if (args.preconditioner == "fsai") {
    for (HYPRE_Int value : {args.fsai_algo_type, args.fsai_max_steps,
                            args.fsai_max_step_size, args.fsai_max_nnz_row,
                            args.fsai_num_levels, args.fsai_eig_max_iters}) {
      add_int(value);
    }
    add_real(args.fsai_threshold);
    add_real(args.fsai_kap_tolerance);
  }
  return digest.finish();
}

void write_phase(const Args& args, const std::string& phase,
                 HYPRE_Int setup_generation = -1, HYPRE_Int rhs_index = -1) {
  const std::string temporary =
      args.phase_file + ".tmp." + std::to_string(static_cast<long long>(getpid()));
  {
    std::ofstream out(temporary, std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create phase receipt");
    out << "{\"phase\":\"" << json_escape(phase)
        << "\",\"pid\":" << static_cast<long long>(getpid())
        << ",\"rhs_index\":";
    if (rhs_index < 0) out << "null";
    else out << rhs_index;
    out << ",\"setup_generation\":";
    if (setup_generation < 0) out << "null";
    else out << setup_generation;
    out << "}\n";
    if (!out) throw std::runtime_error("cannot write phase receipt");
  }
  if (std::rename(temporary.c_str(), args.phase_file.c_str()) != 0) {
    std::remove(temporary.c_str());
    throw std::runtime_error("cannot publish phase receipt");
  }
}

SessionStartup parse_session_startup(int argc, char** argv) {
  if (argc < 4 || std::string(argv[1]) != "--session" || (argc - 2) % 2 != 0) {
    throw std::runtime_error("invalid persistent-session command line");
  }
  std::map<std::string, std::string> values;
  for (int index = 2; index < argc; index += 2) {
    const std::string key(argv[index]);
    if (key.rfind("--", 0) != 0 ||
        !values.emplace(key, argv[index + 1]).second) {
      throw std::runtime_error("invalid or duplicate persistent-session option");
    }
  }
  const auto take = [&values](const char* name) {
    const auto found = values.find(name);
    if (found == values.end()) throw std::runtime_error(std::string("missing ") + name);
    const std::string result = found->second;
    values.erase(found);
    return result;
  };
  SessionStartup startup;
  startup.input_fd = parse_hypre_int(take("--input-fd"), "input-fd");
  startup.matrix_fd = parse_hypre_int(take("--matrix-fd"), "matrix-fd");
  startup.rhs_fd = parse_hypre_int(take("--rhs-fd"), "rhs-fd");
  startup.command_fd = parse_hypre_int(take("--command-fd"), "command-fd");
  startup.event_fd = parse_hypre_int(take("--event-fd"), "event-fd");
  startup.gate_fd = parse_hypre_int(take("--gate-fd"), "gate-fd");
  startup.initial_sequence_position =
      parse_integer(take("--initial-sequence-position"),
                    "initial-sequence-position");
  startup.phase_file = take("--phase-file");
  if (!values.empty() || startup.input_fd < 0 || startup.matrix_fd < 0 ||
      startup.rhs_fd < 0 ||
      startup.command_fd < 0 || startup.event_fd < 0 || startup.gate_fd < 0 ||
      startup.initial_sequence_position < 0 || startup.phase_file.empty()) {
    throw std::runtime_error("invalid persistent-session startup options");
  }
  const HYPRE_Int descriptors[] = {startup.input_fd, startup.matrix_fd,
                                   startup.rhs_fd,
                                   startup.command_fd, startup.event_fd,
                                   startup.gate_fd};
  for (std::size_t first = 0; first < 6; ++first) {
    for (std::size_t second = first + 1; second < 6; ++second) {
      if (descriptors[first] == descriptors[second]) {
        throw std::runtime_error("persistent-session descriptors must be distinct");
      }
    }
  }
  return startup;
}

void read_fd_exact(int descriptor, void* output, std::size_t count,
                   const char* label) {
  auto* cursor = static_cast<unsigned char*>(output);
  std::size_t remaining = count;
  while (remaining > 0) {
    const ssize_t result = ::read(descriptor, cursor, remaining);
    if (result == 0) throw std::runtime_error(std::string("truncated ") + label);
    if (result < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("cannot read ") + label);
    }
    cursor += static_cast<std::size_t>(result);
    remaining -= static_cast<std::size_t>(result);
  }
}

void write_fd_exact(int descriptor, const void* input, std::size_t count,
                    const char* label) {
  const auto* cursor = static_cast<const unsigned char*>(input);
  std::size_t remaining = count;
  while (remaining > 0) {
    const ssize_t result = ::write(descriptor, cursor, remaining);
    if (result < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("cannot write ") + label);
    }
    cursor += static_cast<std::size_t>(result);
    remaining -= static_cast<std::size_t>(result);
  }
}

std::pair<SessionFrameHeader, std::vector<unsigned char>> read_session_frame(
    int descriptor, std::uint64_t* active_sequence,
    std::uint32_t* active_command_type) {
  SessionFrameHeader header{};
  read_fd_exact(descriptor, &header, sizeof(header), "session frame header");
  if (std::memcmp(header.magic, kSessionFrameMagic, sizeof(header.magic)) != 0 ||
      header.version != kSessionProtocolVersion || header.sequence == 0 ||
      header.payload_size > kMaximumSessionCommandBytes) {
    throw std::runtime_error("invalid persistent-session frame header");
  }
  if (active_sequence) *active_sequence = header.sequence;
  if (active_command_type) *active_command_type = header.type;
  std::vector<unsigned char> payload(static_cast<std::size_t>(header.payload_size));
  if (!payload.empty()) {
    read_fd_exact(descriptor, payload.data(), payload.size(), "session frame payload");
  }
  autopcg::Sha256 digest;
  digest.update(payload.data(), payload.size());
  const auto observed_sha256 = digest.finish();
  if (std::memcmp(observed_sha256.data(), header.payload_sha256,
                  observed_sha256.size()) != 0) {
    throw std::runtime_error("persistent-session frame payload SHA-256 mismatch");
  }
  return {header, std::move(payload)};
}

void write_session_frame(int descriptor, std::uint32_t type, std::uint64_t sequence,
                         const void* payload, std::size_t payload_size) {
  SessionFrameHeader header{};
  std::memcpy(header.magic, kSessionFrameMagic, sizeof(header.magic));
  header.version = kSessionProtocolVersion;
  header.type = type;
  header.sequence = sequence;
  header.payload_size = payload_size;
  autopcg::Sha256 digest;
  digest.update(payload, payload_size);
  const auto payload_sha256 = digest.finish();
  std::memcpy(header.payload_sha256, payload_sha256.data(), payload_sha256.size());
  write_fd_exact(descriptor, &header, sizeof(header), "session event header");
  if (payload_size > 0) {
    write_fd_exact(descriptor, payload, payload_size, "session event payload");
  }
}

void write_session_json(int descriptor, std::uint32_t type, std::uint64_t sequence,
                        const std::string& json) {
  write_session_frame(descriptor, type, sequence, json.data(), json.size());
}

Args decode_build_argv(const std::vector<unsigned char>& payload) {
  std::size_t offset = 0;
  const auto take_u32 = [&payload, &offset]() {
    if (payload.size() - offset < sizeof(std::uint32_t)) {
      throw std::runtime_error("truncated build argument vector");
    }
    std::uint32_t value = 0;
    std::memcpy(&value, payload.data() + offset, sizeof(value));
    offset += sizeof(value);
    return value;
  };
  const std::uint32_t count = take_u32();
  if (count < 2 || count > 128) {
    throw std::runtime_error("invalid build argument count");
  }
  std::vector<std::string> storage;
  storage.reserve(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    const std::uint32_t length = take_u32();
    if (length == 0 || length > 4096 || payload.size() - offset < length) {
      throw std::runtime_error("invalid build argument length");
    }
    const char* begin = reinterpret_cast<const char*>(payload.data() + offset);
    if (std::memchr(begin, '\0', length) != nullptr) {
      throw std::runtime_error("build argument contains NUL");
    }
    storage.emplace_back(begin, length);
    offset += length;
  }
  if (offset != payload.size()) {
    throw std::runtime_error("build argument vector contains trailing bytes");
  }
  std::vector<char*> argv;
  argv.reserve(storage.size());
  for (auto& item : storage) argv.push_back(item.data());
  return parse_args(static_cast<int>(argv.size()), argv.data());
}

template <typename T>
void read_exact(std::ifstream& stream, T* output, std::size_t count,
                const char* label) {
  if (count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) /
                  sizeof(T)) {
    throw std::runtime_error(std::string(label) + " is oversized");
  }
  stream.read(reinterpret_cast<char*>(output),
              static_cast<std::streamsize>(count * sizeof(T)));
  if (!stream) throw std::runtime_error(std::string("truncated ") + label);
}

struct Input {
  HYPRE_Int n = 0;
  HYPRE_Int nnz = 0;
  HYPRE_Int nrhs = 0;
  std::vector<std::int64_t> indptr;
  std::vector<std::int64_t> indices;
  std::vector<double> data;
  std::vector<double> rhs;
};

Input read_input(const std::string& path) {
  const std::uint16_t endian = 1;
  if (*reinterpret_cast<const unsigned char*>(&endian) != 1U) {
    throw std::runtime_error("native input requires a little-endian host");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open native input");
  stream.seekg(0, std::ios::end);
  const auto signed_size = stream.tellg();
  if (signed_size < 0) throw std::runtime_error("cannot size native input");
  const auto file_size = static_cast<std::uint64_t>(signed_size);
  stream.seekg(0, std::ios::beg);
  char magic[16];
  std::uint64_t n64 = 0, nnz64 = 0, nrhs64 = 0;
  read_exact(stream, magic, 16, "input magic");
  read_exact(stream, &n64, 1, "row count");
  read_exact(stream, &nnz64, 1, "nonzero count");
  read_exact(stream, &nrhs64, 1, "RHS count");
  if (std::memcmp(magic, kInputMagic, sizeof(magic)) != 0) {
    throw std::runtime_error("unsupported native input schema");
  }
  const auto int_max = static_cast<std::uint64_t>(std::numeric_limits<HYPRE_Int>::max());
  if (n64 == 0 || nnz64 == 0 || nrhs64 == 0 || n64 > int_max ||
      nnz64 > int_max || nrhs64 > int_max) {
    throw std::runtime_error("input dimensions exceed the pinned 32-bit HYPRE build");
  }
  if (nrhs64 > std::numeric_limits<std::uint64_t>::max() / n64) {
    throw std::runtime_error("RHS element count overflows");
  }
  const std::uint64_t rhs_count = nrhs64 * n64;
  std::uint64_t expected = 40;
  const auto add_bytes = [&expected](std::uint64_t count, std::uint64_t width) {
    if (count > (std::numeric_limits<std::uint64_t>::max() - expected) / width) {
      throw std::runtime_error("input byte count overflows");
    }
    expected += count * width;
  };
  add_bytes(n64 + 1, 8);
  add_bytes(nnz64, 8);
  add_bytes(nnz64, 8);
  add_bytes(rhs_count, 8);
  if (file_size != expected) throw std::runtime_error("input size disagrees with header");

  Input input;
  input.n = static_cast<HYPRE_Int>(n64);
  input.nnz = static_cast<HYPRE_Int>(nnz64);
  input.nrhs = static_cast<HYPRE_Int>(nrhs64);
  input.indptr.resize(static_cast<std::size_t>(n64 + 1));
  input.indices.resize(static_cast<std::size_t>(nnz64));
  input.data.resize(static_cast<std::size_t>(nnz64));
  input.rhs.resize(static_cast<std::size_t>(rhs_count));
  read_exact(stream, input.indptr.data(), input.indptr.size(), "CSR indptr");
  read_exact(stream, input.indices.data(), input.indices.size(), "CSR indices");
  read_exact(stream, input.data.data(), input.data.size(), "CSR data");
  read_exact(stream, input.rhs.data(), input.rhs.size(), "RHS values");
  if (stream.peek() != std::ifstream::traits_type::eof()) {
    throw std::runtime_error("input contains trailing bytes");
  }
  if (input.indptr.front() != 0 || input.indptr.back() != input.nnz) {
    throw std::runtime_error("CSR indptr disagrees with nnz");
  }
  for (HYPRE_Int row = 0; row < input.n; ++row) {
    const auto begin = input.indptr[static_cast<std::size_t>(row)];
    const auto end = input.indptr[static_cast<std::size_t>(row + 1)];
    if (begin < 0 || end < begin || end > input.nnz ||
        end - begin > std::numeric_limits<HYPRE_Int>::max()) {
      throw std::runtime_error("invalid CSR row pointer");
    }
  }
  for (const auto column : input.indices) {
    if (column < 0 || column >= input.n) throw std::runtime_error("CSR column out of range");
  }
  if (!std::all_of(input.data.begin(), input.data.end(),
                   [](double value) { return std::isfinite(value); }) ||
      !std::all_of(input.rhs.begin(), input.rhs.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::runtime_error("matrix and RHS values must be finite");
  }
  return input;
}

std::string digest_hex(const autopcg::Sha256::Digest& digest) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string output(digest.size() * 2U, '0');
  for (std::size_t index = 0; index < digest.size(); ++index) {
    output[index * 2U] = digits[digest[index] >> 4U];
    output[index * 2U + 1U] = digits[digest[index] & 0x0fU];
  }
  return output;
}

autopcg::Sha256::Digest canonical_matrix_sha256(const Input& input) {
  static constexpr char prefix[] = "atsolver-canonical-csr-v1";
  const std::int64_t shape[2] = {input.n, input.n};
  autopcg::Sha256 digest;
  digest.update(prefix, sizeof(prefix));
  digest.update(shape, sizeof(shape));
  digest.update(input.indptr.data(), input.indptr.size() * sizeof(std::int64_t));
  digest.update(input.indices.data(), input.indices.size() * sizeof(std::int64_t));
  digest.update(input.data.data(), input.data.size() * sizeof(double));
  return digest.finish();
}

autopcg::Sha256::Digest canonical_rhs_sha256(const std::vector<double>& rhs) {
  static constexpr char prefix[] = "atsolver-canonical-array-v1";
  if (rhs.size() > static_cast<std::size_t>(
          std::numeric_limits<std::int64_t>::max())) {
    throw std::runtime_error("RHS shape exceeds canonical digest range");
  }
  const std::int64_t shape = static_cast<std::int64_t>(rhs.size());
  autopcg::Sha256 digest;
  digest.update(prefix, sizeof(prefix));
  digest.update(&shape, sizeof(shape));
  digest.update(rhs.data(), rhs.size() * sizeof(double));
  return digest.finish();
}

struct SessionMatrixInput {
  Input matrix;
  autopcg::Sha256::Digest operator_sha256{};
};

SessionMatrixInput read_session_matrix_input(const std::string& path) {
  const std::uint16_t endian = 1;
  if (*reinterpret_cast<const unsigned char*>(&endian) != 1U) {
    throw std::runtime_error("session matrix input requires a little-endian host");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open session matrix input");
  stream.seekg(0, std::ios::end);
  const auto signed_size = stream.tellg();
  if (signed_size < 0) throw std::runtime_error("cannot size session matrix input");
  const auto file_size = static_cast<std::uint64_t>(signed_size);
  stream.seekg(0, std::ios::beg);

  SessionMatrixHeader header{};
  read_exact(stream, &header, 1, "session matrix header");
  if (std::memcmp(header.magic, kSessionMatrixMagic, sizeof(header.magic)) != 0 ||
      header.version != kSessionProtocolVersion || header.reserved != 0U) {
    throw std::runtime_error("unsupported session matrix input schema");
  }
  const auto int_max = static_cast<std::uint64_t>(
      std::numeric_limits<HYPRE_Int>::max());
  if (header.n == 0U || header.nnz == 0U || header.n > int_max ||
      header.nnz > int_max) {
    throw std::runtime_error(
        "session matrix dimensions exceed the pinned 32-bit HYPRE build");
  }
  std::uint64_t expected = sizeof(SessionMatrixHeader);
  const auto add_bytes = [&expected](std::uint64_t count) {
    if (count > (std::numeric_limits<std::uint64_t>::max() - expected) / 8U) {
      throw std::runtime_error("session matrix byte count overflows");
    }
    expected += count * 8U;
  };
  add_bytes(header.n + 1U);
  add_bytes(header.nnz);
  add_bytes(header.nnz);
  if (file_size != expected) {
    throw std::runtime_error("session matrix size disagrees with its header");
  }

  SessionMatrixInput output;
  output.matrix.n = static_cast<HYPRE_Int>(header.n);
  output.matrix.nnz = static_cast<HYPRE_Int>(header.nnz);
  output.matrix.nrhs = 0;
  output.matrix.indptr.resize(static_cast<std::size_t>(header.n + 1U));
  output.matrix.indices.resize(static_cast<std::size_t>(header.nnz));
  output.matrix.data.resize(static_cast<std::size_t>(header.nnz));
  read_exact(stream, output.matrix.indptr.data(), output.matrix.indptr.size(),
             "session CSR indptr");
  read_exact(stream, output.matrix.indices.data(), output.matrix.indices.size(),
             "session CSR indices");
  read_exact(stream, output.matrix.data.data(), output.matrix.data.size(),
             "session CSR data");
  if (stream.peek() != std::ifstream::traits_type::eof()) {
    throw std::runtime_error("session matrix input contains trailing bytes");
  }
  if (output.matrix.indptr.front() != 0 ||
      output.matrix.indptr.back() != output.matrix.nnz) {
    throw std::runtime_error("session CSR indptr disagrees with nnz");
  }
  for (HYPRE_Int row = 0; row < output.matrix.n; ++row) {
    const auto begin = output.matrix.indptr[static_cast<std::size_t>(row)];
    const auto end = output.matrix.indptr[static_cast<std::size_t>(row + 1)];
    if (begin < 0 || end < begin || end > output.matrix.nnz ||
        end - begin > std::numeric_limits<HYPRE_Int>::max()) {
      throw std::runtime_error("invalid session CSR row pointer");
    }
  }
  for (const auto column : output.matrix.indices) {
    if (column < 0 || column >= output.matrix.n) {
      throw std::runtime_error("session CSR column out of range");
    }
  }
  if (!std::all_of(output.matrix.data.begin(), output.matrix.data.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::runtime_error("session matrix values must be finite");
  }
  output.operator_sha256 = canonical_matrix_sha256(output.matrix);
  if (std::memcmp(output.operator_sha256.data(), header.operator_sha256,
                  output.operator_sha256.size()) != 0) {
    throw std::runtime_error("session matrix canonical SHA-256 disagrees with header");
  }
  return output;
}

SessionMatrixInput read_session_matrix_frame(int descriptor) {
  const std::uint16_t endian = 1;
  if (*reinterpret_cast<const unsigned char*>(&endian) != 1U) {
    throw std::runtime_error("session matrix update requires a little-endian host");
  }
  SessionMatrixHeader header{};
  read_fd_exact(descriptor, &header, sizeof(header),
                "session matrix update header");
  if (std::memcmp(header.magic, kSessionMatrixMagic, sizeof(header.magic)) != 0 ||
      header.version != kSessionProtocolVersion || header.reserved != 0U) {
    throw std::runtime_error("unsupported session matrix update schema");
  }
  const auto int_max = static_cast<std::uint64_t>(
      std::numeric_limits<HYPRE_Int>::max());
  if (header.n == 0U || header.nnz == 0U || header.n > int_max ||
      header.nnz > int_max) {
    throw std::runtime_error(
        "session matrix update exceeds the pinned 32-bit HYPRE build");
  }
  SessionMatrixInput output;
  output.matrix.n = static_cast<HYPRE_Int>(header.n);
  output.matrix.nnz = static_cast<HYPRE_Int>(header.nnz);
  output.matrix.nrhs = 0;
  output.matrix.indptr.resize(static_cast<std::size_t>(header.n + 1U));
  output.matrix.indices.resize(static_cast<std::size_t>(header.nnz));
  output.matrix.data.resize(static_cast<std::size_t>(header.nnz));
  read_fd_exact(descriptor, output.matrix.indptr.data(),
                output.matrix.indptr.size() * sizeof(std::int64_t),
                "session matrix update CSR indptr");
  read_fd_exact(descriptor, output.matrix.indices.data(),
                output.matrix.indices.size() * sizeof(std::int64_t),
                "session matrix update CSR indices");
  read_fd_exact(descriptor, output.matrix.data.data(),
                output.matrix.data.size() * sizeof(double),
                "session matrix update CSR data");
  if (output.matrix.indptr.front() != 0 ||
      output.matrix.indptr.back() != output.matrix.nnz) {
    throw std::runtime_error("session matrix update CSR indptr disagrees with nnz");
  }
  for (HYPRE_Int row = 0; row < output.matrix.n; ++row) {
    const auto begin = output.matrix.indptr[static_cast<std::size_t>(row)];
    const auto end = output.matrix.indptr[static_cast<std::size_t>(row + 1)];
    if (begin < 0 || end < begin || end > output.matrix.nnz ||
        end - begin > std::numeric_limits<HYPRE_Int>::max()) {
      throw std::runtime_error("invalid session matrix update CSR row pointer");
    }
  }
  for (const auto column : output.matrix.indices) {
    if (column < 0 || column >= output.matrix.n) {
      throw std::runtime_error("session matrix update CSR column out of range");
    }
  }
  if (!std::all_of(output.matrix.data.begin(), output.matrix.data.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::runtime_error("session matrix update values must be finite");
  }
  output.operator_sha256 = canonical_matrix_sha256(output.matrix);
  if (std::memcmp(output.operator_sha256.data(), header.operator_sha256,
                  output.operator_sha256.size()) != 0) {
    throw std::runtime_error(
        "session matrix update canonical SHA-256 disagrees with header");
  }
  return output;
}

struct Receipt {
  std::string field;
  std::string symbol;
  std::string value_json;
  HYPRE_Int return_code = 0;
  HYPRE_Int global_error = 0;
  std::string readback_json;
  std::string assurance;
  HYPRE_Int setup_generation = 0;
};

template <class Callable>
void apply_setter(std::vector<Receipt>& receipts, HYPRE_Int generation,
                  const std::string& field, const std::string& symbol,
                  const std::string& value_json, Callable&& call) {
  HYPRE_ClearAllErrors();
  const HYPRE_Int code = call();
  const HYPRE_Int global = HYPRE_GetError();
  receipts.push_back({field, symbol, value_json, code, global, "null",
                      "setter_acknowledged_no_public_readback", generation});
  if (code != 0 || global != 0) {
    char description[HYPRE_MAX_MSG_LEN] = {};
    HYPRE_DescribeError(code != 0 ? code : global, description);
    throw std::runtime_error("HYPRE setter failed: " + symbol + ": " + description);
  }
}

template <class T, class Getter>
void attach_readback(std::vector<Receipt>& receipts, const std::string& field,
                     Getter&& getter) {
  for (auto found = receipts.rbegin(); found != receipts.rend(); ++found) {
    if (found->field != field) continue;
    T value{};
    HYPRE_ClearAllErrors();
    const HYPRE_Int code = getter(&value);
    const HYPRE_Int global = HYPRE_GetError();
    if (code != 0 || global != 0) throw std::runtime_error("HYPRE getter failed for " + field);
    std::ostringstream rendered;
    rendered << std::setprecision(17) << value;
    found->readback_json = rendered.str();
    found->assurance = "public_getter_readback";
    return;
  }
  throw std::runtime_error("internal receipt lookup failure for " + field);
}

void check_hypre(HYPRE_Int code, const char* operation) {
  const HYPRE_Int global = HYPRE_GetError();
  if (code != 0 || global != 0) {
    char description[HYPRE_MAX_MSG_LEN] = {};
    HYPRE_DescribeError(code != 0 ? code : global, description);
    throw std::runtime_error(std::string("HYPRE failure in ") + operation + ": " + description);
  }
}

struct LinearObjects {
  HYPRE_IJMatrix ij_matrix = nullptr;
  HYPRE_ParCSRMatrix matrix = nullptr;
  HYPRE_IJVector ij_rhs = nullptr;
  HYPRE_ParVector rhs = nullptr;
  HYPRE_IJVector ij_solution = nullptr;
  HYPRE_ParVector solution = nullptr;
  std::vector<HYPRE_BigInt> vector_indices;
};

void destroy_linear_objects(LinearObjects& objects) {
  HYPRE_ClearAllErrors();
  if (objects.ij_solution) HYPRE_IJVectorDestroy(objects.ij_solution);
  if (objects.ij_rhs) HYPRE_IJVectorDestroy(objects.ij_rhs);
  if (objects.ij_matrix) HYPRE_IJMatrixDestroy(objects.ij_matrix);
  objects = LinearObjects{};
  HYPRE_ClearAllErrors();
}

LinearObjects assemble_linear_objects(const Input& input) {
  LinearObjects objects;
  const HYPRE_BigInt lower = 0;
  const HYPRE_BigInt upper = static_cast<HYPRE_BigInt>(input.n - 1);
  HYPRE_ClearAllErrors();
  check_hypre(HYPRE_IJMatrixCreate(MPI_COMM_WORLD, lower, upper, lower, upper,
                                   &objects.ij_matrix), "IJMatrixCreate");
  check_hypre(HYPRE_IJMatrixSetObjectType(objects.ij_matrix, HYPRE_PARCSR),
              "IJMatrixSetObjectType");
  std::vector<HYPRE_Int> row_sizes(static_cast<std::size_t>(input.n));
  std::vector<HYPRE_BigInt> rows(static_cast<std::size_t>(input.n));
  for (HYPRE_Int row = 0; row < input.n; ++row) {
    row_sizes[static_cast<std::size_t>(row)] = static_cast<HYPRE_Int>(
        input.indptr[static_cast<std::size_t>(row + 1)] -
        input.indptr[static_cast<std::size_t>(row)]);
    rows[static_cast<std::size_t>(row)] = row;
  }
  std::vector<HYPRE_BigInt> columns(input.indices.begin(), input.indices.end());
  check_hypre(HYPRE_IJMatrixSetRowSizes(objects.ij_matrix, row_sizes.data()),
              "IJMatrixSetRowSizes");
  check_hypre(HYPRE_IJMatrixInitialize_v2(objects.ij_matrix, HYPRE_MEMORY_HOST),
              "IJMatrixInitialize_v2");
  check_hypre(HYPRE_IJMatrixSetValues(objects.ij_matrix, input.n, row_sizes.data(),
                                      rows.data(), columns.data(), input.data.data()),
              "IJMatrixSetValues");
  check_hypre(HYPRE_IJMatrixAssemble(objects.ij_matrix), "IJMatrixAssemble");
  void* matrix_object = nullptr;
  check_hypre(HYPRE_IJMatrixGetObject(objects.ij_matrix, &matrix_object),
              "IJMatrixGetObject");
  objects.matrix = static_cast<HYPRE_ParCSRMatrix>(matrix_object);

  objects.vector_indices.resize(static_cast<std::size_t>(input.n));
  for (HYPRE_Int row = 0; row < input.n; ++row) {
    objects.vector_indices[static_cast<std::size_t>(row)] = row;
  }
  const auto make_vector = [&](HYPRE_IJVector* ij, HYPRE_ParVector* par) {
    check_hypre(HYPRE_IJVectorCreate(MPI_COMM_WORLD, lower, upper, ij),
                "IJVectorCreate");
    check_hypre(HYPRE_IJVectorSetObjectType(*ij, HYPRE_PARCSR),
                "IJVectorSetObjectType");
    check_hypre(HYPRE_IJVectorInitialize_v2(*ij, HYPRE_MEMORY_HOST),
                "IJVectorInitialize_v2");
    check_hypre(HYPRE_IJVectorSetConstantValues(*ij, 0.0),
                "IJVectorSetConstantValues");
    check_hypre(HYPRE_IJVectorAssemble(*ij), "IJVectorAssemble");
    void* object = nullptr;
    check_hypre(HYPRE_IJVectorGetObject(*ij, &object), "IJVectorGetObject");
    *par = static_cast<HYPRE_ParVector>(object);
  };
  make_vector(&objects.ij_rhs, &objects.rhs);
  make_vector(&objects.ij_solution, &objects.solution);
  return objects;
}

void update_vector(HYPRE_IJVector vector, const std::vector<HYPRE_BigInt>& indices,
                   const double* values, HYPRE_Int n) {
  HYPRE_ClearAllErrors();
  check_hypre(HYPRE_IJVectorUpdateValues(vector, n, indices.data(), values, 1),
              "IJVectorUpdateValues");
}

struct SolverObjects {
  HYPRE_Solver krylov = nullptr;
  HYPRE_Solver preconditioner = nullptr;
};

// ABI prefixes copied from the exact HYPRE 3.1.0 commit pinned by
// AUTOPCG_HYPRE_COMMIT.  The external build receipt binds that commit and the
// executable hash before formal execution.  Only k_dim and the Arnoldi p-array
// are read; all ownership remains with HYPRE.
struct PinnedGMRESDataPrefix {
  HYPRE_Int k_dim;
  HYPRE_Int min_iter;
  HYPRE_Int max_iter;
  HYPRE_Int rel_change;
  HYPRE_Int skip_real_r_check;
  HYPRE_Int stop_crit;
  HYPRE_Int converged;
  HYPRE_Int hybrid;
  HYPRE_Real tol;
  HYPRE_Real cf_tol;
  HYPRE_Real a_tol;
  HYPRE_Real rel_residual_norm;
  void* A;
  void* r;
  void* w;
  void* w_2;
  void* w_3;
  void** p;
};

struct PinnedFlexGMRESDataPrefix {
  HYPRE_Int k_dim;
  HYPRE_Int min_iter;
  HYPRE_Int max_iter;
  HYPRE_Int rel_change;
  HYPRE_Int stop_crit;
  HYPRE_Int converged;
  HYPRE_Real tol;
  HYPRE_Real cf_tol;
  HYPRE_Real a_tol;
  HYPRE_Real rel_residual_norm;
  void** pre_vecs;
  void* A;
  void* r;
  void* w;
  void* w_2;
  void** p;
};

void destroy_solvers(const Args& args, SolverObjects& objects) {
  HYPRE_ClearAllErrors();
  if (objects.krylov) {
    if (args.solver == "pcg") HYPRE_ParCSRPCGDestroy(objects.krylov);
    else if (args.solver == "gmres") HYPRE_ParCSRGMRESDestroy(objects.krylov);
    else if (args.solver == "fgmres") HYPRE_ParCSRFlexGMRESDestroy(objects.krylov);
    else HYPRE_ParCSRBiCGSTABDestroy(objects.krylov);
  }
  if (objects.preconditioner) {
    if (args.preconditioner == "amg") HYPRE_BoomerAMGDestroy(objects.preconditioner);
    else if (args.preconditioner == "ilu") HYPRE_ILUDestroy(objects.preconditioner);
    else if (args.preconditioner == "fsai") HYPRE_FSAIDestroy(objects.preconditioner);
  }
  objects = SolverObjects{};
  HYPRE_ClearAllErrors();
}

std::string int_json(HYPRE_Int value) { return std::to_string(value); }
std::string real_json(double value) {
  std::ostringstream out;
  out << std::setprecision(17) << value;
  return out.str();
}

void build_solvers(const Args& args, LinearObjects& linear,
                   HYPRE_Int generation, std::vector<Receipt>& receipts,
                   SolverObjects& objects) {
  if (objects.krylov || objects.preconditioner) {
    throw std::runtime_error("build_solvers requires empty output objects");
  }
  const auto set_i = [&](const std::string& field, const std::string& symbol,
                         HYPRE_Int value, auto call) {
    apply_setter(receipts, generation, field, symbol, int_json(value), call);
  };
  const auto set_r = [&](const std::string& field, const std::string& symbol,
                         double value, auto call) {
    apply_setter(receipts, generation, field, symbol, real_json(value), call);
  };

  HYPRE_ClearAllErrors();
  if (args.preconditioner == "amg") {
    check_hypre(HYPRE_BoomerAMGCreate(&objects.preconditioner), "BoomerAMGCreate");
    const auto p = objects.preconditioner;
    set_i("preconditioner.max_iter", "HYPRE_BoomerAMGSetMaxIter", 1,
          [=] { return HYPRE_BoomerAMGSetMaxIter(p, 1); });
    set_r("preconditioner.tolerance", "HYPRE_BoomerAMGSetTol", 0.0,
          [=] { return HYPRE_BoomerAMGSetTol(p, 0.0); });
    set_i("preconditioner.print_level", "HYPRE_BoomerAMGSetPrintLevel", 0,
          [=] { return HYPRE_BoomerAMGSetPrintLevel(p, 0); });
    set_i("amg.coarsen_type", "HYPRE_BoomerAMGSetCoarsenType", args.amg_coarsen_type,
          [=] { return HYPRE_BoomerAMGSetCoarsenType(p, args.amg_coarsen_type); });
    set_i("amg.interp_type", "HYPRE_BoomerAMGSetInterpType", args.amg_interp_type,
          [=] { return HYPRE_BoomerAMGSetInterpType(p, args.amg_interp_type); });
    set_i("amg.restriction_type", "HYPRE_BoomerAMGSetRestriction", args.amg_restriction_type,
          [=] { return HYPRE_BoomerAMGSetRestriction(p, args.amg_restriction_type); });
    set_r("amg.strong_threshold", "HYPRE_BoomerAMGSetStrongThreshold", args.amg_strong_threshold,
          [=] { return HYPRE_BoomerAMGSetStrongThreshold(p, args.amg_strong_threshold); });
    set_r("amg.trunc_factor", "HYPRE_BoomerAMGSetTruncFactor", args.amg_trunc_factor,
          [=] { return HYPRE_BoomerAMGSetTruncFactor(p, args.amg_trunc_factor); });
    set_i("amg.p_max", "HYPRE_BoomerAMGSetPMaxElmts", args.amg_p_max,
          [=] { return HYPRE_BoomerAMGSetPMaxElmts(p, args.amg_p_max); });
    set_i("amg.agg_levels", "HYPRE_BoomerAMGSetAggNumLevels", args.amg_agg_levels,
          [=] { return HYPRE_BoomerAMGSetAggNumLevels(p, args.amg_agg_levels); });
    set_i("amg.max_levels", "HYPRE_BoomerAMGSetMaxLevels", args.amg_max_levels,
          [=] { return HYPRE_BoomerAMGSetMaxLevels(p, args.amg_max_levels); });
    set_i("amg.relax_down", "HYPRE_BoomerAMGSetCycleRelaxType", args.amg_relax_down,
          [=] { return HYPRE_BoomerAMGSetCycleRelaxType(p, args.amg_relax_down, 1); });
    set_i("amg.relax_up", "HYPRE_BoomerAMGSetCycleRelaxType", args.amg_relax_up,
          [=] { return HYPRE_BoomerAMGSetCycleRelaxType(p, args.amg_relax_up, 2); });
    set_i("amg.relax_coarse", "HYPRE_BoomerAMGSetCycleRelaxType", args.amg_relax_coarse,
          [=] { return HYPRE_BoomerAMGSetCycleRelaxType(p, args.amg_relax_coarse, 3); });
    for (HYPRE_Int cycle = 1; cycle <= 3; ++cycle) {
      set_i("amg.num_sweeps." + std::to_string(cycle),
            "HYPRE_BoomerAMGSetCycleNumSweeps", args.amg_num_sweeps,
            [=] { return HYPRE_BoomerAMGSetCycleNumSweeps(p, args.amg_num_sweeps, cycle); });
    }
    attach_readback<HYPRE_Int>(receipts, "preconditioner.max_iter",
        [=](HYPRE_Int* out) { return HYPRE_BoomerAMGGetMaxIter(p, out); });
    attach_readback<HYPRE_Real>(receipts, "preconditioner.tolerance",
        [=](HYPRE_Real* out) { return HYPRE_BoomerAMGGetTol(p, out); });
    attach_readback<HYPRE_Int>(receipts, "amg.coarsen_type",
        [=](HYPRE_Int* out) { return HYPRE_BoomerAMGGetCoarsenType(p, out); });
    attach_readback<HYPRE_Real>(receipts, "amg.strong_threshold",
        [=](HYPRE_Real* out) { return HYPRE_BoomerAMGGetStrongThreshold(p, out); });
    attach_readback<HYPRE_Real>(receipts, "amg.trunc_factor",
        [=](HYPRE_Real* out) { return HYPRE_BoomerAMGGetTruncFactor(p, out); });
    attach_readback<HYPRE_Int>(receipts, "amg.p_max",
        [=](HYPRE_Int* out) { return HYPRE_BoomerAMGGetPMaxElmts(p, out); });
    attach_readback<HYPRE_Int>(receipts, "amg.max_levels",
        [=](HYPRE_Int* out) { return HYPRE_BoomerAMGGetMaxLevels(p, out); });
  } else if (args.preconditioner == "ilu") {
    check_hypre(HYPRE_ILUCreate(&objects.preconditioner), "ILUCreate");
    const auto p = objects.preconditioner;
    set_i("preconditioner.max_iter", "HYPRE_ILUSetMaxIter", 1,
          [=] { return HYPRE_ILUSetMaxIter(p, 1); });
    set_r("preconditioner.tolerance", "HYPRE_ILUSetTol", 0.0,
          [=] { return HYPRE_ILUSetTol(p, 0.0); });
    set_i("preconditioner.print_level", "HYPRE_ILUSetPrintLevel", 0,
          [=] { return HYPRE_ILUSetPrintLevel(p, 0); });
    set_i("ilu.type", "HYPRE_ILUSetType", args.ilu_type,
          [=] { return HYPRE_ILUSetType(p, args.ilu_type); });
    set_i("ilu.fill_level", "HYPRE_ILUSetLevelOfFill", args.ilu_fill_level,
          [=] { return HYPRE_ILUSetLevelOfFill(p, args.ilu_fill_level); });
    set_i("ilu.max_nnz_row", "HYPRE_ILUSetMaxNnzPerRow", args.ilu_max_nnz_row,
          [=] { return HYPRE_ILUSetMaxNnzPerRow(p, args.ilu_max_nnz_row); });
    set_r("ilu.drop_threshold", "HYPRE_ILUSetDropThreshold", args.ilu_drop_threshold,
          [=] { return HYPRE_ILUSetDropThreshold(p, args.ilu_drop_threshold); });
    set_i("ilu.reordering", "HYPRE_ILUSetLocalReordering", args.ilu_reordering,
          [=] { return HYPRE_ILUSetLocalReordering(p, args.ilu_reordering); });
    set_i("ilu.tri_solve", "HYPRE_ILUSetTriSolve", args.ilu_tri_solve,
          [=] { return HYPRE_ILUSetTriSolve(p, args.ilu_tri_solve); });
    set_i("ilu.lower_jacobi_iters", "HYPRE_ILUSetLowerJacobiIters", args.ilu_lower_jacobi_iters,
          [=] { return HYPRE_ILUSetLowerJacobiIters(p, args.ilu_lower_jacobi_iters); });
    set_i("ilu.upper_jacobi_iters", "HYPRE_ILUSetUpperJacobiIters", args.ilu_upper_jacobi_iters,
          [=] { return HYPRE_ILUSetUpperJacobiIters(p, args.ilu_upper_jacobi_iters); });
    set_i("ilu.schur_max_iter", "HYPRE_ILUSetSchurMaxIter", args.ilu_schur_max_iter,
          [=] { return HYPRE_ILUSetSchurMaxIter(p, args.ilu_schur_max_iter); });
    set_r("ilu.nsh_drop_threshold", "HYPRE_ILUSetNSHDropThreshold", args.ilu_nsh_drop_threshold,
          [=] { return HYPRE_ILUSetNSHDropThreshold(p, args.ilu_nsh_drop_threshold); });
  } else if (args.preconditioner == "fsai") {
    check_hypre(HYPRE_FSAICreate(&objects.preconditioner), "FSAICreate");
    const auto p = objects.preconditioner;
    set_i("preconditioner.max_iter", "HYPRE_FSAISetMaxIterations", 1,
          [=] { return HYPRE_FSAISetMaxIterations(p, 1); });
    set_r("preconditioner.tolerance", "HYPRE_FSAISetTolerance", 0.0,
          [=] { return HYPRE_FSAISetTolerance(p, 0.0); });
    set_i("preconditioner.print_level", "HYPRE_FSAISetPrintLevel", 0,
          [=] { return HYPRE_FSAISetPrintLevel(p, 0); });
    set_i("preconditioner.zero_guess", "HYPRE_FSAISetZeroGuess", 1,
          [=] { return HYPRE_FSAISetZeroGuess(p, 1); });
    set_i("fsai.algo_type", "HYPRE_FSAISetAlgoType", args.fsai_algo_type,
          [=] { return HYPRE_FSAISetAlgoType(p, args.fsai_algo_type); });
    set_i("fsai.max_steps", "HYPRE_FSAISetMaxSteps", args.fsai_max_steps,
          [=] { return HYPRE_FSAISetMaxSteps(p, args.fsai_max_steps); });
    set_i("fsai.max_step_size", "HYPRE_FSAISetMaxStepSize", args.fsai_max_step_size,
          [=] { return HYPRE_FSAISetMaxStepSize(p, args.fsai_max_step_size); });
    set_i("fsai.max_nnz_row", "HYPRE_FSAISetMaxNnzRow", args.fsai_max_nnz_row,
          [=] { return HYPRE_FSAISetMaxNnzRow(p, args.fsai_max_nnz_row); });
    set_i("fsai.num_levels", "HYPRE_FSAISetNumLevels", args.fsai_num_levels,
          [=] { return HYPRE_FSAISetNumLevels(p, args.fsai_num_levels); });
    set_r("fsai.threshold", "HYPRE_FSAISetThreshold", args.fsai_threshold,
          [=] { return HYPRE_FSAISetThreshold(p, args.fsai_threshold); });
    set_r("fsai.kap_tolerance", "HYPRE_FSAISetKapTolerance", args.fsai_kap_tolerance,
          [=] { return HYPRE_FSAISetKapTolerance(p, args.fsai_kap_tolerance); });
    set_i("fsai.eig_max_iters", "HYPRE_FSAISetEigMaxIters", args.fsai_eig_max_iters,
          [=] { return HYPRE_FSAISetEigMaxIters(p, args.fsai_eig_max_iters); });
  }

  HYPRE_ClearAllErrors();
  if (args.solver == "pcg") check_hypre(HYPRE_ParCSRPCGCreate(MPI_COMM_WORLD, &objects.krylov), "PCGCreate");
  else if (args.solver == "gmres") check_hypre(HYPRE_ParCSRGMRESCreate(MPI_COMM_WORLD, &objects.krylov), "GMRESCreate");
  else if (args.solver == "fgmres") check_hypre(HYPRE_ParCSRFlexGMRESCreate(MPI_COMM_WORLD, &objects.krylov), "FlexGMRESCreate");
  else check_hypre(HYPRE_ParCSRBiCGSTABCreate(MPI_COMM_WORLD, &objects.krylov), "BiCGSTABCreate");
  const auto k = objects.krylov;

  if (args.solver == "pcg") {
    set_r("solver.rtol", "HYPRE_ParCSRPCGSetTol", args.rtol, [=] { return HYPRE_ParCSRPCGSetTol(k, args.rtol); });
    set_r("solver.atol", "HYPRE_ParCSRPCGSetAbsoluteTol", args.atol, [=] { return HYPRE_ParCSRPCGSetAbsoluteTol(k, args.atol); });
    set_i("solver.max_iter", "HYPRE_ParCSRPCGSetMaxIter", args.max_iter, [=] { return HYPRE_ParCSRPCGSetMaxIter(k, args.max_iter); });
    set_i("solver.two_norm", "HYPRE_ParCSRPCGSetTwoNorm", 1, [=] { return HYPRE_ParCSRPCGSetTwoNorm(k, 1); });
    set_i("solver.rel_change", "HYPRE_ParCSRPCGSetRelChange", 0, [=] { return HYPRE_ParCSRPCGSetRelChange(k, 0); });
    set_i("solver.logging", "HYPRE_ParCSRPCGSetLogging", 0, [=] { return HYPRE_ParCSRPCGSetLogging(k, 0); });
    set_i("solver.print_level", "HYPRE_ParCSRPCGSetPrintLevel", 0, [=] { return HYPRE_ParCSRPCGSetPrintLevel(k, 0); });
    attach_readback<HYPRE_Int>(receipts, "solver.max_iter",
        [=](HYPRE_Int* out) { return HYPRE_PCGGetMaxIter(k, out); });
  } else if (args.solver == "gmres") {
    set_r("solver.rtol", "HYPRE_ParCSRGMRESSetTol", args.rtol, [=] { return HYPRE_ParCSRGMRESSetTol(k, args.rtol); });
    set_r("solver.atol", "HYPRE_ParCSRGMRESSetAbsoluteTol", args.atol, [=] { return HYPRE_ParCSRGMRESSetAbsoluteTol(k, args.atol); });
    set_i("solver.max_iter", "HYPRE_ParCSRGMRESSetMaxIter", args.max_iter, [=] { return HYPRE_ParCSRGMRESSetMaxIter(k, args.max_iter); });
    set_i("solver.krylov_dim", "HYPRE_ParCSRGMRESSetKDim", args.krylov_dim, [=] { return HYPRE_ParCSRGMRESSetKDim(k, args.krylov_dim); });
    set_i("solver.logging", "HYPRE_ParCSRGMRESSetLogging", 0, [=] { return HYPRE_ParCSRGMRESSetLogging(k, 0); });
    set_i("solver.print_level", "HYPRE_ParCSRGMRESSetPrintLevel", 0, [=] { return HYPRE_ParCSRGMRESSetPrintLevel(k, 0); });
    attach_readback<HYPRE_Int>(receipts, "solver.max_iter",
        [=](HYPRE_Int* out) { return HYPRE_GMRESGetMaxIter(k, out); });
  } else if (args.solver == "fgmres") {
    set_r("solver.rtol", "HYPRE_ParCSRFlexGMRESSetTol", args.rtol, [=] { return HYPRE_ParCSRFlexGMRESSetTol(k, args.rtol); });
    set_r("solver.atol", "HYPRE_ParCSRFlexGMRESSetAbsoluteTol", args.atol, [=] { return HYPRE_ParCSRFlexGMRESSetAbsoluteTol(k, args.atol); });
    set_i("solver.max_iter", "HYPRE_ParCSRFlexGMRESSetMaxIter", args.max_iter, [=] { return HYPRE_ParCSRFlexGMRESSetMaxIter(k, args.max_iter); });
    set_i("solver.krylov_dim", "HYPRE_ParCSRFlexGMRESSetKDim", args.krylov_dim, [=] { return HYPRE_ParCSRFlexGMRESSetKDim(k, args.krylov_dim); });
    set_i("solver.logging", "HYPRE_ParCSRFlexGMRESSetLogging", 0, [=] { return HYPRE_ParCSRFlexGMRESSetLogging(k, 0); });
    set_i("solver.print_level", "HYPRE_ParCSRFlexGMRESSetPrintLevel", 0, [=] { return HYPRE_ParCSRFlexGMRESSetPrintLevel(k, 0); });
    attach_readback<HYPRE_Int>(receipts, "solver.max_iter",
        [=](HYPRE_Int* out) { return HYPRE_FlexGMRESGetMaxIter(k, out); });
  } else {
    set_r("solver.rtol", "HYPRE_ParCSRBiCGSTABSetTol", args.rtol, [=] { return HYPRE_ParCSRBiCGSTABSetTol(k, args.rtol); });
    set_r("solver.atol", "HYPRE_ParCSRBiCGSTABSetAbsoluteTol", args.atol, [=] { return HYPRE_ParCSRBiCGSTABSetAbsoluteTol(k, args.atol); });
    set_i("solver.max_iter", "HYPRE_ParCSRBiCGSTABSetMaxIter", args.max_iter, [=] { return HYPRE_ParCSRBiCGSTABSetMaxIter(k, args.max_iter); });
    set_i("solver.logging", "HYPRE_ParCSRBiCGSTABSetLogging", 0, [=] { return HYPRE_ParCSRBiCGSTABSetLogging(k, 0); });
    set_i("solver.print_level", "HYPRE_ParCSRBiCGSTABSetPrintLevel", 0, [=] { return HYPRE_ParCSRBiCGSTABSetPrintLevel(k, 0); });
  }

  if (args.preconditioner != "none") {
    HYPRE_PtrToParSolverFcn solve_function = nullptr;
    HYPRE_PtrToParSolverFcn setup_function = nullptr;
    if (args.preconditioner == "amg") {
      solve_function = HYPRE_BoomerAMGSolve;
      setup_function = HYPRE_BoomerAMGSetup;
    } else if (args.preconditioner == "ilu") {
      solve_function = HYPRE_ILUSolve;
      setup_function = HYPRE_ILUSetup;
    } else {
      solve_function = HYPRE_FSAISolve;
      setup_function = HYPRE_FSAISetup;
    }
    HYPRE_ClearAllErrors();
    HYPRE_Int attach_code = 0;
    if (args.solver == "pcg") attach_code = HYPRE_ParCSRPCGSetPrecond(k, solve_function, setup_function, objects.preconditioner);
    else if (args.solver == "gmres") attach_code = HYPRE_ParCSRGMRESSetPrecond(k, solve_function, setup_function, objects.preconditioner);
    else if (args.solver == "fgmres") attach_code = HYPRE_ParCSRFlexGMRESSetPrecond(k, solve_function, setup_function, objects.preconditioner);
    else attach_code = HYPRE_ParCSRBiCGSTABSetPrecond(k, solve_function, setup_function, objects.preconditioner);
    check_hypre(attach_code, "SetPrecond");
  }

  HYPRE_ClearAllErrors();
  HYPRE_Int setup_code = 0;
  if (args.solver == "pcg") setup_code = HYPRE_ParCSRPCGSetup(k, linear.matrix, linear.rhs, linear.solution);
  else if (args.solver == "gmres") setup_code = HYPRE_ParCSRGMRESSetup(k, linear.matrix, linear.rhs, linear.solution);
  else if (args.solver == "fgmres") setup_code = HYPRE_ParCSRFlexGMRESSetup(k, linear.matrix, linear.rhs, linear.solution);
  else setup_code = HYPRE_ParCSRBiCGSTABSetup(k, linear.matrix, linear.rhs, linear.solution);
  check_hypre(setup_code, "KrylovSetup");
}

struct ResidualCheck {
  bool finite = false;
  bool verified = false;
  double rhs_norm = 0.0;
  double residual_norm = 0.0;
  double relative_residual = 0.0;
};

double stable_norm(const std::vector<long double>& values) {
  long double scale = 0.0L;
  long double sumsq = 1.0L;
  for (const long double value : values) {
    const long double absolute = std::fabs(value);
    if (absolute == 0.0L) continue;
    if (scale < absolute) {
      const long double ratio = scale / absolute;
      sumsq = 1.0L + sumsq * ratio * ratio;
      scale = absolute;
    } else {
      const long double ratio = absolute / scale;
      sumsq += ratio * ratio;
    }
  }
  const long double norm = scale == 0.0L ? 0.0L : scale * std::sqrt(sumsq);
  return static_cast<double>(norm);
}

ResidualCheck verify_solution(const Input& input, const double* rhs,
                              const std::vector<double>& solution,
                              double rtol, double atol, double rhs_norm_floor) {
  std::vector<long double> residual(static_cast<std::size_t>(input.n));
  std::vector<long double> rhs_values(static_cast<std::size_t>(input.n));
  if (rhs == nullptr) throw std::runtime_error("residual verification RHS is null");
  bool finite = std::all_of(solution.begin(), solution.end(),
                            [](double value) { return std::isfinite(value); });
  if (!finite) return {};
  for (HYPRE_Int row = 0; row < input.n; ++row) {
    long double ax = 0.0L;
    for (std::int64_t offset = input.indptr[static_cast<std::size_t>(row)];
         offset < input.indptr[static_cast<std::size_t>(row + 1)]; ++offset) {
      ax += static_cast<long double>(input.data[static_cast<std::size_t>(offset)]) *
            static_cast<long double>(solution[static_cast<std::size_t>(
                input.indices[static_cast<std::size_t>(offset)])]);
    }
    rhs_values[static_cast<std::size_t>(row)] = rhs[row];
    residual[static_cast<std::size_t>(row)] = ax - rhs[row];
  }
  const double rhs_norm = stable_norm(rhs_values);
  const double residual_norm = stable_norm(residual);
  const double denominator = std::max(rhs_norm, rhs_norm_floor);
  const double relative = residual_norm / denominator;
  const double threshold = std::max(atol, rtol * denominator);
  finite = std::isfinite(rhs_norm) && std::isfinite(residual_norm) && std::isfinite(relative);
  return {finite, finite && residual_norm <= threshold, rhs_norm,
          residual_norm, relative};
}

struct RhsResult {
  HYPRE_Int rhs_index = 0;
  HYPRE_Int setup_generation = 0;
  std::string status;
  std::string initial_guess_effective;
  HYPRE_Int initial_guess_source_rhs = -1;
  HYPRE_Int iterations = -1;
  HYPRE_Int hypre_return_code = 0;
  double library_relative_residual = 0.0;
  bool library_relative_residual_valid = false;
  double solve_time_sec = 0.0;
  ResidualCheck check;
};

HYPRE_Int solve_one(const Args& args, const SolverObjects& objects,
                    LinearObjects& linear) {
  if (args.solver == "pcg") return HYPRE_ParCSRPCGSolve(objects.krylov, linear.matrix, linear.rhs, linear.solution);
  if (args.solver == "gmres") return HYPRE_ParCSRGMRESSolve(objects.krylov, linear.matrix, linear.rhs, linear.solution);
  if (args.solver == "fgmres") return HYPRE_ParCSRFlexGMRESSolve(objects.krylov, linear.matrix, linear.rhs, linear.solution);
  return HYPRE_ParCSRBiCGSTABSolve(objects.krylov, linear.matrix, linear.rhs, linear.solution);
}

void solver_diagnostics(const Args& args, const SolverObjects& objects,
                        HYPRE_Int* iterations, HYPRE_Real* residual) {
  HYPRE_ClearAllErrors();
  HYPRE_Int iter_code = 0, residual_code = 0;
  if (args.solver == "pcg") {
    iter_code = HYPRE_ParCSRPCGGetNumIterations(objects.krylov, iterations);
    residual_code = HYPRE_ParCSRPCGGetFinalRelativeResidualNorm(objects.krylov, residual);
  } else if (args.solver == "gmres") {
    iter_code = HYPRE_ParCSRGMRESGetNumIterations(objects.krylov, iterations);
    residual_code = HYPRE_ParCSRGMRESGetFinalRelativeResidualNorm(objects.krylov, residual);
  } else if (args.solver == "fgmres") {
    iter_code = HYPRE_ParCSRFlexGMRESGetNumIterations(objects.krylov, iterations);
    residual_code = HYPRE_ParCSRFlexGMRESGetFinalRelativeResidualNorm(objects.krylov, residual);
  } else {
    iter_code = HYPRE_ParCSRBiCGSTABGetNumIterations(objects.krylov, iterations);
    residual_code = HYPRE_ParCSRBiCGSTABGetFinalRelativeResidualNorm(objects.krylov, residual);
  }
  if (iter_code != 0 || residual_code != 0) {
    *iterations = -1;
    *residual = std::numeric_limits<HYPRE_Real>::quiet_NaN();
  }
  HYPRE_ClearAllErrors();
}

std::vector<double> copy_par_vector_values(void* raw_vector, HYPRE_Int n) {
  if (!raw_vector || n < 1) {
    throw std::runtime_error("cannot copy an empty Krylov basis vector");
  }
  std::vector<HYPRE_BigInt> indices(static_cast<std::size_t>(n));
  for (HYPRE_Int index = 0; index < n; ++index) {
    indices[static_cast<std::size_t>(index)] = index;
  }
  std::vector<HYPRE_Complex> values(static_cast<std::size_t>(n));
  HYPRE_ClearAllErrors();
  check_hypre(HYPRE_ParVectorGetValues(
                  static_cast<HYPRE_ParVector>(raw_vector), n, indices.data(),
                  values.data()),
              "ParVectorGetValues for Krylov recycling");
  std::vector<double> output(static_cast<std::size_t>(n));
  for (HYPRE_Int index = 0; index < n; ++index) {
#if defined(HYPRE_COMPLEX)
    const double value = static_cast<double>(std::real(
        values[static_cast<std::size_t>(index)]));
#else
    const double value = static_cast<double>(
        values[static_cast<std::size_t>(index)]);
#endif
    if (!std::isfinite(value)) {
      throw std::runtime_error("Krylov basis export contains a non-finite value");
    }
    output[static_cast<std::size_t>(index)] = value;
  }
  return output;
}

std::vector<std::vector<double>> capture_krylov_basis(
    const Args& args, const SolverObjects& objects, HYPRE_Int n,
    HYPRE_Int iterations) {
  if (iterations <= 0 || (args.solver != "gmres" && args.solver != "fgmres")) {
    return {};
  }
  HYPRE_Int k_dim = 0;
  void** vectors = nullptr;
  if (args.solver == "gmres") {
    auto* data = reinterpret_cast<PinnedGMRESDataPrefix*>(objects.krylov);
    k_dim = data->k_dim;
    vectors = data->p;
  } else {
    auto* data = reinterpret_cast<PinnedFlexGMRESDataPrefix*>(objects.krylov);
    k_dim = data->k_dim;
    vectors = data->p;
  }
  if (k_dim < 1 || vectors == nullptr) {
    throw std::runtime_error("verified Krylov solve did not retain an Arnoldi basis");
  }
  HYPRE_Int active = iterations % k_dim;
  if (active == 0) active = std::min(iterations, k_dim);
  active = std::min(active, k_dim);
  std::vector<std::vector<double>> output;
  output.reserve(static_cast<std::size_t>(active));
  for (HYPRE_Int index = 0; index < active; ++index) {
    output.push_back(copy_par_vector_values(vectors[index], n));
  }
  return output;
}

std::vector<double> csr_matvec(const Input& input,
                               const std::vector<double>& vector) {
  if (vector.size() != static_cast<std::size_t>(input.n)) {
    throw std::runtime_error("recycled vector dimension does not match matrix");
  }
  std::vector<double> output(static_cast<std::size_t>(input.n), 0.0);
  for (HYPRE_Int row = 0; row < input.n; ++row) {
    long double value = 0.0L;
    for (std::int64_t offset = input.indptr[static_cast<std::size_t>(row)];
         offset < input.indptr[static_cast<std::size_t>(row + 1)]; ++offset) {
      value += static_cast<long double>(
                   input.data[static_cast<std::size_t>(offset)]) *
               static_cast<long double>(vector[static_cast<std::size_t>(
                   input.indices[static_cast<std::size_t>(offset)])]);
    }
    output[static_cast<std::size_t>(row)] = static_cast<double>(value);
  }
  return output;
}

double dot_product(const std::vector<double>& left,
                   const std::vector<double>& right) {
  if (left.size() != right.size()) {
    throw std::runtime_error("recycling dot-product vectors do not align");
  }
  long double value = 0.0L;
  for (std::size_t index = 0; index < left.size(); ++index) {
    value += static_cast<long double>(left[index]) *
             static_cast<long double>(right[index]);
  }
  return static_cast<double>(value);
}

struct RecycleProjectionResult {
  HYPRE_Int dimension_used = 0;
  double residual_before = 0.0;
  double residual_after = 0.0;
};

RecycleProjectionResult apply_recycled_projection(
    const Input& input, const std::vector<double>& rhs,
    const std::vector<std::vector<double>>& prior_basis,
    HYPRE_Int requested_dimension, std::vector<double>& initial_guess) {
  if (requested_dimension < 1 || prior_basis.empty()) {
    throw std::runtime_error("Krylov recycling was requested without a verified basis");
  }
  if (rhs.size() != static_cast<std::size_t>(input.n) ||
      initial_guess.size() != rhs.size()) {
    throw std::runtime_error("Krylov recycling vectors do not match the new system");
  }
  std::vector<double> residual = rhs;
  const auto initial_product = csr_matvec(input, initial_guess);
  for (std::size_t index = 0; index < residual.size(); ++index) {
    residual[index] -= initial_product[index];
  }
  const double residual_before = std::sqrt(std::max(0.0, dot_product(residual, residual)));
  const HYPRE_Int maximum = std::min<HYPRE_Int>(
      requested_dimension, static_cast<HYPRE_Int>(prior_basis.size()));
  std::vector<std::vector<double>> selected_basis;
  std::vector<std::vector<double>> q_columns;
  std::vector<std::vector<double>> upper;
  selected_basis.reserve(static_cast<std::size_t>(maximum));
  q_columns.reserve(static_cast<std::size_t>(maximum));
  for (HYPRE_Int candidate = 0; candidate < maximum; ++candidate) {
    const auto& basis = prior_basis[static_cast<std::size_t>(candidate)];
    auto work = csr_matvec(input, basis);
    std::vector<double> coefficients(q_columns.size(), 0.0);
    for (std::size_t previous = 0; previous < q_columns.size(); ++previous) {
      coefficients[previous] = dot_product(q_columns[previous], work);
      for (std::size_t row = 0; row < work.size(); ++row) {
        work[row] -= coefficients[previous] * q_columns[previous][row];
      }
    }
    const double norm = std::sqrt(std::max(0.0, dot_product(work, work)));
    const double original_norm = std::sqrt(std::max(
        0.0, dot_product(csr_matvec(input, basis), csr_matvec(input, basis))));
    if (!std::isfinite(norm) || norm <= 1.0e-12 * std::max(1.0, original_norm)) {
      continue;
    }
    for (double& value : work) value /= norm;
    for (auto& row : upper) row.push_back(0.0);
    upper.push_back(std::vector<double>(q_columns.size() + 1U, 0.0));
    const std::size_t column = q_columns.size();
    for (std::size_t previous = 0; previous < column; ++previous) {
      upper[previous][column] = coefficients[previous];
    }
    upper[column][column] = norm;
    selected_basis.push_back(basis);
    q_columns.push_back(std::move(work));
  }
  if (q_columns.empty()) {
    throw std::runtime_error("recycled Krylov basis is rank deficient on the new matrix");
  }
  std::vector<double> coefficients(q_columns.size(), 0.0);
  for (std::size_t row = 0; row < q_columns.size(); ++row) {
    coefficients[row] = dot_product(q_columns[row], residual);
  }
  for (std::size_t reverse = coefficients.size(); reverse-- > 0;) {
    for (std::size_t column = reverse + 1; column < coefficients.size(); ++column) {
      coefficients[reverse] -= upper[reverse][column] * coefficients[column];
    }
    if (!std::isfinite(upper[reverse][reverse]) || upper[reverse][reverse] <= 0.0) {
      throw std::runtime_error("recycled Krylov projection triangular solve failed");
    }
    coefficients[reverse] /= upper[reverse][reverse];
  }
  for (std::size_t column = 0; column < selected_basis.size(); ++column) {
    for (std::size_t row = 0; row < initial_guess.size(); ++row) {
      initial_guess[row] += coefficients[column] * selected_basis[column][row];
    }
  }
  const auto final_product = csr_matvec(input, initial_guess);
  std::vector<double> final_residual = rhs;
  for (std::size_t index = 0; index < final_residual.size(); ++index) {
    final_residual[index] -= final_product[index];
  }
  const double residual_after = std::sqrt(
      std::max(0.0, dot_product(final_residual, final_residual)));
  if (!std::isfinite(residual_after) ||
      residual_after > residual_before * (1.0 + 1.0e-10) + 1.0e-14) {
    throw std::runtime_error("recycled Krylov projection increased the true residual");
  }
  return {static_cast<HYPRE_Int>(selected_basis.size()), residual_before,
          residual_after};
}

void write_npy_2d(const std::string& path, const std::vector<double>& values,
                  std::size_t rows, std::size_t columns) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot create solution file");
  std::ostringstream header;
  header << "{'descr': '<f8', 'fortran_order': False, 'shape': (" << rows
         << ", " << columns << "), }";
  std::string text = header.str();
  const std::size_t padding = 16U - ((10U + text.size() + 1U) % 16U);
  text.append(padding, ' ');
  text.push_back('\n');
  if (text.size() > std::numeric_limits<std::uint16_t>::max()) {
    throw std::runtime_error("NPY header too large");
  }
  out.write("\x93NUMPY", 6);
  const unsigned char version[2] = {1, 0};
  out.write(reinterpret_cast<const char*>(version), 2);
  const auto length = static_cast<std::uint16_t>(text.size());
  const unsigned char length_bytes[2] = {
      static_cast<unsigned char>(length & 0xffU),
      static_cast<unsigned char>((length >> 8U) & 0xffU)};
  out.write(reinterpret_cast<const char*>(length_bytes), 2);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(double)));
  if (!out) throw std::runtime_error("cannot write solution file");
}

std::int64_t peak_rss_bytes() {
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss < 0) return -1;
#if defined(__APPLE__)
  // Darwin reports ru_maxrss in bytes; Linux reports kilobytes.
  return static_cast<std::int64_t>(usage.ru_maxrss);
#else
  return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;
#endif
}

void write_result(const Args& args, const Input& input,
                  const std::vector<double>& setup_times,
                  const std::vector<RhsResult>& rhs_results,
                  const std::vector<Receipt>& receipts,
                  double matrix_assembly_sec, double session_wall_sec,
                  HYPRE_Int openmp_probe_threads) {
  std::ofstream out(args.result, std::ios::trunc);
  if (!out) throw std::runtime_error("cannot create result file");
  out << std::setprecision(17)
      << "{\"apply_block_size\":1,\"backend_version\":\"" << kBackendVersion
      << "\",\"hypre_commit\":\"" << AUTOPCG_HYPRE_COMMIT
      << "\",\"initial_guess_policy\":\"" << json_escape(args.initial_guess_policy)
      << "\",\"matrix_assembly_time_sec\":" << matrix_assembly_sec
      << ",\"mpi_ranks\":1,\"nnz\":" << input.nnz
      << ",\"nrhs\":" << input.nrhs
      << ",\"openmp_probe_threads\":" << openmp_probe_threads
      << ",\"peak_rss_bytes\":" << peak_rss_bytes()
      << ",\"preconditioner\":\"" << json_escape(args.preconditioner)
      << "\",\"receipts\":[";
  for (std::size_t i = 0; i < receipts.size(); ++i) {
    if (i) out << ',';
    const auto& item = receipts[i];
    out << "{\"assurance\":\"" << item.assurance << "\",\"field\":\""
        << json_escape(item.field) << "\",\"global_error\":" << item.global_error
        << ",\"readback\":" << item.readback_json << ",\"return_code\":"
        << item.return_code << ",\"setup_generation\":" << item.setup_generation
        << ",\"symbol\":\"" << item.symbol << "\",\"value\":" << item.value_json << '}';
  }
  out << "],\"rhs_per_setup\":" << args.rhs_per_setup << ",\"rhs_results\":[";
  for (std::size_t i = 0; i < rhs_results.size(); ++i) {
    if (i) out << ',';
    const auto& item = rhs_results[i];
    out << "{\"hypre_return_code\":" << item.hypre_return_code
        << ",\"initial_guess_effective\":\"" << item.initial_guess_effective
        << "\",\"initial_guess_source_rhs\":";
    if (item.initial_guess_source_rhs < 0) out << "null";
    else out << item.initial_guess_source_rhs;
    out << ",\"iterations\":" << item.iterations
        << ",\"library_relative_residual\":";
    if (item.library_relative_residual_valid) out << item.library_relative_residual;
    else out << "null";
    out << ",\"native_residual_finite\":" << (item.check.finite ? "true" : "false")
        << ",\"native_residual_norm\":";
    if (item.check.finite) out << item.check.residual_norm; else out << "null";
    out << ",\"native_rhs_norm\":";
    if (item.check.finite) out << item.check.rhs_norm; else out << "null";
    out << ",\"native_true_relative_residual\":";
    if (item.check.finite) out << item.check.relative_residual; else out << "null";
    out << ",\"native_verified\":" << (item.check.verified ? "true" : "false")
        << ",\"rhs_index\":" << item.rhs_index
        << ",\"setup_generation\":" << item.setup_generation
        << ",\"solve_time_sec\":" << item.solve_time_sec
        << ",\"status\":\"" << item.status << "\"}";
  }
  out << "],\"schema_version\":\"" << kNativeSchema
      << "\",\"session_wall_time_sec\":" << session_wall_sec
      << ",\"setup_count\":" << setup_times.size() << ",\"setup_times_sec\":[";
  for (std::size_t i = 0; i < setup_times.size(); ++i) {
    if (i) out << ',';
    out << setup_times[i];
  }
  out << "],\"shape\":[" << input.n << ',' << input.n
      << "],\"solution_file\":\"" << json_escape(args.solution)
      << "\",\"solver\":\"" << json_escape(args.solver)
      << "\",\"trusted_spd\":" << (args.trusted_spd ? "true" : "false")
      << "}\n";
  if (!out) throw std::runtime_error("cannot write result file");
}

void print_identity_json() {
  int mpi_initialized = 0;
  MPI_Initialized(&mpi_initialized);
  bool own_mpi = false;
  if (!mpi_initialized) {
    int argc = 0;
    char** argv = nullptr;
    MPI_Init(&argc, &argv);
    own_mpi = true;
  }
  HYPRE_Initialize();
  HYPRE_Int major = 0, minor = 0, patch = 0, single = 0;
  HYPRE_VersionNumber(&major, &minor, &patch, &single);
  std::cout << "{\"backend_version\":\"" << kBackendVersion
            << "\",\"hypre_commit\":\"" << AUTOPCG_HYPRE_COMMIT
            << "\",\"hypre_version\":[" << major << ',' << minor << ',' << patch
            << "],\"input_schema\":\"AUTOPCGHYPNAT01\",\"native_result_schema\":\""
            << kNativeSchema << "\"}\n";
  HYPRE_Finalize();
  if (own_mpi) MPI_Finalize();
}

std::string session_receipts_json(const std::vector<Receipt>& receipts) {
  std::ostringstream out;
  out << '[';
  for (std::size_t index = 0; index < receipts.size(); ++index) {
    if (index) out << ',';
    const auto& item = receipts[index];
    out << "{\"assurance\":\"" << json_escape(item.assurance)
        << "\",\"field\":\"" << json_escape(item.field)
        << "\",\"global_error\":" << item.global_error
        << ",\"readback\":" << item.readback_json
        << ",\"return_code\":" << item.return_code
        << ",\"setup_generation\":" << item.setup_generation
        << ",\"symbol\":\"" << json_escape(item.symbol)
        << "\",\"value\":" << item.value_json << '}';
  }
  out << ']';
  return out.str();
}

std::pair<std::int64_t, std::int64_t> decode_i64_pair(
    const std::vector<unsigned char>& payload, const char* label) {
  if (payload.size() != 2 * sizeof(std::int64_t)) {
    throw std::runtime_error(std::string(label) + " has an invalid length");
  }
  std::int64_t first = 0, second = 0;
  std::memcpy(&first, payload.data(), sizeof(first));
  std::memcpy(&second, payload.data() + sizeof(first), sizeof(second));
  return {first, second};
}

SolveCommandPayload decode_solve_command(
    const std::vector<unsigned char>& payload, HYPRE_Int n) {
  if (payload.size() != sizeof(SolveCommandPayload)) {
    throw std::runtime_error("solve command has an invalid length");
  }
  SolveCommandPayload command{};
  std::memcpy(&command, payload.data(), sizeof(command));
  const auto int_max = static_cast<std::int64_t>(
      std::numeric_limits<HYPRE_Int>::max());
  if (command.rhs_ordinal < 0 || command.rhs_ordinal > int_max ||
      command.initial_guess_source_rhs < -2 ||
      command.initial_guess_source_rhs > int_max ||
      command.element_count != static_cast<std::uint64_t>(n) ||
      command.element_count > std::numeric_limits<std::uint64_t>::max() / 16U ||
      command.payload_size != command.element_count *
          (command.initial_guess_source_rhs == -2 ? 16U : 8U)) {
    throw std::runtime_error("solve command RHS identity or length is invalid");
  }
  return command;
}

AdvanceMatrixCommandPayload decode_advance_matrix_command(
    const std::vector<unsigned char>& payload, HYPRE_Int current_n,
    std::int64_t current_sequence_position) {
  if (payload.size() != sizeof(AdvanceMatrixCommandPayload)) {
    throw std::runtime_error("advance-matrix command has an invalid length");
  }
  AdvanceMatrixCommandPayload command{};
  std::memcpy(&command, payload.data(), sizeof(command));
  const auto int_max = static_cast<std::uint64_t>(
      std::numeric_limits<HYPRE_Int>::max());
  if (command.target_sequence_position != current_sequence_position + 1 ||
      command.n != static_cast<std::uint64_t>(current_n) ||
      command.n == 0U || command.nnz == 0U || command.n > int_max ||
      command.nnz > int_max || command.reuse_preconditioner_setup != 1U ||
      command.recycle_dimension > int_max) {
    throw std::runtime_error("advance-matrix lifecycle contract is invalid");
  }
  return command;
}

struct RhsTransfer {
  std::vector<double> rhs;
  std::vector<double> external_initial_guess;
};

RhsTransfer read_rhs_frame(int descriptor,
                           const SolveCommandPayload& command) {
  RhsFrameHeader header{};
  read_fd_exact(descriptor, &header, sizeof(header), "RHS frame header");
  if (std::memcmp(header.magic, kRhsFrameMagic, sizeof(header.magic)) != 0 ||
      header.version != kSessionProtocolVersion || header.reserved != 0U ||
      header.rhs_ordinal != command.rhs_ordinal ||
      header.element_count != command.element_count ||
      header.payload_size != command.payload_size ||
      std::memcmp(header.rhs_sha256, command.rhs_sha256,
                  sizeof(header.rhs_sha256)) != 0) {
    throw std::runtime_error("RHS frame does not match its solve command");
  }
  if (header.element_count > static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max() / sizeof(double))) {
    throw std::runtime_error("RHS frame allocation size overflows");
  }
  const std::size_t payload_count = static_cast<std::size_t>(
      header.payload_size / sizeof(double));
  std::vector<double> payload(payload_count);
  read_fd_exact(descriptor, payload.data(), payload.size() * sizeof(double),
                "RHS frame payload");
  if (!std::all_of(payload.begin(), payload.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::runtime_error("RHS frame contains a non-finite value");
  }
  const std::size_t count = static_cast<std::size_t>(header.element_count);
  RhsTransfer transfer;
  transfer.rhs.assign(payload.begin(), payload.begin() + count);
  if (command.initial_guess_source_rhs == -2) {
    transfer.external_initial_guess.assign(payload.begin() + count, payload.end());
  }
  const auto observed_sha256 = canonical_rhs_sha256(transfer.rhs);
  if (std::memcmp(observed_sha256.data(), header.rhs_sha256,
                  observed_sha256.size()) != 0) {
    throw std::runtime_error("RHS frame canonical SHA-256 mismatch");
  }
  return transfer;
}

int run_persistent_session(int argc, char** argv) {
  SessionStartup startup;
  bool startup_parsed = false;
  bool mpi_initialized = false;
  bool hypre_initialized = false;
  LinearObjects linear;
  LinearObjects retained_setup_linear;
  SolverObjects solvers;
  Args active_args;
  std::uint64_t active_sequence = 0;
  std::uint32_t active_command_type = 0;
  try {
    startup = parse_session_startup(argc, argv);
    startup_parsed = true;
    unsigned char gate = 0;
    read_fd_exact(startup.gate_fd, &gate, 1, "resource-guard gate");
    ::close(startup.gate_fd);
    startup.gate_fd = -1;
    if (gate != static_cast<unsigned char>('G')) {
      throw std::runtime_error("resource-guard gate rejected startup");
    }

    Args phase_args;
    phase_args.phase_file = startup.phase_file;
    write_phase(phase_args, "session_input_decode");
#if defined(__APPLE__)
    // macOS has no /proc.  devfs exposes the same descriptors under /dev/fd and
    // supports open() on them for reading; only exec() is refused there, which
    // this path does not need.
    const std::string input_path =
        "/dev/fd/" + std::to_string(static_cast<long long>(startup.input_fd));
#else
    const std::string input_path =
        "/proc/self/fd/" + std::to_string(static_cast<long long>(startup.input_fd));
#endif
    SessionMatrixInput session_input = read_session_matrix_input(input_path);
    Input input = std::move(session_input.matrix);
    autopcg::Sha256::Digest current_operator_sha256 =
        session_input.operator_sha256;
    ::close(startup.input_fd);
    startup.input_fd = -1;

    const char* omp_threads = std::getenv("OMP_NUM_THREADS");
    const char* omp_dynamic = std::getenv("OMP_DYNAMIC");
    if (!omp_threads || std::string(omp_threads) != "1" || !omp_dynamic ||
        (std::string(omp_dynamic) != "FALSE" && std::string(omp_dynamic) != "false" &&
         std::string(omp_dynamic) != "0")) {
      throw std::runtime_error("persistent session requires OMP_NUM_THREADS=1 and OMP_DYNAMIC=FALSE");
    }
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    HYPRE_Int observed_threads = 0;
#pragma omp parallel
    {
#pragma omp single
      observed_threads = omp_get_num_threads();
    }
    if (observed_threads != 1 || omp_get_max_threads() != 1) {
      throw std::runtime_error("persistent-session OpenMP one-thread probe failed");
    }

    write_phase(phase_args, "session_runtime_initialization");
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    mpi_initialized = true;
    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1 || provided < MPI_THREAD_FUNNELED) {
      throw std::runtime_error("persistent session requires one MPI rank and FUNNELED support");
    }
    check_hypre(HYPRE_Initialize(), "HYPRE_Initialize");
    hypre_initialized = true;
    check_hypre(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), "HYPRE_SetMemoryLocation");
    check_hypre(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), "HYPRE_SetExecutionPolicy");

    write_phase(phase_args, "session_matrix_assembly");
    const auto assembly_start = Clock::now();
    linear = assemble_linear_objects(input);
    const double assembly_time = elapsed(assembly_start);
    std::ostringstream hello;
    hello << std::setprecision(17)
          << "{\"assembly_time_sec\":" << assembly_time
          << ",\"backend_version\":\"" << kBackendVersion
          << "\",\"hypre_commit\":\"" << AUTOPCG_HYPRE_COMMIT
          << "\",\"hypre_version\":[3,1,0],\"matrix_input_schema\":\""
          << kSessionMatrixSchema << "\",\"matrix_sha256\":\""
          << digest_hex(current_operator_sha256)
          << "\",\"mpi_ranks\":1,\"n\":" << input.n
          << ",\"nnz\":" << input.nnz
          << ",\"omp_threads\":" << observed_threads
          << ",\"peak_rss_bytes\":" << peak_rss_bytes()
          << ",\"pid\":" << static_cast<long long>(getpid())
          << ",\"protocol_version\":" << kSessionProtocolVersion
          << ",\"rhs_resident_capacity\":1,\"rhs_transport_schema\":\""
          << kRhsTransportSchema << "\",\"rhs_values_received\":0"
          << ",\"schema_version\":\"autopcg-hypre-native-session-hello-v5\"}";
    write_session_json(startup.event_fd, kEventHello, 0, hello.str());
    write_phase(phase_args, "session_idle");

    HYPRE_Int generation = -1;
    bool setup_active = false;
    bool pending_ack = false;
    HYPRE_Int pending_rhs = -1;
    bool pending_native_verified = false;
    std::vector<double> pending_solution;
    HYPRE_Int latest_verified_rhs = -1;
    std::vector<double> latest_verified_solution;
    std::map<HYPRE_Int, std::vector<std::vector<double>>>
        verified_krylov_bases;
    std::map<HYPRE_Int, std::vector<std::vector<double>>>
        prior_position_krylov_bases;
    std::vector<std::vector<double>> pending_krylov_basis;
    std::int64_t matrix_sequence_position = startup.initial_sequence_position;
    HYPRE_Int active_recycle_dimension = 0;
    autopcg::Sha256::Digest setup_source_operator_sha256{};

    while (true) {
      auto frame = read_session_frame(startup.command_fd, &active_sequence,
                                      &active_command_type);
      const auto& header = frame.first;
      const auto& payload = frame.second;
      if (pending_ack && header.type != kCommandAcknowledge) {
        throw std::runtime_error("solve result must be acknowledged before another command");
      }

      if (header.type == kCommandBuild) {
        if (setup_active || pending_ack) {
          throw std::runtime_error("build requires no active setup or pending solution");
        }
        Args requested = decode_build_argv(payload);
        if (requested.phase_file != startup.phase_file || requested.rhs_per_setup != 1) {
          throw std::runtime_error("persistent build argument envelope drifted");
        }
        ++generation;
        write_phase(phase_args, "session_setup", generation);
        HYPRE_ClearAllErrors();
        // Setup must not inspect a future RHS in ordered-disclosure/stream
        // workloads.  Krylov and preconditioner construction gets a valid
        // vector layout with neutral values; the selected RHS is installed
        // only when its solve command arrives.
        check_hypre(HYPRE_ParVectorSetConstantValues(linear.rhs, 0.0),
                    "ParVectorSetConstantValues RHS before persistent setup");
        check_hypre(HYPRE_ParVectorSetConstantValues(linear.solution, 0.0),
                    "ParVectorSetConstantValues before persistent setup");
        std::vector<Receipt> receipts;
        const auto setup_start = Clock::now();
        std::string setup_failure;
        try {
          build_solvers(requested, linear, generation, receipts, solvers);
        } catch (const std::runtime_error& error) {
          setup_failure = error.what();
          destroy_solvers(requested, solvers);
          receipts.clear();
        }
        const double setup_time = elapsed(setup_start);
        if (setup_failure.empty()) {
          active_args = requested;
          setup_active = true;
          setup_source_operator_sha256 = current_operator_sha256;
          active_recycle_dimension = 0;
          verified_krylov_bases.clear();
          prior_position_krylov_bases.clear();
        }
        std::ostringstream result;
        result << std::setprecision(17)
               << "{\"failure_message\":";
        if (setup_failure.empty()) result << "null";
        else result << "\"" << json_escape(setup_failure) << "\"";
        result << ",\"generation\":" << generation
               << ",\"effective_native_configuration_sha256\":\""
               << digest_hex(effective_configuration_sha256(requested)) << "\""
               << ",\"peak_rss_bytes\":" << peak_rss_bytes()
               << ",\"preconditioner\":\"" << json_escape(requested.preconditioner)
               << "\",\"receipts\":" << session_receipts_json(receipts)
               << ",\"schema_version\":\"autopcg-hypre-native-session-build-v5\""
               << ",\"setup_rhs_state\":\"zero\""
               << ",\"setup_time_sec\":" << setup_time
               << ",\"solver\":\"" << json_escape(requested.solver)
               << "\",\"status\":\""
               << (setup_failure.empty() ? "success" : "numerical_setup_failure")
               << "\",\"trusted_spd\":"
               << (requested.trusted_spd ? "true" : "false") << '}';
        write_session_json(startup.event_fd, kEventBuildResult, header.sequence,
                           result.str());
        write_phase(phase_args, "session_idle", generation);
      } else if (header.type == kCommandAdvanceMatrix) {
        if (!setup_active || pending_ack) {
          throw std::runtime_error(
              "advance-matrix requires an active verified setup and no pending solve");
        }
        const AdvanceMatrixCommandPayload requested =
            decode_advance_matrix_command(payload, input.n,
                                          matrix_sequence_position);
        if (active_args.preconditioner == "none") {
          throw std::runtime_error(
              "cross-matrix setup reuse requires a material preconditioner");
        }
        if (requested.recycle_dimension > 0U &&
            active_args.solver != "gmres" && active_args.solver != "fgmres") {
          throw std::runtime_error(
              "Krylov recycling is supported only for GMRES or FGMRES");
        }
        std::size_t recycle_dimension_available = 0;
        if (!verified_krylov_bases.empty()) {
          recycle_dimension_available =
              std::numeric_limits<std::size_t>::max();
          for (const auto& item : verified_krylov_bases) {
            recycle_dimension_available =
                std::min(recycle_dimension_available, item.second.size());
          }
        }
        if (requested.recycle_dimension > 0U &&
            (verified_krylov_bases.empty() ||
             recycle_dimension_available == 0U)) {
          throw std::runtime_error(
              "Krylov recycling requires an acknowledged prior Arnoldi basis");
        }
        write_phase(phase_args, "session_matrix_update", generation);
        SessionMatrixInput next_input = read_session_matrix_frame(startup.matrix_fd);
        if (next_input.matrix.n != input.n ||
            next_input.matrix.nnz != static_cast<HYPRE_Int>(requested.nnz) ||
            std::memcmp(next_input.operator_sha256.data(),
                        requested.operator_sha256,
                        next_input.operator_sha256.size()) != 0) {
          throw std::runtime_error(
              "matrix update frame does not match its lifecycle command");
        }
        const auto assembly_start = Clock::now();
        LinearObjects next_linear = assemble_linear_objects(next_input.matrix);
        const double update_assembly_time = elapsed(assembly_start);
        if (!retained_setup_linear.ij_matrix) {
          retained_setup_linear = linear;
          linear = LinearObjects{};
        } else {
          destroy_linear_objects(linear);
        }
        linear = next_linear;
        next_linear = LinearObjects{};
        input = std::move(next_input.matrix);
        const std::string prior_operator = digest_hex(current_operator_sha256);
        current_operator_sha256 = next_input.operator_sha256;
        matrix_sequence_position = requested.target_sequence_position;
        active_recycle_dimension = static_cast<HYPRE_Int>(
            requested.recycle_dimension);
        prior_position_krylov_bases = std::move(verified_krylov_bases);
        verified_krylov_bases.clear();
        latest_verified_rhs = -1;
        latest_verified_solution.clear();
        std::ostringstream result;
        result << std::setprecision(17)
               << "{\"assembly_time_sec\":" << update_assembly_time
               << ",\"krylov_recycle_dimension_available\":"
               << recycle_dimension_available
               << ",\"krylov_recycle_dimension_requested\":"
               << requested.recycle_dimension
               << ",\"matrix_sha256\":\""
               << digest_hex(current_operator_sha256)
               << "\",\"n\":" << input.n << ",\"nnz\":" << input.nnz
               << ",\"prior_matrix_sha256\":\"" << prior_operator
               << "\",\"schema_version\":\"autopcg-hypre-native-session-matrix-advance-v5\""
               << ",\"sequence_position\":" << matrix_sequence_position
               << ",\"setup_reused\":true"
               << ",\"setup_source_matrix_sha256\":\""
               << digest_hex(setup_source_operator_sha256) << "\"}";
        write_session_json(startup.event_fd, kEventMatrixAdvanced,
                           header.sequence, result.str());
        write_phase(phase_args, "session_idle", generation);
      } else if (header.type == kCommandSolve) {
        if (!setup_active) throw std::runtime_error("solve requires an active setup");
        const SolveCommandPayload requested = decode_solve_command(payload, input.n);
        const HYPRE_Int rhs_index = static_cast<HYPRE_Int>(requested.rhs_ordinal);
        const HYPRE_Int source_rhs = static_cast<HYPRE_Int>(
            requested.initial_guess_source_rhs);
        write_phase(phase_args, "session_rhs_receive", generation, rhs_index);
        RhsTransfer transfer = read_rhs_frame(startup.rhs_fd, requested);
        std::vector<double>& rhs_values = transfer.rhs;
        update_vector(linear.ij_rhs, linear.vector_indices,
                      rhs_values.data(), input.n);
        std::string effective_guess = "zero";
        std::string initial_guess_source_kind = "none";
        const HYPRE_Int requested_recycle_dimension = active_recycle_dimension;
        RecycleProjectionResult recycle_projection;
        if (source_rhs == -2) {
          if (transfer.external_initial_guess.size() !=
              static_cast<std::size_t>(input.n)) {
            throw std::runtime_error("external verified initial guess is incomplete");
          }
          if (requested_recycle_dimension > 0) {
            const auto basis = prior_position_krylov_bases.find(rhs_index);
            if (basis == prior_position_krylov_bases.end()) {
              throw std::runtime_error(
                  "Krylov recycling has no prior basis for this RHS ordinal");
            }
            recycle_projection = apply_recycled_projection(
                input, rhs_values, basis->second,
                requested_recycle_dimension, transfer.external_initial_guess);
          }
          update_vector(linear.ij_solution, linear.vector_indices,
                        transfer.external_initial_guess.data(), input.n);
          effective_guess = "previous_verified";
          initial_guess_source_kind = requested_recycle_dimension > 0
              ? "external_verified_q_plus_recycled_krylov"
              : "external_verified_q";
        } else if (source_rhs >= 0) {
          if (requested_recycle_dimension > 0) {
            throw std::runtime_error(
                "cross-matrix Krylov recycling requires an external verified Q solution");
          }
          if (source_rhs != latest_verified_rhs ||
              latest_verified_solution.size() != static_cast<std::size_t>(input.n)) {
            throw std::runtime_error("solve requested an unacknowledged initial guess");
          }
          update_vector(linear.ij_solution, linear.vector_indices,
                        latest_verified_solution.data(), input.n);
          effective_guess = "previous_verified";
          initial_guess_source_kind = "same_session_rhs";
        } else {
          if (requested_recycle_dimension > 0) {
            throw std::runtime_error(
                "cross-matrix Krylov recycling cannot use a zero initial guess");
          }
          HYPRE_ClearAllErrors();
          check_hypre(HYPRE_ParVectorSetConstantValues(linear.solution, 0.0),
                      "ParVectorSetConstantValues before persistent solve");
        }
        write_phase(phase_args, "session_apply", generation, rhs_index);
        HYPRE_ClearAllErrors();
        const auto solve_start = Clock::now();
        const HYPRE_Int solve_code = solve_one(active_args, solvers, linear);
        const double solve_time = elapsed(solve_start);
        const HYPRE_Int global_error = HYPRE_GetError();
        const HYPRE_Int combined_error = solve_code | global_error;
        const HYPRE_Int fatal_error = combined_error & ~HYPRE_ERROR_CONV;
        HYPRE_Int iterations = -1;
        HYPRE_Real library_residual = std::numeric_limits<HYPRE_Real>::quiet_NaN();
        solver_diagnostics(active_args, solvers, &iterations, &library_residual);
        HYPRE_ClearAllErrors();
        std::vector<double> solution(static_cast<std::size_t>(input.n));
        check_hypre(HYPRE_IJVectorGetValues(linear.ij_solution, input.n,
                                            linear.vector_indices.data(),
                                            solution.data()),
                    "IJVectorGetValues after persistent solve");
        const ResidualCheck check = verify_solution(input, rhs_values.data(), solution,
                                                     active_args.rtol,
                                                     active_args.atol,
                                                     active_args.rhs_norm_floor);
        const std::string status = fatal_error != 0 ? "native_solver_failure" :
            !check.finite ? "diverged" : check.verified ? "success" : "nonconvergence";
        pending_ack = true;
        pending_rhs = rhs_index;
        pending_native_verified = check.verified && fatal_error == 0;
        pending_krylov_basis = pending_native_verified
            ? capture_krylov_basis(active_args, solvers, input.n, iterations)
            : std::vector<std::vector<double>>{};
        std::ostringstream metadata;
        metadata << std::setprecision(17)
                 << "{\"cross_matrix_setup_reused\":"
                 << (matrix_sequence_position > 0 ? "true" : "false")
                 << ",\"generation\":" << generation
                 << ",\"hypre_return_code\":" << combined_error
                 << ",\"initial_guess_effective\":\"" << effective_guess
                 << "\",\"initial_guess_source_kind\":\""
                 << initial_guess_source_kind
                 << "\",\"initial_guess_source_rhs\":";
        if (source_rhs < 0) metadata << "null"; else metadata << source_rhs;
        metadata << ",\"iterations\":" << iterations
                 << ",\"krylov_recycle_dimension_requested\":"
                 << requested_recycle_dimension
                 << ",\"krylov_recycle_dimension_used\":"
                 << recycle_projection.dimension_used
                 << ",\"krylov_recycle_residual_after\":";
        if (requested_recycle_dimension > 0) {
          metadata << recycle_projection.residual_after;
        } else {
          metadata << "null";
        }
        metadata << ",\"krylov_recycle_residual_before\":";
        if (requested_recycle_dimension > 0) {
          metadata << recycle_projection.residual_before;
        } else {
          metadata << "null";
        }
        metadata << ",\"matrix_sequence_position\":"
                 << matrix_sequence_position
                 << ",\"library_relative_residual\":";
        if (std::isfinite(static_cast<double>(library_residual))) metadata << library_residual;
        else metadata << "null";
        metadata << ",\"native_residual_norm\":";
        if (check.finite) metadata << check.residual_norm; else metadata << "null";
        metadata << ",\"native_rhs_norm\":";
        if (check.finite) metadata << check.rhs_norm; else metadata << "null";
        metadata << ",\"native_true_relative_residual\":";
        if (check.finite) metadata << check.relative_residual; else metadata << "null";
        metadata << ",\"native_verified\":"
                 << (pending_native_verified ? "true" : "false")
                 << ",\"peak_rss_bytes\":" << peak_rss_bytes()
                 << ",\"rhs_element_count\":" << requested.element_count
                 << ",\"rhs_index\":" << rhs_index
                 << ",\"rhs_sha256\":\""
                 << digest_hex(canonical_rhs_sha256(rhs_values)) << "\""
                 << ",\"rhs_transport_schema\":\"" << kRhsTransportSchema << "\""
                 << ",\"schema_version\":\"autopcg-hypre-native-session-solve-v5\""
                 << ",\"setup_source_matrix_sha256\":\""
                 << digest_hex(setup_source_operator_sha256) << "\""
                 << ",\"solve_time_sec\":" << solve_time
                 << ",\"status\":\"" << status << "\"}";
        const std::string json = metadata.str();
        const std::uint64_t json_size = json.size();
        std::vector<unsigned char> response(sizeof(json_size) + json.size() +
                                            solution.size() * sizeof(double));
        std::memcpy(response.data(), &json_size, sizeof(json_size));
        std::memcpy(response.data() + sizeof(json_size), json.data(), json.size());
        std::memcpy(response.data() + sizeof(json_size) + json.size(),
                    solution.data(), solution.size() * sizeof(double));
        write_session_frame(startup.event_fd, kEventSolveResult, header.sequence,
                            response.data(), response.size());
        pending_solution = std::move(solution);
      } else if (header.type == kCommandAcknowledge) {
        if (!pending_ack) throw std::runtime_error("acknowledge requires a pending solve");
        const auto acknowledgement = decode_i64_pair(payload, "acknowledge command");
        if (acknowledgement.first != pending_rhs ||
            (acknowledgement.second != 0 && acknowledgement.second != 1)) {
          throw std::runtime_error("acknowledgement does not match the pending solve");
        }
        const bool accepted = acknowledgement.second == 1;
        if (accepted && !pending_native_verified) {
          throw std::runtime_error("cannot acknowledge a natively unverified solution");
        }
        if (accepted) {
          latest_verified_rhs = pending_rhs;
          latest_verified_solution = std::move(pending_solution);
          verified_krylov_bases[pending_rhs] =
              std::move(pending_krylov_basis);
        }
        std::ostringstream receipt;
        receipt << "{\"accepted\":" << (accepted ? "true" : "false")
                << ",\"rhs_index\":" << pending_rhs << '}';
        pending_ack = false;
        pending_rhs = -1;
        pending_native_verified = false;
        std::vector<double>().swap(pending_solution);
        pending_krylov_basis.clear();
        write_session_json(startup.event_fd, kEventAcknowledged, header.sequence,
                           receipt.str());
        write_phase(phase_args, "session_idle", generation);
      } else if (header.type == kCommandDrop) {
        if (!payload.empty() || !setup_active || pending_ack) {
          throw std::runtime_error("drop requires one active setup and no payload");
        }
        destroy_solvers(active_args, solvers);
        if (retained_setup_linear.ij_matrix) {
          destroy_linear_objects(retained_setup_linear);
        }
        verified_krylov_bases.clear();
        prior_position_krylov_bases.clear();
        setup_active = false;
        write_session_json(startup.event_fd, kEventDropped, header.sequence,
                           "{\"status\":\"dropped\"}");
        write_phase(phase_args, "session_idle", generation);
      } else if (header.type == kCommandClose) {
        if (!payload.empty() || pending_ack) {
          throw std::runtime_error("close requires no payload or pending acknowledgement");
        }
        if (setup_active) destroy_solvers(active_args, solvers);
        if (retained_setup_linear.ij_matrix) {
          destroy_linear_objects(retained_setup_linear);
        }
        setup_active = false;
        write_session_json(startup.event_fd, kEventClosed, header.sequence,
                           "{\"status\":\"closed\"}");
        break;
      } else {
        throw std::runtime_error("unknown persistent-session command");
      }
    }

    destroy_linear_objects(linear);
    destroy_linear_objects(retained_setup_linear);
    ::close(startup.matrix_fd);
    startup.matrix_fd = -1;
    ::close(startup.rhs_fd);
    startup.rhs_fd = -1;
    check_hypre(HYPRE_Finalize(), "HYPRE_Finalize");
    hypre_initialized = false;
    MPI_Finalize();
    mpi_initialized = false;
    write_phase(phase_args, "session_complete");
    return 0;
  } catch (const std::exception& error) {
    if (startup_parsed && startup.event_fd >= 0) {
      try {
        const std::string detail =
            "{\"command_type\":" + std::to_string(active_command_type) +
            ",\"failure_class\":\"session_integrity_failure\",\"message\":\"" +
            json_escape(error.what()) +
            "\",\"schema_version\":\"autopcg-hypre-native-session-error-v5\""
            ",\"sequence\":" + std::to_string(active_sequence) + "}";
        write_session_json(startup.event_fd, kEventError, active_sequence, detail);
      } catch (const std::exception&) {
      }
    }
    std::cerr << "autopcg-hypre-native-session: " << error.what() << '\n';
    destroy_solvers(active_args, solvers);
    destroy_linear_objects(linear);
    destroy_linear_objects(retained_setup_linear);
    if (hypre_initialized) {
      HYPRE_ClearAllErrors();
      HYPRE_Finalize();
    }
    if (mpi_initialized) MPI_Finalize();
    for (HYPRE_Int descriptor : {startup.input_fd, startup.matrix_fd,
                                 startup.rhs_fd,
                                 startup.command_fd,
                                 startup.event_fd, startup.gate_fd}) {
      if (descriptor >= 0) ::close(descriptor);
    }
    return 2;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--session") {
    return run_persistent_session(argc, argv);
  }
  if (argc == 2 && std::string(argv[1]) == "--identity-json") {
    try {
      print_identity_json();
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "autopcg-hypre-native-solver: " << error.what() << '\n';
      return 2;
    }
  }

  int mpi_initialized = 0;
  bool hypre_initialized = false;
  LinearObjects linear;
  SolverObjects solvers;
  Args args;
  try {
    args = parse_args(argc, argv);
    write_phase(args, "input_decode");
    const Input input = read_input(args.input);
    if (args.rhs_per_setup > input.nrhs) {
      throw std::runtime_error("rhs-per-setup exceeds nrhs");
    }
    const char* omp_threads = std::getenv("OMP_NUM_THREADS");
    const char* omp_dynamic = std::getenv("OMP_DYNAMIC");
    if (!omp_threads || std::string(omp_threads) != "1" || !omp_dynamic ||
        (std::string(omp_dynamic) != "FALSE" && std::string(omp_dynamic) != "false" &&
         std::string(omp_dynamic) != "0")) {
      throw std::runtime_error("OMP_NUM_THREADS=1 and OMP_DYNAMIC=FALSE are required");
    }
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    HYPRE_Int observed_threads = 0;
#pragma omp parallel
    {
#pragma omp single
      observed_threads = omp_get_num_threads();
    }
    if (observed_threads != 1 || omp_get_max_threads() != 1) {
      throw std::runtime_error("OpenMP one-thread probe failed");
    }

    int provided = MPI_THREAD_SINGLE;
    write_phase(args, "runtime_initialization");
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    mpi_initialized = 1;
    int ranks = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (ranks != 1 || provided < MPI_THREAD_FUNNELED) {
      throw std::runtime_error("exactly one MPI rank with FUNNELED support is required");
    }
    check_hypre(HYPRE_Initialize(), "HYPRE_Initialize");
    hypre_initialized = true;
    check_hypre(HYPRE_SetMemoryLocation(HYPRE_MEMORY_HOST), "HYPRE_SetMemoryLocation");
    check_hypre(HYPRE_SetExecutionPolicy(HYPRE_EXEC_HOST), "HYPRE_SetExecutionPolicy");

    const auto session_start = Clock::now();
    write_phase(args, "matrix_assembly");
    const auto assembly_start = Clock::now();
    linear = assemble_linear_objects(input);
    const double matrix_assembly_sec = elapsed(assembly_start);
    std::vector<double> setup_times;
    std::vector<Receipt> receipts;
    std::vector<RhsResult> rhs_results;
    std::vector<double> all_solutions(static_cast<std::size_t>(input.n) * input.nrhs,
                                      std::numeric_limits<double>::quiet_NaN());
    std::vector<double> current_solution(static_cast<std::size_t>(input.n));
    std::vector<double> last_verified_solution;
    HYPRE_Int last_verified_rhs = -1;

    for (HYPRE_Int rhs_index = 0; rhs_index < input.nrhs; ++rhs_index) {
      const HYPRE_Int generation = rhs_index / args.rhs_per_setup;
      if (rhs_index % args.rhs_per_setup == 0) {
        write_phase(args, "setup", generation);
        destroy_solvers(args, solvers);
        const double* rhs_data = input.rhs.data() + static_cast<std::size_t>(rhs_index) * input.n;
        update_vector(linear.ij_rhs, linear.vector_indices, rhs_data, input.n);
        HYPRE_ClearAllErrors();
        check_hypre(HYPRE_ParVectorSetConstantValues(linear.solution, 0.0),
                    "ParVectorSetConstantValues before setup");
        const auto setup_start = Clock::now();
        build_solvers(args, linear, generation, receipts, solvers);
        setup_times.push_back(elapsed(setup_start));
      }

      write_phase(args, "apply", generation, rhs_index);
      const double* rhs_data = input.rhs.data() + static_cast<std::size_t>(rhs_index) * input.n;
      update_vector(linear.ij_rhs, linear.vector_indices, rhs_data, input.n);
      std::string effective_guess = "zero";
      HYPRE_Int source_rhs = -1;
      if (args.initial_guess_policy == "previous_verified_else_zero" &&
          !last_verified_solution.empty()) {
        update_vector(linear.ij_solution, linear.vector_indices,
                      last_verified_solution.data(), input.n);
        effective_guess = "previous_verified";
        source_rhs = last_verified_rhs;
      } else {
        HYPRE_ClearAllErrors();
        check_hypre(HYPRE_ParVectorSetConstantValues(linear.solution, 0.0),
                    "ParVectorSetConstantValues before solve");
      }

      HYPRE_ClearAllErrors();
      const auto solve_start = Clock::now();
      const HYPRE_Int solve_code = solve_one(args, solvers, linear);
      const double solve_sec = elapsed(solve_start);
      const HYPRE_Int global_error = HYPRE_GetError();
      const HYPRE_Int combined_error = solve_code | global_error;
      const HYPRE_Int fatal_error = combined_error & ~HYPRE_ERROR_CONV;
      HYPRE_Int iterations = -1;
      HYPRE_Real library_residual = std::numeric_limits<HYPRE_Real>::quiet_NaN();
      solver_diagnostics(args, solvers, &iterations, &library_residual);
      HYPRE_ClearAllErrors();
      check_hypre(HYPRE_IJVectorGetValues(linear.ij_solution, input.n,
                                          linear.vector_indices.data(),
                                          current_solution.data()),
                  "IJVectorGetValues");
      std::copy(current_solution.begin(), current_solution.end(),
                all_solutions.begin() + static_cast<std::size_t>(rhs_index) * input.n);
      const ResidualCheck check = verify_solution(input, rhs_data, current_solution,
                                                   args.rtol, args.atol,
                                                   args.rhs_norm_floor);
      std::string status;
      if (fatal_error != 0) status = "native_solver_failure";
      else if (!check.finite) status = "diverged";
      else if (check.verified) status = "success";
      else status = "nonconvergence";
      rhs_results.push_back({rhs_index, generation, status, effective_guess,
                             source_rhs, iterations, combined_error,
                             static_cast<double>(library_residual),
                             std::isfinite(static_cast<double>(library_residual)),
                             solve_sec, check});
      if (check.verified) {
        last_verified_solution = current_solution;
        last_verified_rhs = rhs_index;
      }
      HYPRE_ClearAllErrors();
      if (fatal_error != 0) {
        for (HYPRE_Int remaining = rhs_index + 1; remaining < input.nrhs; ++remaining) {
          const HYPRE_Int remaining_generation = remaining / args.rhs_per_setup;
          rhs_results.push_back({remaining, remaining_generation, "not_attempted", "none", -1,
                                 -1, fatal_error, 0.0, false, 0.0, {}});
        }
        break;
      }
    }

    write_phase(args, "result_serialization");
    write_npy_2d(args.solution, all_solutions, static_cast<std::size_t>(input.nrhs),
                 static_cast<std::size_t>(input.n));
    write_result(args, input, setup_times, rhs_results, receipts, matrix_assembly_sec,
                 elapsed(session_start), observed_threads);

    destroy_solvers(args, solvers);
    destroy_linear_objects(linear);
    check_hypre(HYPRE_Finalize(), "HYPRE_Finalize");
    hypre_initialized = false;
    MPI_Finalize();
    mpi_initialized = 0;
    write_phase(args, "complete");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "autopcg-hypre-native-solver: " << error.what() << '\n';
    if (hypre_initialized) {
      destroy_solvers(args, solvers);
      destroy_linear_objects(linear);
      HYPRE_ClearAllErrors();
      HYPRE_Finalize();
    }
    if (mpi_initialized) MPI_Finalize();
    return 2;
  }
}

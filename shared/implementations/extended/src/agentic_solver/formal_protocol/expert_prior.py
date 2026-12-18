"""Frozen Expert Prior and capability-conditioned runtime projection."""

from __future__ import annotations

import hashlib
from typing import Any


EXPERT_PRIOR_SOURCE_ZH = """以下是求解器与预条件子选择的专家先验。数学必要条件可作约束；官方默认和建议只作候选起点，不是性能保证或硬阈值。

- [总体权衡] 稀疏直接法较鲁棒；预条件迭代法常用更少存储/运算，但依赖有效预条件。无预条件器省去其 setup/存储，却可能增加迭代；它只是内存紧张时的候选，不保证更快或可解。不能由 n、nnz 或 tol 单独推出赢家。[Benzi 2002 pp.418-420]
- SuperLU 的 L/U 会填充，逐实例因子内存不能从输入 CSR 大小准确预知。内存紧时应考虑迭代候选，但 GMRES 基空间和预条件子也占内存，不能保证其一定更省。[SuperLU Guide pp.12,28]
- [数学必要条件] PCG 要求 A 与有效预条件作用 SPD；通用 ILU 不保证 SPD。HYPRE 按 SPD 前提定义 FSAI。PCG+AMG 至少需要 symmetric smoother，但这不是充分的 SPD 证明。[Benzi 2002 pp.426,430；Saad 2003 §9.2；BoomerAMG:127-138；FSAI:11-16]
- GMRES/FGMRES 的 krylov_dim 越大，存储上限和完整周期的正交化成本越高；重启控制成本但可能停滞。内存紧时可降低该值或考虑固定工作向量的 BiCGSTAB，但 BiCGSTAB 有 breakdown 条件，不能视为更鲁棒。[Saad 2003 §6.5.5, §7.4.2, §9.4.1]
- [HYPRE 官方默认] CPU AMG 的 hmis + extended+i + p_max=4 是可复现起点，不是通用最优；手册的正面性能语境限于 2D/3D diffusion，不能从稀疏统计猜 PDE 来源。[BoomerAMG:13-17,61,88-90]
- AMG 的 trunc_factor 与 p_max 可控制大插值 stencil 的复杂度，内存紧时可作为候选；截断不保证改善总时间、迭代数或收敛。[BoomerAMG:81-86]
- ILUK 用 fill_level；ILUT 的 drop_threshold 控制丢弃、max_nnz_row 控制因子每行非零上限，选择 ILUT 时应共同考虑后两项。不存在由参数语义推出的单调性能定律。[HYPRE ILU:11-15,56-61,114-119]
- Adaptive FSAI 的官方起点为 max_steps∈{5,10,30}、max_step_size∈{1,3,6}、kap_tolerance∈{0,1e-2,1e-3}，并建议而非强制前两者乘积≤30；更密模式同时增加潜在质量和 setup/solve 成本。API 将这三项标为 adaptive 参数，static 参数为 max_nnz_row/num_levels/threshold。[HYPRE FSAI:31-50；API:1845-1912]
- [SuperLU 条件性建议] 对明显非对称结构且采用 partial pivoting，COLAMD 是官方针对性起点；其排序质量通常与 MMD(A^T A) 可比、排序计算更快，但这不是总求解更快，也没有通用排序赢家。[SuperLU Guide p.8]
- SuperLU 第 2 章 expert driver 默认 equilibration=true；MT 手册继承该说明，可作起点，但不是 MT 库初始化默认。只有内部判为 badly scaled 才实际缩放。diagonal_pivot_threshold=1 对应经典 partial pivoting；降低它会偏向对角主元并承担稳定性风险。卡片无对角占优证书，不能仅凭 SPD/对称性开启 symmetric_mode。[SuperLU Guide pp.6,11-12,24-27,43,46]"""

EXPERT_PRIOR_SOURCE_SHA256 = hashlib.sha256(
    EXPERT_PRIOR_SOURCE_ZH.encode("utf-8")
).hexdigest()


def compile_expert_prior(action_capabilities: dict[str, Any]) -> str:
    """Project the source prior into the action schema advertised to the model."""

    pairs = {
        tuple(str(value) for value in pair)
        for pair in action_capabilities.get("solver_preconditioner_pairs", [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    }
    solvers = {solver for solver, _ in pairs}
    preconditioners = {preconditioner for _, preconditioner in pairs}
    if action_capabilities.get("execution_platform") == "autopcg_native_v1":
        return _compile_native_expert_prior(
            pairs=pairs,
            solvers=solvers,
            preconditioners=preconditioners,
            native_backends=set(action_capabilities.get("native_backends") or {}),
        )
    options = dict(action_capabilities.get("preconditioner_options") or {})
    clauses = [
        "Frozen Expert Prior (advisory unless explicitly identified as a mathematical necessity): "
        "sparse direct methods are often robust, while preconditioned iterative methods may use less storage or "
        "work only when the preconditioner is effective. No-preconditioner avoids setup/storage but may increase "
        "iterations. Never infer the winning method from n, nnz, or tolerance alone."
    ]
    if ("direct", "none") in pairs:
        clauses.append(
            "SuperLU factor fill and per-instance factor memory cannot be predicted from input CSR size alone. "
            "Under a tight memory contract compare legal iterative candidates, but do not assume GMRES bases or "
            "preconditioners are necessarily smaller."
        )
    if "cg" in solvers:
        clauses.append(
            "Mathematical necessity: PCG requires both A and the effective preconditioning action to be SPD. "
            "Generic ILU is not SPD. CG with AMG requires symmetric smoothing at minimum, which is necessary but "
            "not a sufficient proof of an SPD effective preconditioner. Obey the deterministic legal-action gate."
        )
    if solvers & {"gmres", "fgmres", "lgmres", "bicgstab"}:
        clauses.append(
            "Larger GMRES/FGMRES restart dimensions increase basis storage and full-cycle orthogonalization work; "
            "restarts can reduce cost but may stagnate. BiCGSTAB uses fixed work vectors but has breakdown modes "
            "and is not categorically more robust."
        )
    if "pyamg_sa" in preconditioners:
        clauses.append(
            "For the available PyAMG smoothed-aggregation action, hierarchy, strength, aggregation, interpolation "
            "smoothing, relaxation, and cycle settings are candidates rather than performance guarantees. Do not "
            "transfer unavailable HYPRE BoomerAMG hmis, extended+i, trunc_factor, or p_max fields into this schema, "
            "and do not infer an underlying PDE family from sparse statistics."
        )
    if "ilu_k" in preconditioners:
        clauses.append(
            "The available ILU(k) action uses level_of_fill. Larger fill can spend more setup and memory and may "
            "improve preconditioning, but parameter semantics do not imply monotone end-to-end performance."
        )
    if "ilu" in preconditioners:
        ilu_options = dict(options.get("ilu") or {})
        clauses.append(
            "The available SuperLU ILUT-style action uses drop_tol and fill_factor"
            + (" with permc_spec and pivot controls" if "permc_spec" in ilu_options else "")
            + ". Tune interacting controls jointly; no monotone total-time, iteration, or convergence law follows "
            "from their names. For clearly nonsymmetric structure under partial pivoting, COLAMD is a candidate "
            "starting point when legal, not a universal total-solve-time winner. Lower diagonal pivot thresholds "
            "increase stability risk."
        )
    clauses.append(
        "Unavailable HYPRE ILUT max_nnz_row, adaptive FSAI, BoomerAMG, SuperLU expert-driver equilibration, and "
        "symmetric_mode controls are not legal action fields in the current runtime and must not be proposed."
    )
    return " ".join(clauses)


def _compile_native_expert_prior(
    *,
    pairs: set[tuple[str, str]],
    solvers: set[str],
    preconditioners: set[str],
    native_backends: set[str],
) -> str:
    clauses = [
        "Frozen Expert Prior (advisory unless explicitly identified as a mathematical necessity): "
        "sparse direct methods are often robust, while preconditioned iterative methods may use less storage "
        "or work only when the preconditioner is effective. No-preconditioner avoids setup and storage but may "
        "increase iterations. Never infer the winning method from n, nnz, or tolerance alone."
    ]
    if "superlu_serial_session" in native_backends and ("direct", "none") in pairs:
        clauses.extend(
            [
                "Serial SuperLU factor fill and per-instance factor memory cannot be predicted from input CSR "
                "size alone. Under a tight memory contract compare legal iterative candidates, but do not "
                "assume GMRES bases or preconditioners are necessarily smaller.",
                "For clearly nonsymmetric structure with partial pivoting, COLAMD is an official candidate "
                "starting point, not a universal total-time winner. Equilibration=true and "
                "diagonal_pivot_threshold=1 are reproducible expert-driver starting points; reducing the pivot "
                "threshold increases stability risk. Do not enable symmetric_mode from symmetry or SPD hints "
                "alone because the public card has no diagonal-dominance certificate.",
            ]
        )
    if "hypre_native_session" in native_backends and "pcg" in solvers:
        clauses.append(
            "Mathematical necessity: PCG requires A and the effective preconditioning action to be SPD. "
            "Generic ILU is not SPD. HYPRE FSAI is defined under an SPD assumption. PCG with AMG requires "
            "transpose restriction and a symmetric relaxation cycle at minimum, which is necessary but not "
            "a sufficient proof; obey the deterministic legal-action gate."
        )
    if solvers & {"gmres", "fgmres", "bicgstab"}:
        clauses.append(
            "Larger GMRES/FGMRES krylov_dim increases basis storage and full-cycle orthogonalization work; "
            "restarts can reduce cost but may stagnate. BiCGSTAB uses fixed work vectors but has breakdown "
            "modes and is not categorically more robust."
        )
    if "amg" in preconditioners:
        clauses.extend(
            [
                "For HYPRE CPU AMG, hmis coarsening with extended+i interpolation and p_max=4 is a "
                "reproducible official starting point, not a universal optimum. Do not infer a diffusion PDE "
                "or spatial dimension from sparse statistics.",
                "AMG trunc_factor and p_max control interpolation complexity and are legal memory-pressure "
                "candidates; truncation does not guarantee lower total time, fewer iterations, or convergence.",
            ]
        )
    if "ilu" in preconditioners:
        clauses.append(
            "HYPRE ILUK uses fill_level. HYPRE ILUT uses drop_threshold together with max_nnz_row; consider "
            "those interacting controls jointly. Their parameter meanings do not imply monotone total time, "
            "iteration count, memory, or convergence."
        )
    if "fsai" in preconditioners:
        clauses.append(
            "For adaptive HYPRE FSAI, official starting candidates are max_steps in {5,10,30}, "
            "max_step_size in {1,3,6}, and kap_tolerance in {0,1e-2,1e-3}; max_steps*max_step_size<=30 is "
            "advisory, not mandatory. Denser patterns may improve quality while increasing setup and solve "
            "cost. max_nnz_row, num_levels, and threshold are static controls."
        )
    clauses.append(
        "Submit only fields present in the selected pinned native configuration contract. SuperLU_MT, MPI, "
        "OpenMP, system BLAS substitutions, hidden fallback, and fields from an unselected backend are not "
        "legal in this study."
    )
    return " ".join(clauses)

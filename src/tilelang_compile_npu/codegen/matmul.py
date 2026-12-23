"""Plan a static dense matrix multiply and emit its TileLang source."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import sympy
import torch
from torch._inductor import ir
from torch._inductor.utils import IndentedBuffer, ceildiv
from torch._inductor.virtualized import V

from .indexing import FLOAT_DTYPES
from .matmul_epilogue import MatmulEpilogue
from .matmul_prologue import CUBE_BLOCK, PROLOGUE_TILE, MatmulPrologue


@dataclass(frozen=True)
class MatmulPlan:
    m: int
    n: int
    k: int
    dtype: torch.dtype
    rhs_transposed: bool
    tile_m: int
    tile_n: int
    tile_k: int
    blocks: int
    batch: int | None = None
    simt_threads: int | None = None
    shared_l1: bool = False

    def matrix_shape(self, rows: int, cols: int) -> tuple[int, ...]:
        return (rows, cols) if self.batch is None else (self.batch, rows, cols)

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self.matrix_shape(self.m, self.n)

    @property
    def rhs_storage_shape(self) -> tuple[int, ...]:
        """Shape of the contiguous RHS tensor passed to the generated kernel."""
        if self.rhs_transposed:
            return self.matrix_shape(self.n, self.k)
        return self.matrix_shape(self.k, self.n)

    @property
    def has_full_output_tiles(self) -> bool:
        return self.m % self.tile_m == 0 and self.n % self.tile_n == 0

    @property
    def supports_fp32_epilogue(self) -> bool:
        # One padded N tile can keep its Cube width through the handoff
        # when the L0C-to-UB copy pitch also fits the M tile.
        return self.m >= CUBE_BLOCK and (
            self.n % self.tile_n == 0 or self.n < self.tile_n <= self.tile_m
        )


def plan_matmul(
    lhs_shape: Sequence[int],
    rhs_shape: Sequence[int],
    *,
    lhs_stride: Sequence[int],
    rhs_stride: Sequence[int],
    dtype: torch.dtype,
    max_blocks: int,
    max_vector_blocks: int = 0,
    lhs_offset: int = 0,
    rhs_offset: int = 0,
    same_storage: bool = False,
) -> MatmulPlan | None:
    """Select a template for A[..., M, K] @ B[..., K, N] with up to one batch axis.

    The caller checks that both inputs share a dtype and device and supplies
    the finalized layouts. A rejected layout can stay on Inductor's extern path.
    """
    if dtype not in FLOAT_DTYPES:
        return None
    rank = len(lhs_shape)
    if rank not in (2, 3) or any(
        len(values) != rank for values in (rhs_shape, lhs_stride, rhs_stride)
    ):
        return None
    metadata = (
        *lhs_shape,
        *rhs_shape,
        *lhs_stride,
        *rhs_stride,
        lhs_offset,
        rhs_offset,
        max_blocks,
        max_vector_blocks,
    )
    if not all(isinstance(value, (int, sympy.Integer)) for value in metadata):
        return None
    if lhs_offset != 0 or rhs_offset != 0 or max_blocks <= 0:
        return None

    m, k = map(int, lhs_shape[-2:])
    rhs_k, n = map(int, rhs_shape[-2:])
    batch = None
    if rank == 3:
        # Reinterpret each input as consecutive dense matrices and keep
        # flattened element addresses within the generated int32 indices.
        batch = int(lhs_shape[0])
        if (
            batch <= 0
            or rhs_shape[0] != batch
            or lhs_stride[0] != m * k
            or rhs_stride[0] != k * n
            or batch * max(m * k, k * n, m * n) > torch.iinfo(torch.int32).max
        ):
            return None
    if min(m, n, k) <= 0 or rhs_k != k:
        return None
    # A narrow FP32 N tail can use one complete Cube tile and a cropped store.
    if n % 16 and (dtype != torch.float32 or n > 32):
        return None
    # New M tails require aligned output columns. Preserve the existing
    # FP16 fallback until PTO supports FP32-to-FP16 L0C stores (#4132).
    partial_m = m >= CUBE_BLOCK and m % CUBE_BLOCK != 0
    if partial_m and (n % CUBE_BLOCK or dtype == torch.float16):
        return None
    if tuple(lhs_stride[-2:]) != (k, 1):
        return None
    rhs_transposed = tuple(rhs_stride[-2:]) == (1, k)
    if not rhs_transposed and tuple(rhs_stride[-2:]) != (n, 1):
        return None

    tile_m = 32 if m % 32 == 0 else 16
    if partial_m:
        # One padded tile for short matrices, bounded rows for larger ones.
        tile_m = min(64, ceildiv(m, CUBE_BLOCK) * CUBE_BLOCK)
    if n % 16:
        tile_n = 16 if n < 16 else 32
    else:
        tile_n = next(tile for tile in (64, 32, 16) if n % tile == 0)
    if batch is None and k % 16 == 0:
        # Preserve the existing exact tiling for aligned MM and addmm.
        tile_k = next(tile for tile in (256, 128, 64, 32, 16) if k % tile == 0)
    else:
        # Keep storage aligned. Only the final transfer and MAD use the tail K.
        tile_k = min(256, ceildiv(k, 16) * 16)
    tiles = ceildiv(m, tile_m) * ceildiv(n, tile_n)
    blocks = min((batch or 1) * tiles, int(max_blocks))
    # Both views are dense and zero-offset. For A @ A.T, the two input
    # regions agree at every K step only if all rows fit one output tile.
    shared_l1 = (
        same_storage and rhs_transposed and m == n <= tile_m and tile_m == tile_n
    )
    simt_threads = None
    # SIMT avoids staging a padded Cube tile for many tiny products.
    # With a shared load, an eight-stage Cube pipeline pays off even at
    # large batches once there are about 256 multiplies per matrix.
    if (
        batch is not None
        and max_vector_blocks > 0
        and dtype == torch.float32
        and m * n <= 32
        and k <= CUBE_BLOCK
        and (not shared_l1 or m * n * k < CUBE_BLOCK**2)
    ):
        threads = 512
        vector_tiles = ceildiv(batch * m * n, threads)
        min_rounds = 16
        if k == CUBE_BLOCK:
            # A full K tile favors pipelined Cube, especially with one L1
            # load. Crossing the single-pass SIMT limit also adds a serial
            # VF iteration, so wait for more Cube rounds to amortize it.
            min_rounds = 64 if shared_l1 or vector_tiles > max_vector_blocks else 32
        if batch >= min_rounds * max_blocks:
            simt_threads = threads
            blocks = min(vector_tiles, int(max_vector_blocks))
    return MatmulPlan(
        m,
        n,
        k,
        dtype,
        rhs_transposed,
        tile_m,
        tile_n,
        tile_k,
        blocks,
        batch,
        simt_threads,
        shared_l1=shared_l1 and simt_threads is None,
    )


def _plan_output_tiles(plan, max_blocks, *, epilogue=False):
    """Balance long reductions across Cube cores, including the last wave."""
    fp32 = plan.dtype == torch.float32
    tk = 64 if fp32 else 128
    partial_m = plan.m % CUBE_BLOCK != 0
    # Keep small products on their existing pipeline. A padded row group
    # can use a narrower output tile to expose enough independent columns.
    work = (plan.batch or 1) * plan.m * plan.n
    min_area = 32**2 if partial_m else 64**2
    if (
        plan.shared_l1
        or plan.m < CUBE_BLOCK
        or plan.n % CUBE_BLOCK
        or plan.k < 4 * tk
        or (epilogue and not fp32 and not partial_m)
        or (not partial_m and plan.k % tk)
        or work < max_blocks * min_area
    ):
        return plan

    # Two K buffers must fit independently in 64 KiB L0A and L0B. Restrict
    # FP32 M to 64 rows and keep Vector handoffs within one SIMD register.
    width = (64 * 1024) // (2 * tk * plan.dtype.itemsize)
    max_m = min(width, 64 if fp32 or epilogue else 128)
    max_m = min(max_m, ceildiv(plan.m, CUBE_BLOCK) * CUBE_BLOCK)
    best = None
    for tm in range(CUBE_BLOCK, max_m + 1, CUBE_BLOCK):
        rows = (plan.batch or 1) * ceildiv(plan.m, tm)
        for tn in range(CUBE_BLOCK, width + 1, CUBE_BLOCK):
            # TileLang 0.1.16 PTO checks L0C src_stride >= N even on an
            # M split. The common plan must also work on this backend.
            # The other two limits belong to our Vector template: one
            # register per row with whole-row UB padding, and a single
            # static mask/width for every column tile (no dynamic N tail).
            if epilogue and (tn > tm or MatmulEpilogue.lanes % tn or plan.n % tn):
                continue
            tiles = rows * ceildiv(plan.n, tn)
            waves = ceildiv(tiles, max_blocks)
            # On the busiest core each wave costs one padded MAD plus two
            # operand transfers. Charge a Cube edge per element transferred.
            cost = waves * (tm * tn + CUBE_BLOCK * (tm + tn))
            tails = int(plan.m % tm != 0) + int(plan.n % tn != 0)
            score = cost, waves, tails, -tm
            if best is None or score < best[0]:
                best = score, tm, tn, tiles
    # The aligned 16x16 candidate is legal for every admitted layout.
    assert best is not None
    _, tm, tn, tiles = best
    return replace(plan, tile_m=tm, tile_n=tn, tile_k=tk, blocks=min(tiles, max_blocks))


def _plan_epilogue(plan, max_blocks, *, row_bias_addmm, prologue=False):
    # A square tile keeps the PTO L0C-to-UB copy pitch aligned with M and N.
    # Use one FP32 SIMD register per row. At that width, 512 BF16 elements
    # per row fill each 64 KiB L0A/L0B buffer without double buffering.
    wide = MatmulEpilogue.lanes
    full_k = (64 * 1024) // (wide * 2)
    wide_tiles = (plan.m // wide) * (plan.n // wide)
    if (
        row_bias_addmm
        and plan.dtype == torch.bfloat16
        and not plan.rhs_transposed
        and plan.k == full_k
        and plan.m % wide == 0
        and plan.n % wide == 0
        and wide_tiles >= max_blocks
    ):
        # Each tile uses one MAD and there is enough work for every Cube core.
        return replace(plan, tile_m=wide, tile_n=wide, tile_k=full_k, blocks=max_blocks)

    if not prologue:
        plan = _plan_output_tiles(plan, max_blocks, epilogue=True)

    # T.dual_copy splits rows, so both AIVs still receive all N columns.
    # TileLang PTO compares N to the L0C NZ pitch (M rounded up to 16).
    # Ascend can copy wider tiles, but both targets share this plan.
    tile_n = plan.tile_n
    while tile_n > plan.tile_m:
        # Keep the power-of-two Vector width when M rounds up to 48.
        tile_n //= 2
    tiles = ceildiv(plan.m, plan.tile_m) * ceildiv(plan.n, tile_n)
    return replace(plan, tile_n=tile_n, blocks=min(tiles, max_blocks))


class MatmulArguments:
    """Bind external tensors in source order, retaining each Cube input view."""

    def __init__(self):
        self.arguments = {}
        self.vector_parameters = {}

    def bind(self, name, shape, dtype, *, parameter=None, layout=None):
        if parameter is None:
            if name in self.vector_parameters:
                return self.vector_parameters[name]
            parameter = f"arg{len(self.arguments)}"
            self.vector_parameters[name] = parameter
        self.arguments[parameter] = (name, shape, dtype, layout)
        return parameter

    def declarations(self):
        return [
            _parameter(param, shape, dtype)
            for param, (_, shape, dtype, _) in self.arguments.items()
        ]

    def call_args(self):
        return [
            name
            if layout is None
            else ir.ReinterpretView(
                data=V.graph.get_buffer(name), layout=layout
            ).codegen_reference()
            for name, _, _, layout in self.arguments.values()
        ]


class MatmulKernel:
    """Plan and replay exactly the producer and consumer lists from Inductor."""

    def __init__(self, template, prologue_nodes, epilogue_nodes, *, eliminated):
        plan = template.plan
        max_blocks = template.cube_cores
        addmm_scales = template.addmm_scales
        if not (prologue_nodes or epilogue_nodes or addmm_scales):
            plan = _plan_output_tiles(plan, max_blocks)
        if plan.batch is not None and (prologue_nodes or epilogue_nodes):
            raise NotImplementedError("TileLang matmul fusion requires 2D operands")
        if plan.dtype == torch.float32:
            if prologue_nodes and not plan.has_full_output_tiles:
                raise NotImplementedError(
                    "TileLang FP32 matmul prologue requires full output tiles"
                )
            if (epilogue_nodes or addmm_scales) and not plan.supports_fp32_epilogue:
                raise NotImplementedError("TileLang unsupported FP32 epilogue tile")
        self.args = MatmulArguments()
        self.removed_buffers = set()
        self.prologues = {}
        self.epilogue = None
        for producer in prologue_nodes:
            prologue = MatmulPrologue(template, producer)
            if prologue.slot in self.prologues:
                raise NotImplementedError("TileLang requires one prologue per operand")
            self.prologues[prologue.slot] = prologue
            self.removed_buffers.add(prologue.output)
        if self.prologues:
            self.prologues = dict(sorted(self.prologues.items()))
            tile_n = (
                min(plan.tile_n, PROLOGUE_TILE) if 1 in self.prologues else plan.tile_n
            )
            tiles = max(1, plan.m // plan.tile_m) * (plan.n // tile_n)
            plan = replace(
                plan,
                tile_n=tile_n,
                tile_k=PROLOGUE_TILE,
                blocks=min(tiles, max_blocks),
            )
        if epilogue_nodes or addmm_scales:
            plan = _plan_epilogue(
                plan,
                max_blocks,
                prologue=bool(prologue_nodes),
                row_bias_addmm=addmm_scales == (1, 1)
                and len(template.inputs) == 3
                and len(template.inputs[2].get_size()) == 1
                and not (prologue_nodes or epilogue_nodes),
            )
            if epilogue_nodes:
                self.removed_buffers.add(template.get_name())
        if not self.removed_buffers <= eliminated:
            raise NotImplementedError("TileLang requires private matmul fusion buffers")

        self.plan = plan
        for slot, param, value in zip(
            range(2), ("A", "B"), template.inputs[:2], strict=True
        ):
            if slot not in self.prologues:
                self.args.bind(
                    value.get_name(),
                    tuple(map(int, value.get_size())),
                    plan.dtype,
                    parameter=param,
                    layout=value.get_layout(),
                )
        for prologue in self.prologues.values():
            prologue.replay(self.args, plan)
        if self.removed_buffers.intersection(
            name for name, _, _, _ in self.args.arguments.values()
        ):
            raise NotImplementedError("TileLang requires independent matmul prologues")
        if epilogue_nodes or addmm_scales:
            self.epilogue = MatmulEpilogue(plan, template, self.args, eliminated)
            if addmm_scales:
                (bias,) = template.inputs[2:] or (None,)
                self.epilogue.addmm(plan.dtype, bias, *addmm_scales)
            self.epilogue.replay(epilogue_nodes)
            self.removed_buffers.update(self.epilogue.removed_buffers)
        else:
            self.args.bind(
                template.get_name(), plan.output_shape, plan.dtype, parameter="C"
            )

    def codegen(self):
        return matmul_source(
            self.plan,
            params=self.args.declarations(),
            prologues=self.prologues,
            epilogue=self.epilogue,
        )


def _parameter(name, shape, dtype):
    return f'{name}: T.Tensor({shape}, "{FLOAT_DTYPES[dtype]}")'


def _emit_simt_bmm(source, plan):
    """Assign one FP32 output to each lane, including the last partial tile."""
    threads, blocks = plan.simt_threads, plan.blocks
    size = plan.batch * plan.m * plan.n
    tiles = ceildiv(size, threads)
    rhs = "col, k" if plan.rhs_transposed else "k, col"
    with source.indent():
        source.splice(f"""
            with T.Kernel({blocks}) as block:
                for tile in T.serial(({tiles + blocks - 1} - block) // {blocks}):
                    with T.SimtVF(threads={threads}):
                        for lane in T.Parallel({threads}):
                            index = (tile * {blocks} + block) * {threads} + lane
                            if index < {size}:
                                batch = index // {plan.m * plan.n}
                                row = index // {plan.n} % {plan.m}
                                col = index % {plan.n}
                                acc = T.alloc_var("float32", init=0.0)
                                for k in T.unroll({plan.k}):
                                    acc += A[batch, row, k] * B[batch, {rhs}]
                                C[batch, row, col] = acc
        """)


def _plan_cube_pipeline(plan: MatmulPlan, rounds: int, *, prologues, epilogue):
    """Choose K width and pipeline depth after fusion has fixed the output tile."""
    tk = plan.tile_k
    if prologues:
        # The Vector producers own the K tile and its synchronization.
        return tk, 1

    # Shorten full Cube tiles if necessary to fit two copies in L0A/L0B.
    # Keep the wide single-MAD addmm tile and partial K tiles intact.
    l0_bytes = 64 * 1024
    if not epilogue and plan.k >= tk:
        width = max(plan.tile_m, plan.tile_n)
        limit = l0_bytes // (2 * width * plan.dtype.itemsize)
        tk = min(tk, limit // CUBE_BLOCK * CUBE_BLOCK)

    # Overlap K steps or independent outputs, never both. A partial Vector
    # store can branch on the subcore, so keep it out of the pipelined loop.
    steps = ceildiv(plan.k, tk)
    iterations = steps if steps > 1 else rounds
    if iterations < 2 or (steps == 1 and epilogue and not plan.has_full_output_tiles):
        return tk, 1

    # Count the aligned input tiles once per L1 load. Even when they share
    # L1, the two operands still occupy separate L0A and L0B buffers.
    a_bytes = plan.tile_m * tk * plan.dtype.itemsize
    b_bytes = plan.tile_n * tk * plan.dtype.itemsize
    l1_bytes = a_bytes if plan.shared_l1 else a_bytes + b_bytes
    acc_bytes = plan.tile_m * plan.tile_n * torch.float32.itemsize

    # Allow at least two iterations per extra stage to amortize setup and
    # drain. Small transfers benefit most from deeper buffering.
    stages = 2
    if l1_bytes <= 4 * 1024:
        # Each independent L1 load needs one of eight MTE2-to-MTE1 events
        # per stage. A shared load leaves room for twice as many stages.
        inputs = 1 if plan.shared_l1 else 2
        stages = min(max(2, ceildiv(iterations, 2)), 8 // inputs)
    elif steps >= 8 and plan.dtype.itemsize == 2 and l1_bytes <= 16 * 1024:
        # Long low-precision reductions can hide larger transfers. Four
        # stages also leave enough events for two independent inputs.
        stages = 4

    if steps == 1:
        stages = min(stages, (256 * 1024) // acc_bytes)
    return tk, min(stages, (512 * 1024) // l1_bytes, l0_bytes // max(a_bytes, b_bytes))


def matmul_source(
    plan: MatmulPlan, *, params=None, prologues=None, epilogue=None
) -> str:
    """Emit a tiny batched dot product or a Cube kernel with optional Vector stages."""
    tm, tn = plan.tile_m, plan.tile_n
    valid_m = min(plan.m, tm)
    valid_n = min(plan.n, tn)
    full_precision = plan.dtype == torch.float32
    dtype = FLOAT_DTYPES[plan.dtype]
    blocks = plan.blocks
    prologues = prologues or {}
    mixed = bool(prologues) or epilogue is not None
    b_transposed = plan.rhs_transposed or 1 not in prologues
    b_l1_src = "a_l1" if plan.shared_l1 else "b_l1"
    tiles_n = ceildiv(plan.n, tn)
    tiles_m = ceildiv(plan.m, tm)
    tile_count = (plan.batch or 1) * tiles_m * tiles_n
    batch_index = "batch, " if plan.batch is not None else ""
    if params is None:
        params = [
            _parameter("A", plan.matrix_shape(plan.m, plan.k), plan.dtype),
            _parameter("B", plan.rhs_storage_shape, plan.dtype),
            _parameter("C", plan.output_shape, plan.dtype),
        ]

    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T


        @T.prim_func
        def main({", ".join(params)}):
    """)
    if plan.simt_threads is not None:
        _emit_simt_bmm(source, plan)
        return source.getvalue()
    rounds, tail = divmod(tile_count, blocks)
    tk, stages = _plan_cube_pipeline(
        plan, rounds, prologues=prologues, epilogue=epilogue
    )
    b_shape = (tn, tk) if b_transposed else (tk, tn)
    launch = (
        f"T.MixedKernel({blocks}) as (bx, sid)"
        if mixed
        else f"T.Kernel({blocks}) as bx"
    )
    m_tail = plan.m > tm and plan.m % tm != 0
    n_tail = plan.n > tn and plan.n % tn != 0
    short_rows = f"[:{valid_m}, :]" if valid_m < tm else ""
    short_rhs = f"[:{valid_n}, :]" if valid_n < tn else ""
    copy_rows = "" if epilogue or full_precision else short_rows
    mad_m = tm if full_precision else valid_m
    gemm_rows = copy_rows
    if epilogue and short_rows:
        # Both Vector subcores receive the same number of accumulator rows.
        mad_m = epilogue.cube_rows
        gemm_rows = f"[:{mad_m}, :]"
    # A direct L0C store infers its pitch from the valid rows rounded to 16.
    # Match it in both the L0A copy and MAD if the last tile loses a fractal.
    padded_m = ceildiv(plan.m, CUBE_BLOCK) * CUBE_BLOCK
    compact_m = not epilogue and m_tail and padded_m % tm != 0
    if compact_m:
        mad_m = "padded_m"
        copy_rows = gemm_rows = "[:padded_m, :]"
    steps = ceildiv(plan.k, tk)
    pipeline_tiles = steps == 1 and stages > 1
    k_width = tk
    lhs_l1, rhs_l1 = short_rows, short_rhs
    lhs_mad, rhs_mad = gemm_rows, ""
    if plan.k % tk:
        # The L1-to-L0 copy uses the full aligned K. Restrict MAD to the
        # initialized columns so neither input needs a separate zero fill.
        k_width = plan.k if steps == 1 else "valid_k"
        lhs_l1 = f"[:{valid_m}, :{k_width}]"
        rhs_l1 = f"[:{valid_n}, :{k_width}]"
        lhs_mad = f"[:{mad_m}, :{k_width}]"
        rhs_mad = f"[:, :{k_width}]"
    k_end = k_width if plan.k % tk else ""
    if m_tail:
        valid_m = "valid_m"
        lhs_l1 = f"[:valid_m, :{k_end}]"
    if n_tail:
        valid_n = "valid_n"
        rhs_l1 = f"[:valid_n, :{k_end}]"
    output_region = ""
    if short_rows or short_rhs or m_tail or n_tail:
        m_end = valid_m if short_rows or short_rhs or m_tail else ""
        n_end = valid_n if short_rhs or n_tail else ""
        output_region = f"[:{m_end}, :{n_end}]"
    with source.indent():
        source.writeline(f"with {launch}:")
        with source.indent():
            source.writeline("")
            source.writeline(f'a_l1 = T.alloc_l1(({tm}, {tk}), "{dtype}")')
            if not plan.shared_l1:
                source.writeline(f'b_l1 = T.alloc_l1({b_shape}, "{dtype}")')
            source.writeline(f'a_l0 = T.alloc_l0a(({tm}, {tk}), "{dtype}")')
            source.writeline(f'b_l0 = T.alloc_l0b({b_shape}, "{dtype}")')
            source.writeline(f'acc = T.alloc_l0c(({tm}, {tn}), "float32")')
            if full_precision:
                source.writeline("T.set_hf32_mode(None)")
            for prologue in prologues.values():
                source.splice(prologue.allocations)
            if epilogue:
                source.splice(epilogue.allocations)
            # Mixed subcores need identical trip counts. A pipelined tile
            # loop must also avoid a branch around the last partial round.
            guard_tile = not (mixed or pipeline_tiles)
            round_bound = (
                f"({tile_count + blocks - 1} - bx) // {blocks}"
                if not guard_tile and tail
                else rounds + bool(tail)
            )
            tile_loop = f"T.serial({round_bound})"
            if stages > 1:
                # K steps accumulate into one L0C tile. Only independent
                # outputs can use a different accumulator per stage.
                l1 = ("a_l1",) if plan.shared_l1 else ("a_l1", "b_l1")
                buffers = (*l1, "a_l0", "b_l0")
                if pipeline_tiles:
                    buffers += ("acc",)
                versions = ", ".join(f"{name}: {stages}" for name in buffers)
                source.writeline(f"T.annotate_buffer_versions({{{versions}}})")
            if pipeline_tiles:
                tile_loop = f"T.Pipelined({round_bound}, num_stages={stages})"
            source.writeline(f"for iteration in {tile_loop}:")
            with source.indent():
                source.writeline(f"tile = iteration * {blocks} + bx")
                if guard_tile:
                    source.writeline(f"if tile < {tile_count}:")
                with source.indent(int(guard_tile)):
                    if plan.batch is not None:
                        source.writeline(f"batch = tile // {tiles_m * tiles_n}")
                        source.writeline(f"row = tile // {tiles_n} % {tiles_m} * {tm}")
                    else:
                        source.writeline(f"row = tile // {tiles_n} * {tm}")
                    source.writeline(f"col = tile % {tiles_n} * {tn}")
                    if m_tail:
                        source.writeline(f"valid_m = T.min({plan.m} - row, {tm})")
                    if compact_m:
                        source.writeline(f"padded_m = T.min({padded_m} - row, {tm})")
                    if n_tail:
                        source.writeline(f"valid_n = T.min({plan.n} - col, {tn})")
                    if not pipeline_tiles:
                        if stages > 1:
                            k_loop = f"T.Pipelined({steps}, num_stages={stages})"
                        elif prologues:
                            k_loop = f"T.Pipelined({steps}, num_stages=1)"
                        else:
                            k_loop = f"T.serial({steps})"
                        source.writeline(f"for step in {k_loop}:")
                    with source.indent(0 if pipeline_tiles else 1):
                        source.writeline(
                            "kk = 0" if pipeline_tiles else f"kk = step * {tk}"
                        )
                        clear = "True" if pipeline_tiles else "step == 0"
                        if steps > 1 and plan.k % tk:
                            source.writeline(f"valid_k = T.min({plan.k} - kk, {tk})")
                        for prologue in prologues.values():
                            prologue.emit_tile(source)
                        if 0 not in prologues:
                            source.writeline(
                                f"T.copy(A[{batch_index}row:row + {valid_m}, kk:kk + {k_width}], a_l1{lhs_l1})"
                            )
                            if (epilogue or full_precision) and short_rows:
                                source.writeline(f"T.fill(a_l1[{valid_m}:{tm}, :], 0)")
                            if m_tail:
                                source.writeline(f"if valid_m < {tm}:")
                                with source.indent():
                                    source.writeline(
                                        f"T.fill(a_l1[valid_m:{tm}, :], 0)"
                                    )
                        if 1 not in prologues and not plan.shared_l1:
                            if plan.rhs_transposed:
                                source.writeline(
                                    f"T.copy(B[{batch_index}col:col + {valid_n}, kk:kk + {k_width}], b_l1{rhs_l1})"
                                )
                            else:
                                source.writeline(
                                    f"T.copy(B[{batch_index}kk:kk + {k_width}, col:col + {valid_n}], b_l1{rhs_l1}, transpose=True)"
                                )
                            if short_rhs:
                                source.writeline(f"T.fill(b_l1[{valid_n}:{tn}, :], 0)")
                            if n_tail:
                                # MAD keeps a fixed N pitch. Only the final
                                # input transfer and output store are cropped.
                                source.writeline(f"if valid_n < {tn}:")
                                with source.indent():
                                    source.writeline(
                                        f"T.fill(b_l1[valid_n:{tn}, :], 0)"
                                    )
                        source.splice(f"""
                            T.copy(a_l1{copy_rows}, a_l0{copy_rows})
                            T.copy({b_l1_src}, b_l0)
                            T.gemm(a_l0{lhs_mad}, b_l0{rhs_mad}, acc{gemm_rows}, transpose_B={b_transposed}, clear_accum={clear})
                        """)
                    if epilogue:
                        epilogue.emit_tile(source)
                    else:
                        source.writeline(
                            f"T.copy(acc{output_region}, C[{batch_index}row:row + {valid_m}, col:col + {valid_n}])"
                        )
    return source.getvalue()

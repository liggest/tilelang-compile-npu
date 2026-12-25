"""Bind matrix multiply operands and emit TileLang using a finalized plan."""

from __future__ import annotations

from math import prod

import torch
from torch._inductor import ir
from torch._inductor.utils import IndentedBuffer, ceildiv
from torch._inductor.virtualized import V

from .indexing import FLOAT_DTYPES
from .matmul_epilogue import MatmulEpilogue
from .matmul_prologue import MatmulPrologue
from .matmul_tiling import MatmulPlan, finalize_matmul
from .resources import CUBE_BLOCK, DMA_ALIGNMENT, UBAllocation, UBUsage


def _peel_k_tail(plan: MatmulPlan, prologues) -> bool:
    # Only producers with at least two full steps get a separate short MAD.
    step = plan.l1_k or plan.tile_k
    return bool(prologues) and plan.k > 2 * step and plan.k % plan.tile_k != 0


def _ub_tiles(plan, prologues, epilogue):
    # Only a pipeline over independent output tiles can overlap the bias
    # initialization or epilogue. Producers also run inside a K pipeline.
    output_versions = plan.stages if plan.k <= (plan.l1_k or plan.tile_k) else 1
    if plan.initialize_bias:
        yield ("ones_ub", (plan.tile_m // 2, CUBE_BLOCK), plan.dtype), output_versions
    for stage in prologues.values():
        # TileLang chooses which producer buffers rotate during lowering.
        # Budget all of them at the pipeline depth before that choice is known.
        for tile in stage.allocations:
            yield tile, plan.stages
    if epilogue:
        for tile in epilogue.allocations:
            yield tile, output_versions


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
        addmm_scales = template.addmm_scales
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
        plan = finalize_matmul(
            template.plan,
            prologue_slots=self.prologues.keys(),
            epilogue=bool(epilogue_nodes or addmm_scales),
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
        allocations = []
        for (name, shape, dtype), versions in _ub_tiles(
            plan, self.prologues, self.epilogue
        ):
            alignment = DMA_ALIGNMENT // dtype.itemsize
            elements = ceildiv(prod(shape), alignment) * alignment
            allocations.append(UBAllocation(name, elements, dtype, versions))
        # InsertND2NZ scratch at the loop copy can rotate independently of
        # the separate, single-use scratch at a peeled K tail.
        nz_versions = plan.stages + int(_peel_k_tail(plan, self.prologues))
        for prologue in self.prologues.values():
            allocations.extend(prologue.nz_scratch(nz_versions))
        if allocations:
            UBUsage(tuple(allocations)).check(template.ub_capacity_bytes)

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
    tiles = plan.tile_count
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


def matmul_source(
    plan: MatmulPlan, *, params=None, prologues=None, epilogue=None
) -> str:
    """Emit a tiny batched dot product or a Cube kernel with optional Vector stages."""
    tm, tn, tk = plan.tile_m, plan.tile_n, plan.tile_k
    stages = plan.stages
    assert stages is not None, "finalize_matmul must run before source emission"
    valid_m = min(plan.m, tm)
    valid_n = min(plan.n, tn)
    full_precision = plan.dtype == torch.float32
    dtype = FLOAT_DTYPES[plan.dtype]
    blocks = plan.blocks
    prologues = prologues or {}
    mixed = bool(prologues) or epilogue is not None
    b_transposed = plan.rhs_transposed or 1 not in prologues
    b_l1_src = "a_l1" if plan.shared_l1 else "b_l1"
    tiles_m, tiles_n = plan.tiles_m, plan.tiles_n
    tile_count = plan.tile_count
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
    l1_k = plan.l1_k or tk
    b_l1_shape = (tn, l1_k) if b_transposed else (l1_k, tn)
    b_shape = (tn, tk) if b_transposed else (tk, tn)
    launch = (
        f"T.MixedKernel({blocks}) as (bx, sid)"
        if mixed
        else f"T.Kernel({blocks}) as bx"
    )
    m_tail = plan.has_m_tail
    n_tail = plan.has_n_tail
    short_rows = f"[:{valid_m}, :]" if valid_m < tm else ""
    short_rhs = f"[:{valid_n}, :]" if valid_n < tn else ""
    copy_rows = "" if epilogue or full_precision else short_rows
    mad_m = tm if full_precision else valid_m
    gemm_rows = copy_rows
    padded_m = ceildiv(plan.m, CUBE_BLOCK) * CUBE_BLOCK
    if epilogue and short_rows:
        # MAD splits its logical rows evenly between the two Vector subcores.
        # L0A uses the physical pitch rounded up to a whole Cube block.
        mad_m = epilogue.cube_rows
        gemm_rows = f"[:{mad_m}, :]"
        if padded_m < tm:
            copy_rows = f"[:{padded_m}, :]"
    # A direct L0C store infers its pitch from the valid rows rounded to 16.
    # Match it in both the L0A copy and MAD if the last tile loses a fractal.
    compact_m = not epilogue and m_tail and padded_m % tm != 0
    if compact_m or (not epilogue and full_precision and padded_m < tm):
        # The prologue search can also pick a single oversized M tile.
        mad_m = "padded_m" if compact_m else padded_m
        copy_rows = gemm_rows = f"[:{mad_m}, :]"
    steps = ceildiv(plan.k, l1_k)
    pipeline_tiles = steps == 1 and stages > 1
    # With several full producer tiles, keep clipping and the short MAD
    # out of the K pipeline. The last step reuses the same accumulator.
    remainder = plan.k % tk
    peel_k = _peel_k_tail(plan, prologues)
    if m_tail:
        valid_m = "valid_m"
    if n_tail:
        valid_n = "valid_n"
    output_region = ""
    if short_rows or short_rhs or m_tail or n_tail:
        m_end = valid_m if short_rows or short_rhs or m_tail else ""
        n_end = valid_n if short_rhs or n_tail else ""
        output_region = f"[:{m_end}, :{n_end}]"

    def emit_k_step(k_width, clear):
        # L1-to-L0 copies are aligned. Only MAD and the GM transfers need
        # the valid K width. An ordinary RHS producer splits K along rows.
        lhs_l1, rhs_l1 = short_rows, short_rhs
        lhs_mad, rhs_mad = gemm_rows, ""
        if k_width != l1_k:
            lhs_l1 = f"[:{valid_m}, :{k_width}]"
            rhs_l1 = f"[:{valid_n}, :{k_width}]"
            lhs_mad = f"[:{mad_m}, :{k_width}]"
            rhs_mad = f"[:, :{k_width}]" if b_transposed else f"[:{k_width}, :]"
        else:
            if m_tail:
                lhs_l1 = "[:valid_m, :]"
            if n_tail:
                rhs_l1 = "[:valid_n, :]"
        for prologue in prologues.values():
            prologue.emit_tile(source, full_k=k_width == l1_k)
        if 0 not in prologues:
            source.writeline(
                f"T.copy(A[{batch_index}row:row + {valid_m}, kk:kk + {k_width}], a_l1{lhs_l1})"
            )
            if (epilogue or full_precision or plan.shared_l1) and short_rows:
                source.writeline(f"T.fill(a_l1[{valid_m}:{tm}, :], 0)")
            if m_tail:
                source.writeline(f"if valid_m < {tm}:")
                with source.indent():
                    source.writeline(f"T.fill(a_l1[valid_m:{tm}, :], 0)")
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
                    source.writeline(f"T.fill(b_l1[valid_n:{tn}, :], 0)")
        inner_steps = l1_k // tk
        a_slice, b_slice = copy_rows, ""
        if inner_steps > 1:
            source.writeline(f"for inner in T.unroll({inner_steps}):")
            columns = f"inner * {tk}:inner * {tk} + {tk}"
            a_slice = b_slice = f"[:, {columns}]"
            clear = f"step * {inner_steps} + inner == 0"
        if plan.initialize_bias:
            clear = "False"
        with source.indent(int(inner_steps > 1)):
            source.splice(f"""
                T.copy(a_l1{a_slice}, a_l0{copy_rows})
                T.copy({b_l1_src}{b_slice}, b_l0)
                T.gemm(a_l0{lhs_mad}, b_l0{rhs_mad}, acc{gemm_rows}, transpose_B={b_transposed}, clear_accum={clear})
            """)

    with source.indent():
        source.writeline(f"with {launch}:")
        with source.indent():
            source.writeline("")
            source.writeline(f'a_l1 = T.alloc_l1(({tm}, {l1_k}), "{dtype}")')
            if not plan.shared_l1:
                source.writeline(f'b_l1 = T.alloc_l1({b_l1_shape}, "{dtype}")')
            source.writeline(f'a_l0 = T.alloc_l0a(({tm}, {tk}), "{dtype}")')
            source.writeline(f'b_l0 = T.alloc_l0b({b_shape}, "{dtype}")')
            source.writeline(f'acc = T.alloc_l0c(({tm}, {tn}), "float32")')
            if plan.initialize_bias:
                # Until T.gemm exposes BiasTable, seed L0C once per output tile
                # with ones[M,1] @ bias[1,N]. Storage is aligned to a Cube block,
                # but MAD reads only the single initialized K column.
                source.splice(f"""
                    ones_l1 = T.alloc_l1(({tm}, {plan.bias_k}), "{dtype}")
                    bias_l1 = T.alloc_l1(({tn}, {plan.bias_k}), "{dtype}")
                    ones_l0 = T.alloc_l0a(({tm}, {plan.bias_k}), "{dtype}")
                    bias_l0 = T.alloc_l0b(({tn}, {plan.bias_k}), "{dtype}")
                    bias_gm = T.reshape(bias, (1, {plan.n}))
                """)
            if full_precision:
                source.writeline("T.set_hf32_mode(None)")
            for (name, shape, ub_dtype), _ in _ub_tiles(plan, prologues, epilogue):
                source.writeline(
                    f'{name} = T.alloc_shared({shape}, "{FLOAT_DTYPES[ub_dtype]}")'
                )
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
                    if plan.initialize_bias:
                        source.splice(f"""
                            T.fill(ones_ub, 1)
                            T.dual_copy(ones_ub, ones_l1)
                            T.copy(bias_gm[0:1, col:col + {valid_n}], bias_l1[:{valid_n}, :1], transpose=True)
                            T.copy(ones_l1, ones_l0)
                            T.copy(bias_l1, bias_l0)
                            T.gemm(ones_l0[:{mad_m}, :1], bias_l0[:, :1], acc{gemm_rows}, transpose_B=True, clear_accum=True)
                        """)
                    if not pipeline_tiles:
                        count = steps - int(peel_k)
                        if stages > 1 or prologues:
                            k_loop = f"T.Pipelined({count}, num_stages={stages})"
                        else:
                            k_loop = f"T.serial({count})"
                        source.writeline(f"for step in {k_loop}:")
                    with source.indent(0 if pipeline_tiles else 1):
                        source.writeline(
                            "kk = 0" if pipeline_tiles else f"kk = step * {l1_k}"
                        )
                        width = l1_k
                        if remainder and not peel_k:
                            width = plan.k if steps == 1 else "valid_k"
                            if steps > 1:
                                source.writeline(
                                    f"valid_k = T.min({plan.k} - kk, {tk})"
                                )
                        emit_k_step(width, "True" if pipeline_tiles else "step == 0")
                    if peel_k:
                        source.writeline(f"kk = {plan.k - remainder}")
                        emit_k_step(remainder, "False")
                    if epilogue:
                        epilogue.emit_tile(source)
                    else:
                        source.writeline(
                            f"T.copy(acc{output_region}, C[{batch_index}row:row + {valid_m}, col:col + {valid_n}])"
                        )
    return source.getvalue()

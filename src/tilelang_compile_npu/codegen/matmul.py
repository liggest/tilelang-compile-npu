"""Plan a static dense matrix multiply and emit its TileLang Cube source."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import sympy
import torch
from torch._inductor import ir
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import FLOAT_DTYPES
from .matmul_epilogue import MatmulEpilogue
from .matmul_prologue import PROLOGUE_TILE, MatmulPrologue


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

    @property
    def rhs_storage_shape(self) -> tuple[int, int]:
        """Shape of the contiguous RHS tensor passed to the generated kernel."""
        return (self.n, self.k) if self.rhs_transposed else (self.k, self.n)


def plan_matmul(
    lhs_shape: Sequence[int],
    rhs_shape: Sequence[int],
    *,
    lhs_stride: Sequence[int],
    rhs_stride: Sequence[int],
    dtype: torch.dtype,
    max_blocks: int,
    lhs_offset: int = 0,
    rhs_offset: int = 0,
) -> MatmulPlan | None:
    """Select a template for logical A[M,K] @ B[K,N] with one common dtype.

    The caller checks that both inputs share a dtype and device and supplies
    the finalized layouts. A rejected layout can stay on Inductor's extern path.
    """
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if any(
        len(values) != 2 for values in (lhs_shape, rhs_shape, lhs_stride, rhs_stride)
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
    )
    if not all(isinstance(value, (int, sympy.Integer)) for value in metadata):
        return None
    if lhs_offset != 0 or rhs_offset != 0 or max_blocks <= 0:
        return None

    m, k = map(int, lhs_shape)
    rhs_k, n = map(int, rhs_shape)
    if min(m, n, k) <= 0 or rhs_k != k or n % 16 or k % 16:
        return None
    if m >= 16 and m % 16:
        return None
    if tuple(lhs_stride) != (k, 1):
        return None
    rhs_transposed = tuple(rhs_stride) == (1, k)
    if not rhs_transposed and tuple(rhs_stride) != (n, 1):
        return None

    tile_m = 32 if m % 32 == 0 else 16
    tile_n = next(tile for tile in (64, 32, 16) if n % tile == 0)
    # Each copy and MAD uses a full K tile. Take the largest aligned divisor
    # up to the measured K256 limit so the loop covers K without a tail.
    tile_k = next(tile for tile in (256, 128, 64, 32, 16) if k % tile == 0)
    tiles = max(1, m // tile_m) * (n // tile_n)
    return MatmulPlan(
        m,
        n,
        k,
        dtype,
        rhs_transposed,
        tile_m,
        tile_n,
        tile_k,
        min(tiles, int(max_blocks)),
    )


def _plan_epilogue(plan, max_blocks, *, row_bias_addmm):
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

    # PTO derives the L0C-to-UB copy pitch from the M extent rounded up to 16.
    tile_n = min(plan.tile_n, plan.tile_m)
    tiles = max(1, plan.m // plan.tile_m) * (plan.n // tile_n)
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

    def __init__(
        self, template, prologue_nodes, epilogue_nodes, *, eliminated, max_blocks
    ):
        plan = template.plan
        self.args = MatmulArguments()
        self.removed_buffers = set()
        self.prologue = self.epilogue = None
        if len(prologue_nodes) > 1:
            raise NotImplementedError("TileLang supports one matmul prologue")
        if prologue_nodes:
            self.prologue = MatmulPrologue(template, prologue_nodes[0])
            self.removed_buffers.add(self.prologue.output)
            plan = replace(plan, tile_k=PROLOGUE_TILE)
        if epilogue_nodes or template.addmm:
            plan = _plan_epilogue(
                plan,
                max_blocks,
                row_bias_addmm=template.addmm
                and len(template.inputs) == 3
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
            if self.prologue is None or self.prologue.slot != slot:
                self.args.bind(
                    value.get_name(),
                    tuple(map(int, value.get_size())),
                    plan.dtype,
                    parameter=param,
                    layout=value.get_layout(),
                )
        if self.prologue:
            self.prologue.replay(self.args)
        if epilogue_nodes or template.addmm:
            self.epilogue = MatmulEpilogue(
                plan, template.get_name(), self.args, eliminated
            )
            if template.addmm:
                (bias,) = template.inputs[2:] or (None,)
                self.epilogue.addmm(plan.dtype, bias)
            self.epilogue.replay(epilogue_nodes)
            self.removed_buffers.update(self.epilogue.removed_buffers)
        else:
            self.args.bind(
                template.get_name(), (plan.m, plan.n), plan.dtype, parameter="C"
            )

    def codegen(self):
        return matmul_source(
            self.plan,
            params=self.args.declarations(),
            prologue=self.prologue,
            epilogue=self.epilogue,
        )


def _parameter(name, shape, dtype):
    return f'{name}: T.Tensor({shape}, "{FLOAT_DTYPES[dtype]}")'


def matmul_source(
    plan: MatmulPlan, *, params=None, prologue=None, epilogue=None
) -> str:
    """Emit one Cube kernel with optional Vector stages before and after MAD."""
    tm, tn, tk = plan.tile_m, plan.tile_n, plan.tile_k
    valid_m = min(plan.m, tm)
    dtype = FLOAT_DTYPES[plan.dtype]
    blocks = plan.blocks
    mixed = prologue is not None or epilogue is not None
    tiles_n = plan.n // tn
    tile_count = max(1, plan.m // tm) * tiles_n
    rounds, tail = divmod(tile_count, blocks)
    if params is None:
        params = [
            _parameter("A", (plan.m, plan.k), plan.dtype),
            _parameter("B", plan.rhs_storage_shape, plan.dtype),
            _parameter("C", (plan.m, plan.n), plan.dtype),
        ]

    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T


        @T.prim_func
        def main({", ".join(params)}):
    """)
    launch = (
        f"T.MixedKernel({blocks}) as (bx, sid)"
        if mixed
        else f"T.Kernel({blocks}) as bx"
    )
    short_rows = f"[:{valid_m}, :]" if valid_m < tm else ""
    copy_rows = "" if epilogue else short_rows
    gemm_rows = (
        f"[:{epilogue.cube_rows}, :]" if epilogue and valid_m < tm else short_rows
    )
    with source.indent():
        source.writeline(f"with {launch}:")
        with source.indent():
            source.splice(f'''
                a_l1 = T.alloc_l1(({tm}, {tk}), "{dtype}")
                b_l1 = T.alloc_l1(({tn}, {tk}), "{dtype}")
                a_l0 = T.alloc_l0a(({tm}, {tk}), "{dtype}")
                b_l0 = T.alloc_l0b(({tn}, {tk}), "{dtype}")
                acc = T.alloc_l0c(({tm}, {tn}), "float32")
            ''')
            if prologue:
                source.splice(prologue.allocations)
            if epilogue:
                source.splice(epilogue.allocations)
            # All three mixed subcores need identical trip counts. A partial
            # round branch obscures disjoint Vector stores from AutoSchedule.
            round_bound = (
                f"({tile_count + blocks - 1} - bx) // {blocks}"
                if mixed and tail
                else rounds + bool(tail)
            )
            source.writeline(f"for iteration in T.serial({round_bound}):")
            with source.indent():
                source.writeline(f"tile = iteration * {blocks} + bx")
                if not mixed:
                    source.writeline(f"if tile < {tile_count}:")
                with source.indent(0 if mixed else 1):
                    source.splice(f"""
                        row = tile // {tiles_n} * {tm}
                        col = tile % {tiles_n} * {tn}
                    """)
                    steps = plan.k // tk
                    k_loop = (
                        f"T.Pipelined({steps}, num_stages=1)"
                        if prologue
                        else f"T.serial({steps})"
                    )
                    source.writeline(f"for step in {k_loop}:")
                    with source.indent():
                        source.writeline(f"kk = step * {tk}")
                        if prologue:
                            prologue.emit_tile(source)
                        if prologue is None or prologue.slot != 0:
                            source.writeline(
                                f"T.copy(A[row:row + {valid_m}, kk:kk + {tk}], a_l1{short_rows})"
                            )
                            if epilogue and short_rows:
                                source.writeline(f"T.fill(a_l1[{valid_m}:{tm}, :], 0)")
                        if prologue is None or prologue.slot != 1:
                            if plan.rhs_transposed:
                                source.writeline(
                                    f"T.copy(B[col:col + {tn}, kk:kk + {tk}], b_l1)"
                                )
                            else:
                                source.writeline(
                                    f"T.copy(B[kk:kk + {tk}, col:col + {tn}], b_l1, transpose=True)"
                                )
                        source.splice(f"""
                            T.copy(a_l1{copy_rows}, a_l0{copy_rows})
                            T.copy(b_l1, b_l0)
                            T.gemm(a_l0{gemm_rows}, b_l0, acc{gemm_rows}, transpose_B=True, clear_accum=step == 0)
                        """)
                    if epilogue:
                        epilogue.emit_tile(source)
                    else:
                        source.writeline(
                            f"T.copy(acc{short_rows}, C[row:row + {valid_m}, col:col + {tn}])"
                        )
    return source.getvalue()

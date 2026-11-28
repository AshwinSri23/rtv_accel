"""
codegen.py — scheduled TIR to RTV-Accel instructions.

This is the piece TVM cannot supply: no framework knows your encoding, your
SRAM slots, or your dependency tokens. But note what it does NOT do -- it
computes no addresses. Every offset and stride below is read off the TIR,
which TVM derived from the buffer types. That is the ~276 lines of
byte-vs-element arithmetic the hand-written compiler carried, and the source
of roughly seven of this project's bugs.

The codegen FULLY UNROLLS. That is not a simplification, it is forced: the
ISA has no control flow, so a loop in the TIR must become repeated
instructions. It is also why each decode step is a fresh ~12M-instruction
program -- a hardware property this changes nothing about.

Structure produced by rtv_tvm.schedule, which this walks:

    for i_0, j_0:                    output tiles
        update_o_init                zero the accumulator
        for k_0:
            A_shared / B_shared      -> LOAD_TILE
            rtv_compute_gemm         -> COMPUTE_GEMM (accumulate on k_0 != 0)
        C_shared                     -> STORE_TILE
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tvm_ffi                                           # noqa: E402
import tvm.ir as tir_ir                                  # noqa: E402
import tvm.tirx as tir                                   # noqa: E402
from rtv_isa import (Opcode, ActivationMode, SRAMMap, DType,  # noqa: E402
                     encode, decode, to_bytes)

# Backward-compatibility aliases
NPUOpcodes = Opcode
NPUActivations = ActivationMode

from compiler_state import TILE                          # noqa: E402  (pe_array_dim of the chip config)
# SRAM slots for the three staged tiles. Fixed here rather than allocated:
# the schedule stages exactly three buffers, and giving them stable homes
# keeps this codegen readable. A general version would map TVM's
# sblock_alloc_buffer decls onto an allocator.
# Softmax keeps two scalars live simultaneously (see _reduce), so the scratch
# region is addressed as two 4-byte slots rather than one.
SCALAR_MAX = SRAMMap.SCALAR_SCRATCH_BASE
SCALAR_SUM = SRAMMap.SCALAR_SCRATCH_BASE + 4
DEP = {"A": 1, "B": 2}
# Rotating tags for the K-loop's prefetch pipeline. DEP above is one fixed tag
# per operand role, which caps prefetch at one step ahead (dep_done[tag] is
# overwritten by a newer load). Tags 8-15 are unused elsewhere: A takes 8-11,
# B takes 12-15, so up to 4 steps can be in flight with distinct tags.
ROT_A_BASE, ROT_B_BASE, MAX_PIPE_DEPTH = 8, 12, 4


def _slot_map(kind: str, width: int) -> dict:
    """
    SRAM addresses for A/B/C, spaced for the ACTUAL element width in use.

    Was two fixed module-level dicts (SLOT, EW_SLOT) computed once at import
    time with the default width=1 (INT8) -- silently wrong for any wider
    dtype, and never caught because every one of the 28 existing tests uses
    the INT8 default. Confirmed the failure mode directly: a 16x16 FP32 tile
    is 1024 bytes, but input_slot(0)/input_slot(1) at width=1 are only 256
    bytes apart, so operand A's FP32 tile would run straight through where
    operand B's tile starts. GEMM's A/B never collided even at width=1
    (different zones -- input vs weight -- both happen to start at their
    zone's byte 0 regardless of spacing), which is exactly why this stayed
    hidden: the one kind that was never wrong made the bug in the other
    kind look untested rather than broken.

    Elementwise ops keep both operands in the input zone: ELEMWISE_ADD/MUL
    read operand B from an SRAM address carried in the stride field.
    """
    if kind == "gemm":
        return {"A": SRAMMap.input_slot(0, width),
                "B": SRAMMap.weight_slot(0, width),
                "C": SRAMMap.output_slot(0)}
    return {"A": SRAMMap.input_slot(0, width),
            "B": SRAMMap.input_slot(1, width),
            "C": SRAMMap.input_slot(0, width)}


def _loop_names(expr, out=None):
    """Names of every Var appearing in an index expression."""
    out = set() if out is None else out
    if isinstance(expr, tir.Var):
        out.add(expr.name)
    for f in ("a", "b"):
        if hasattr(expr, f):
            _loop_names(getattr(expr, f), out)
    return out


def _eval(expr, env):
    """Evaluate a TIR index expression against concrete loop values.

    Only the node types the schedule actually produces are handled; anything
    else raises rather than silently returning a wrong address, because a
    wrong address is exactly the failure mode this file exists to avoid.
    """
    if isinstance(expr, tir.IntImm):
        return int(expr.value)
    if isinstance(expr, tir.Var):
        return env[expr.name]
    if isinstance(expr, tir.Add):
        return _eval(expr.a, env) + _eval(expr.b, env)
    if isinstance(expr, tir.Mul):
        return _eval(expr.a, env) * _eval(expr.b, env)
    if isinstance(expr, tir.FloorDiv):
        return _eval(expr.a, env) // _eval(expr.b, env)
    if isinstance(expr, tir.FloorMod):
        return _eval(expr.a, env) % _eval(expr.b, env)
    raise NotImplementedError(f"codegen cannot evaluate {type(expr).__name__}")


class Codegen:
    """Walks scheduled TIR and appends to an NPUCompiler's instruction stream."""

    def __init__(self, compiler, dram, dtype=DType.INT8, kind="gemm"):
        self.c = compiler
        self.dram = dram          # buffer name -> DRAM base address
        self.dtype = dtype
        self.w = DType.BYTES[dtype]
        # `kind` selects the slot map and the output element width. A GEMM
        # writes an INT32 (or, at FP32, an FP32) accumulator; an elementwise
        # op writes at the operand width. Computed from self.w, not a fixed
        # module-level dict -- see _slot_map's docstring.
        self.kind = kind
        # Column count REDUCE/SCALAR_ALU operate over (default one tile). A
        # hand-driven single-row softmax over several key tiles sets this to
        # the full row width: both ops already work over a whole dim_m x dim_n
        # region.
        self.dim_n = TILE
        # ISA v1.7: {operand key: SRAM address of a uint32 byte offset}. LOADs of that
        # operand become INDIRECT_ADDR: dram_addr + SRAM[ptr] (data-dependent addressing,
        # e.g. an MoE expert chosen on-device by REDUCE_ARGMAX).
        self.indirect = {}
        self.slot = _slot_map(kind, self.w)
        self.out_w = 4 if kind in ("gemm", "reduce") else DType.BYTES[dtype]
        # Keyed by activation, not a single counter: softmax runs a MAX
        # reduction and a SUM reduction over the same tiles, and each needs
        # its own "have I emitted yet" state or the second would wrongly
        # accumulate onto the first's leftovers.
        self._reduce_count = {}
        # RMS_SCALE's numerator: a compile-time constant from the scale plan,
        # not something TVM can know. Callers override it.
        self.SCALAR_MAX, self.SCALAR_SUM = SCALAR_MAX, SCALAR_SUM
        self.scale_num = 0
        # Q8.8 temperature for EXP_SUB; 0 keeps the ISA's fixed default.
        self.temperature = 0
        # DRAM address of the 256-entry LUT, for nonlinearity kernels.
        self.lut_dram = None
        self._lut_loaded = False
        # Buffer short-names ("A"/"B"/"C") for which _tile_copy should skip
        # the LOAD_TILE/STORE_TILE entirely -- the data is already sitting
        # in SRAM at self.slot[name] (typically pinned by the caller to a
        # fixed c_slot address another op just computed into, or is about
        # to consume from), so there is nothing to move. See
        # tvm_backend._emit_swiglu_ffn_resident_fp32 for the motivating
        # case: chaining a GEMM's C output directly into SiLU/ELEMWISE_MUL
        # without round-tripping DRAM in between. Both COMPUTE_GEMM's C
        # (hardware-fixed to a c_slot address) and EXEC_ALU's operands
        # (genuinely arbitrary SRAM addresses -- confirmed directly against
        # pe_array.cpp, no zone restriction in hardware) support this; only
        # LOAD_TILE/STORE_TILE's own DRAM traffic is what gets skipped.
        self.skip_tile_io = set()
        # Row count for LOAD_TILE/STORE_TILE/EXEC_ALU/REDUCE/SCALAR_ALU's
        # dim_m field. Every one of those was a literal TILE(16) constant
        # until genuinely batched (real, DIFFERENT per-row) softmax/RMSNorm
        # needed it to be 1: REDUCE/SCALAR_ALU are hardware ops that
        # collapse/broadcast across a WHOLE dim_m x dim_n SRAM region with
        # no per-row mode (confirmed against pe_array.cpp -- M, N are real
        # parameters, but there's exactly one output/one applied scalar
        # regardless of M), and TVM's schedule.py primitives always split
        # every axis into TILE-sized chunks (`sch.split(i, factors=[None,
        # TILE])`), which can't express an M=1 axis at all -- so a genuine
        # per-row op has to bypass schedule.py/tensorize entirely and drive
        # these primitives directly with dim_m=1. See
        # tvm_backend._emit_softmax_rows_fp32. COMPUTE_GEMM is NOT threaded
        # through this: it's inherently row-parallel (each output row only
        # depends on its own input row), so a real M=16 GEMM is already
        # correct for 16 genuinely different rows with no change needed --
        # only REDUCE/SCALAR_ALU/the tile-move opcodes collapse rows.
        self.dim_m = TILE
        # COMPUTE_GEMM's hardware C output slot (0-15, see rtv_isa.py's
        # c_slot documentation). 0 is the v1-compatible default, matching
        # _slot_map("gemm")'s own C entry (SRAMMap.output_slot(0)) -- keep
        # this and self.slot["C"] pointing at the SAME slot index/address,
        # or COMPUTE_GEMM will write to a different physical location than
        # whatever the STORE_TILE (or a resident consumer) reads from.
        self.c_slot = 0

    # -- helpers ---------------------------------------------------------
    def _emit_word(self, word: int):
        raw = to_bytes(word)
        if hasattr(self.c, "instruction_stream"):
            self.c.instruction_stream.extend(raw)
        elif hasattr(self.c, "_emit"):
            if hasattr(self.c, "instructions"):
                self.c.instructions.append(word)
        elif isinstance(self.c, bytearray):
            self.c.extend(raw)
        elif isinstance(self.c, list):
            self.c.append(word)

    def _wait(self, dep_id: int):
        word = encode(opcode=Opcode.WAIT_SYNC, dep_id=dep_id)
        self._emit_word(word)

    def _tile_copy(self, realize, env, slot_override=None, dep_override=None):
        """A 16x16 staging block: emit one LOAD_TILE or STORE_TILE.

        The block's body copies element by element; the instruction moves the
        whole tile, so only the base index matters. Row pitch comes from the
        source buffer's own shape -- TVM's, not ours.

        slot_override: use this SRAM address instead of the operand's usual
        fixed slot. Only _gemm_k_loop uses this, to alternate the weight
        (B) operand between two slots for double buffering -- everything
        else keeps a fixed slot per operand, unchanged.

        dep_override: use this dep_id tag for the LOAD_TILE instead of the
        operand's fixed one (the K-loop rotates tags per step).
        """
        block = realize.block
        store = block.body
        while not isinstance(store, tir.BufferStore):
            store = store.body if hasattr(store, "body") else store.block.body
        dst, src = store.buffer, store.value.buffer

        base = dict(env)
        for it in block.iter_vars:
            if it.var.name.startswith("ax"):
                base[it.var.name] = 0
        for iv, val in zip(block.iter_vars, realize.iter_values):
            base[iv.var.name] = _eval(val, dict(base, **{
                n: 0 for n in _loop_names(val) if n.startswith("ax")}))
        idx_src = [_eval(i, base) for i in store.value.indices]
        idx_dst = [_eval(i, base) for i in store.indices]

        if len(idx_src) < 2 or len(idx_dst) < 2:
            return

        to_sram = str(dst.scope()) == "shared"
        outer = src if to_sram else dst
        key = (dst if to_sram else src).name.split("_")[0]
        if key in self.skip_tile_io:
            # Resident operand: self.slot[key] already holds the right data
            # (pinned by the caller), so there is no DRAM traffic to emit --
            # not even a dram_addr lookup, since a purely-resident buffer
            # need not have a real DRAM entry in self.dram at all.
            return
        # Row pitch defaults to the buffer's own width (a tightly packed
        # (M, N) buffer), but respects an EXPLICIT stride if the caller
        # declared one via match_buffer(..., strides=[...]) -- which is
        # exactly how a column slice of a WIDER matrix is expressed (e.g.
        # attention's per-head slice of a (M, n_heads*head_dim) Q buffer:
        # shape (M, head_dim), stride (q_dim, 1), so consecutive rows of
        # the slice are q_dim elements apart, not head_dim). A default
        # (contiguous) buffer's .strides is an empty tuple, not absent --
        # confirmed directly against this TVM build.
        pitch = (int(outer.strides[-2]) if outer.strides
                 else int(outer.shape[-1])) * self.w
        row, col = (idx_src if to_sram else idx_dst)
        addr = self.dram[outer.name] + row * pitch + col * self.w
        slot = slot_override if slot_override is not None else self.slot[key]

        if to_sram:
            extra = {}
            if key in self.indirect:
                ptr = self.indirect[key]
                extra = dict(activation=int(ActivationMode.INDIRECT_ADDR), dim_k=ptr & 0xFF,
                             c_slot=(ptr >> 8) & 0xF, dram_hi=(ptr >> 12) & 0xF)
            word = encode(opcode=Opcode.LOAD_TILE, dep_id=(dep_override if dep_override is not None
                                  else DEP.get(key, 3)),
                          dram_addr=addr, sram_addr=slot, dim_m=self.dim_m,
                          dim_n=TILE * self.w, stride=pitch,
                          dtype=int(self.dtype), **extra)
            self._emit_word(word)
        else:
            ew = self.out_w
            # Same fix as the LOAD_TILE branch above, and for the same
            # reason -- this is a SEPARATE pitch computation (STORE_TILE's
            # output element width can differ from the input's, via
            # self.out_w), so it silently ignored an explicit stride too.
            # Caught by attention's multi-head output: writing each head's
            # column slice into a shared (M, n_heads*head_dim) buffer used
            # the wrong (narrow) pitch, so row 1's write landed inside row
            # 0's own head_dim-wide span instead of q_dim further along --
            # every row past 0 silently corrupted by the next head's store.
            pitch = (int(outer.strides[-2]) if outer.strides
                     else int(outer.shape[-1])) * ew
            addr = self.dram[outer.name] + row * pitch + col * ew
            word = encode(opcode=Opcode.STORE_TILE, dram_addr=addr,
                          sram_addr=slot, dim_m=self.dim_m, dim_n=TILE * ew,
                          stride=pitch, dtype=int(self.dtype))
            self._emit_word(word)

    def _elemwise(self, activation):
        """EXEC_ALU binary op: A op= B in place, B addressed via stride."""
        for k in ("A", "B"):
            self._wait(DEP[k])
        word = encode(opcode=Opcode.EXEC_ALU, sram_addr=self.slot["A"],
                      stride=self.slot["B"], dim_m=self.dim_m, dim_n=TILE,
                      activation=int(activation), dtype=int(self.dtype))
        self._emit_word(word)

    def _reduce(self, activation, scalar_addr=None):
        """REDUCE: a tile collapses to one INT32 scalar."""
        self._wait(DEP["A"])
        accumulate = self._reduce_count.get(activation, 0) > 0
        dest_sram = (self.SCALAR_MAX if scalar_addr is None else scalar_addr) & 0xFFFF
        word = encode(opcode=Opcode.REDUCE, dep_id=0, dram_addr=0,
                      sram_addr=dest_sram, stride=self.slot["A"],
                      dim_m=self.dim_m, dim_n=self.dim_n, activation=int(activation),
                      accumulate=accumulate, dtype=int(self.dtype))
        self._emit_word(word)
        self._reduce_count[activation] = self._reduce_count.get(activation, 0) + 1

    def _tile_scalar(self, activation, imm=0, scalar_addr=None):
        """SCALAR_ALU: a tile combined with one scalar held in SRAM."""
        self._wait(DEP["A"])
        dest_sram = (self.SCALAR_MAX if scalar_addr is None else scalar_addr) & 0xFFFF
        word = encode(opcode=Opcode.SCALAR_ALU, dep_id=0, dram_addr=imm,
                      sram_addr=dest_sram, stride=self.slot["A"],
                      dim_m=self.dim_m, dim_n=self.dim_n, activation=int(activation),
                      dtype=int(self.dtype))
        self._emit_word(word)

    def _unary(self, activation):
        """EXEC_ALU with one operand: TRANSPOSE, or a nonlinearity by table."""
        self._wait(DEP["A"])
        if activation == ActivationMode.LUT:
            if self.lut_dram is None:
                raise ValueError("LUT kernel needs codegen.lut_dram set to the "
                                 "DRAM address of the 256-entry table")
            if not self._lut_loaded:
                load_word = encode(opcode=Opcode.LOAD_TILE, dep_id=6,
                                   dram_addr=self.lut_dram,
                                   sram_addr=SRAMMap.CORR_SCRATCH,
                                   dim_m=1, dim_n=256, stride=256,
                                   dtype=int(self.dtype))
                self._emit_word(load_word)
                self._wait(6)
                self._lut_loaded = True
            op_b = SRAMMap.CORR_SCRATCH
        else:
            op_b = 0
        word = encode(opcode=Opcode.EXEC_ALU, sram_addr=self.slot["A"],
                      stride=op_b, dim_m=TILE if activation == ActivationMode.TRANSPOSE else self.dim_m,
                      dim_n=TILE,
                      activation=int(activation), dtype=int(self.dtype))
        self._emit_word(word)

    def _gemm(self, env, skip_wait=False):
        """The tensorized call. accumulate follows the K loop position.

        skip_wait: _gemm_k_loop already waited for this step's operands
        itself (it needs to, before issuing the next tile's prefetch) --
        WAIT_SYNC on an already-satisfied dep is harmless, but redundant,
        so the double-buffered path skips the second one explicitly rather
        than relying on that.
        """
        if not skip_wait:
            for k in ("A", "B"):
                self._wait(DEP[k])
        accumulate = env.get("__k__", 0) != 0
        word = encode(opcode=Opcode.COMPUTE_GEMM, dep_id=1,
                      sram_addr=self.slot["A"], stride=self.slot["B"],
                      dim_m=TILE, dim_n=TILE, dim_k=TILE,
                      activation=ActivationMode.NONE,
                      accumulate=accumulate, c_slot=self.c_slot,
                      dtype=int(self.dtype))
        self._emit_word(word)

    def _gemm_k_loop(self, node, env):
        """A GEMM's K-reduction loop, with the weight operand (B)
        double-buffered across two SRAM slots.

        Why: the generic tir.For recursion (one full LOAD/WAIT/COMPUTE per
        step, in TIR order) never overlaps a K-tile's weight DMA with
        anything -- confirmed directly against rtv_sim's cycle model
        before writing this: the next tile's LOAD_TILE isn't even ISSUED
        until the current tile's COMPUTE_GEMM instruction has already been
        emitted and executed, so there is nothing for LOAD_TILE's
        non-blocking latency to hide behind. Mirrors compile_linear's
        documented scheme in spirit -- weight tiles alternate
        weight_slot(0)/weight_slot(1), and the NEXT tile's DMA is issued
        before the CURRENT tile's compute so the DMA engine and PE array
        run concurrently -- but pipelines only ONE step ahead rather than
        compile_linear's two, specifically to avoid a real hazard that
        version would hit here: LOAD_TILE's dep_id is a small, REUSED tag
        (DEP["B"] == 2 always), and dep_done[dep_id] is simply overwritten
        on each new LOAD_TILE for that tag (confirmed against
        simulator.cpp). Issuing tile k+2's load before tile k's WAIT would
        overwrite dep_done[2] with k+2's completion time before k's own
        load was ever waited on -- safe in that it can only make a wait
        MORE conservative, never read stale data, but it defeats the point
        for that step. Waiting for step k's B FIRST, then prefetching
        step k+1 into the OTHER slot, then computing, means dep_done[2]
        always reflects exactly the load just waited for, and the
        prefetch itself overlaps with THIS step's COMPUTE_GEMM (the
        thing that actually advances sim_clock), not with a wait.

        The activation operand (A) is NOT double-buffered here either --
        neither is compile_linear's -- correctness first; overlapping A's
        load is a separate, later optimization there too.

        Falls back to the plain per-step recursion if the loop body isn't
        the exact [A_shared load, B_shared load, GEMM] shape schedule_matmul
        produces, rather than guessing at a structure that isn't there.
        """
        name = node.loop_var.name
        k_tiles = int(node.extent)
        body = node.body
        a_realize = b_realize = gemm_node = None
        if isinstance(body, tir.SeqStmt) and len(body.seq) >= 3:
            a_realize = self._staging_block(body.seq[0])
            b_realize = self._staging_block(body.seq[1])
            gemm_node = body.seq[2]
        if a_realize is None or b_realize is None:
            for v in range(k_tiles):
                self.visit(node.body, dict(env, **{name: v, "__k__": v}))
            return

        # Pipeline depth: how many K-steps' operands are resident at once.
        # Limited by SRAM slot capacity per zone and by the rotating tags.
        # D slots means prefetching D-1 steps ahead of the compute.
        slot_bytes = 0x100 * self.w if self.w < 4 else 0x400
        zone = 0x400 if self.w < 4 else 0x400 * MAX_PIPE_DEPTH
        depth = max(1, min(k_tiles, MAX_PIPE_DEPTH, zone // slot_bytes,
                           getattr(self, "pipe_depth", MAX_PIPE_DEPTH)))
        if depth < 2:
            for v in range(k_tiles):
                self.visit(node.body, dict(env, **{name: v, "__k__": v}))
            return

        def load_a(step, slot_addr):
            self._tile_copy(a_realize, dict(env, **{name: step, "__k__": step}),
                            slot_override=slot_addr,
                            dep_override=ROT_A_BASE + step % depth)

        def load_b(step, slot_addr):
            self._tile_copy(b_realize, dict(env, **{name: step, "__k__": step}),
                            slot_override=slot_addr,
                            dep_override=ROT_B_BASE + step % depth)

        # Both operands are pipelined (buffering only B measured as a no-op:
        # WAIT_SYNC stalls to the latest unmet dependency, so A's un-overlapped
        # reload dominates). Step s uses slot s % depth and tags (A, B) =
        # (ROT_A_BASE, ROT_B_BASE) + s % depth, so every in-flight load has its
        # own tag and dep_done[tag] always refers to exactly that load. At
        # iteration s we prefetch step s+depth-1 into slot (s-1) % depth, which
        # the already-executed GEMM s-1 was the last to read.
        a_slots = [self.slot["A"]] + [SRAMMap.input_slot(i, self.w)
                                      for i in range(1, depth)]
        b_slots = [self.slot["B"]] + [SRAMMap.weight_slot(i, self.w)
                                      for i in range(1, depth)]
        for pre in range(min(depth - 1, k_tiles)):
            load_a(pre, a_slots[pre % depth])
            load_b(pre, b_slots[pre % depth])
        for step in range(k_tiles):
            cur = step % depth
            nxt = step + depth - 1
            if nxt < k_tiles:
                load_a(nxt, a_slots[nxt % depth])
                load_b(nxt, b_slots[nxt % depth])
            self._wait(ROT_A_BASE + cur)
            self._wait(ROT_B_BASE + cur)
            saved_a, saved_b = self.slot["A"], self.slot["B"]
            self.slot["A"], self.slot["B"] = a_slots[cur], b_slots[cur]
            self._gemm(dict(env, **{name: step, "__k__": step}), skip_wait=True)
            self.slot["A"], self.slot["B"] = saved_a, saved_b

    # -- walker ----------------------------------------------------------
    @staticmethod
    def _staging_block(node):
        """If this subtree is a whole-tile staging copy, return its block.

        The copy blocks sit INSIDE their `ax0, ax1` grid, so a naive walk
        iterates them 256 times and emits an instruction per ELEMENT. The
        tile move is one instruction, so the loops are recognised here and
        skipped rather than executed.
        """
        n = node
        while isinstance(n, tir.For):
            if not n.loop_var.name.startswith("ax"):
                return None
            n = n.body
        if isinstance(n, tir.SBlockRealize) and \
                n.block.name_hint.endswith("_shared"):
            return n              # the REALIZE: it carries the var bindings
        return None

    def visit(self, node, env):
        staged = self._staging_block(node)
        if staged is not None:
            self._tile_copy(staged, env)
            return
        if isinstance(node, tir.For):
            name = node.loop_var.name
            if name.startswith("k_") and self.kind == "gemm":
                self._gemm_k_loop(node, env)
                return
            for v in range(int(node.extent)):
                e = dict(env, **{name: v})
                if name.startswith("k_"):
                    e["__k__"] = v
                self.visit(node.body, e)
        elif isinstance(node, tir.SeqStmt):
            for s in node.seq:
                self.visit(s, env)
        elif isinstance(node, tir.SBlockRealize):
            # A block's iteration vars are bound HERE, not by the enclosing
            # loops: iter_values gives each block var as an expression of the
            # loop vars. Without binding them the block body's indices
            # reference names the environment has never seen.
            e = dict(env)
            for iv, val in zip(node.block.iter_vars, node.iter_values):
                e[iv.var.name] = _eval(val, env)
            self.visit(node.block, e)
        elif isinstance(node, tir.SBlock):
            nm = node.name_hint
            if nm.endswith("_shared"):
                self._tile_copy(node, env)
            elif "init" in nm:
                pass          # COMPUTE_GEMM with accumulate=False zeroes C
            else:
                self.visit(node.body, env)
        elif isinstance(node, tir.Evaluate):
            call = node.value
            if isinstance(call, tir_ir.Call):
                name = str(call.args[0])
                if "rtv_compute_gemm" in name:
                    self._gemm(env)
                elif "rtv_elemwise_add" in name:
                    self._elemwise(NPUActivations.ELEMWISE_ADD)
                elif "rtv_elemwise_mul" in name:
                    self._elemwise(NPUActivations.ELEMWISE_MUL)
                elif "rtv_reduce_sumsq" in name:
                    self._reduce(NPUActivations.REDUCE_SUMSQ)
                elif "rtv_reduce_max" in name:
                    self._reduce(NPUActivations.REDUCE_MAX, self.SCALAR_MAX)
                elif "rtv_reduce_sum" in name:
                    # Pass 2 accumulates the sum in a SECOND slot while the
                    # max from pass 1 is still live in the first.
                    self._reduce(NPUActivations.NONE, self.SCALAR_SUM)
                elif "rtv_rms_scale" in name:
                    self._tile_scalar(NPUActivations.RMS_SCALE, self.scale_num)
                elif "rtv_exp_sub" in name:
                    self._tile_scalar(NPUActivations.EXP_SUB, self.temperature,
                                      self.SCALAR_MAX)
                elif "rtv_scalar_div" in name:
                    self._tile_scalar(NPUActivations.SCALAR_DIV, 0,
                                      self.SCALAR_SUM)
                elif "rtv_lut" in name:
                    self._unary(NPUActivations.LUT)
                elif "rtv_silu_fp32" in name:
                    # FP32 SiLU: the true function, no table (see
                    # intrin.py's silu_fp32_impl for why this isn't LUT).
                    self._unary(NPUActivations.SILU)
                elif "rtv_relu_fp32" in name:
                    self._unary(NPUActivations.RELU)
                elif "rtv_transpose" in name:
                    self._unary(NPUActivations.TRANSPOSE)
        elif hasattr(node, "body"):
            self.visit(node.body, env)


# ---------------------------------------------------------------------------------------------
# Instruction-stream cache.
#
# Walking a scheduled PrimFunc tile by tile in Python is the largest remaining compile cost
# (profiled: ~1.3M _tile_copy calls for a 6-layer run). The SAME scheduled function is emitted
# over and over with different DRAM base addresses (per-head attention matmuls, per-layer
# projections), and the instruction stream is a pure function of (function, dtype, kind, the
# emit arguments) except for the DRAM addresses of LOAD_TILE/STORE_TILE. So: emit once with FAKE,
# distinct, far-apart base addresses per buffer, remember the bytes, and on a later call patch
# the real bases in. Every LOAD/STORE address in the template is fake_base[k] + offset, so which
# buffer it belongs to and its offset are unambiguous.
#
# Not cached (falls back to a normal emit): INDIRECT_ADDR loads (they reuse the high-address
# bits for the pointer) and anything with more buffers than fit in the fake address space.
# RTV_NO_STREAM_CACHE=1 disables it; test_stream_cache checks cached == uncached byte for byte.
# ---------------------------------------------------------------------------------------------
_STREAM_CACHE = {}          # key -> (primfunc, template bytes, [fake base per name]) | None
_FAKE_STRIDE = 1 << 32      # buffer k's fake base is (k + 1) << 32; a buffer's span is 4 GiB
_MAX_BUFFERS = 14
STREAM_CACHE_STATS = {"hit": 0, "miss": 0, "uncacheable": 0}


class _StreamSink:
    """Stands in for the compiler while building a template: Codegen only appends bytes."""
    def __init__(self):
        self.instruction_stream = bytearray()


def _patch_template(template, fake_bases, real_bases):
    """Rewrite LOAD_TILE/STORE_TILE DRAM addresses: fake_bases[k] + off -> real_bases[k] + off."""
    import numpy as np
    n = len(template) // 16
    w = np.frombuffer(template, dtype=">u8").reshape(n, 2).astype(np.uint64)
    hi, lo = w[:, 0], w[:, 1]
    opc = (hi >> np.uint64(60)) & np.uint64(0xF)
    mem = (opc == np.uint64(int(Opcode.LOAD_TILE))) | (opc == np.uint64(int(Opcode.STORE_TILE)))
    addr = ((hi >> np.uint64(24)) & np.uint64(0xFFFFFFFF)) | \
        (((lo >> np.uint64(36)) & np.uint64(0xF)) << np.uint64(32))
    new = addr.copy()
    for fb, rb in zip(fake_bases, real_bases):
        sel = mem & (addr >= np.uint64(fb)) & (addr < np.uint64(fb + _FAKE_STRIDE))
        new[sel] = addr[sel] - np.uint64(fb) + np.uint64(rb)
    if (new[mem] >> np.uint64(36)).any():
        raise ValueError("relocated DRAM address exceeds 36 bits")
    hi = (hi & ~(np.uint64(0xFFFFFFFF) << np.uint64(24))) | \
        ((new & np.uint64(0xFFFFFFFF)) << np.uint64(24))
    lo = (lo & ~(np.uint64(0xF) << np.uint64(36))) | (((new >> np.uint64(32)) & np.uint64(0xF)) << np.uint64(36))
    w[:, 0] = np.where(mem, hi, w[:, 0])
    w[:, 1] = np.where(mem, lo, w[:, 1])
    return w.astype(">u8").tobytes()


def _template_ok(template, fake_bases):
    """Every LOAD/STORE address must belong to exactly one fake buffer, and no indirect loads."""
    for off in range(0, len(template), 16):
        f = decode(int.from_bytes(template[off:off + 16], "big"))
        if f["opcode"] not in (Opcode.LOAD_TILE, Opcode.STORE_TILE):
            continue
        if f["activation"] == ActivationMode.INDIRECT_ADDR:
            return False
        a = f["dram_addr"] | (f["dram_hi"] << 32)
        if not any(fb <= a < fb + _FAKE_STRIDE for fb in fake_bases):
            return False
    return True


def emit(compiler, sch, dram, dtype=DType.INT8, kind="gemm", scale_num=0,
         lut_dram=None, temperature=0, reduce_accumulate=False, indirect=None):
    """Emit instructions for a scheduled PrimFunc into `compiler` (through the stream cache)."""
    import os
    # Rows that elementwise LOAD/EXEC/STORE move (tvm_backend._elemwise_rows sets compiler.elem_rows inside a span
    # where only row 0 is live, e.g. SwiGLU's activation in decode); None = the whole tile.
    rows = getattr(compiler, "elem_rows", None) if kind == "elemwise" else None
    names = sorted(dram)
    if indirect or os.environ.get("RTV_NO_STREAM_CACHE") or len(names) + 1 > _MAX_BUFFERS \
            or not hasattr(compiler, "instruction_stream"):
        return _emit_uncached(compiler, sch, dram, dtype, kind, scale_num, lut_dram, temperature,
                              reduce_accumulate, indirect, rows=rows)
    func = sch.mod["main"]
    key = (tvm_ffi.structural_hash(func), tuple(str(getattr(p, "name", p)) for p in func.params),
           tuple(names), int(dtype), kind, scale_num, temperature, bool(reduce_accumulate),
           lut_dram is not None, rows)
    ent = _STREAM_CACHE.get(key, False)
    if ent is not False and ent is not None and not tvm_ffi.structural_equal(ent[0], func):
        ent = None                   # hash collision: do not trust, do not cache
        STREAM_CACHE_STATS["uncacheable"] += 1
        return _emit_uncached(compiler, sch, dram, dtype, kind, scale_num, lut_dram, temperature,
                              reduce_accumulate, indirect, rows=rows)
    keys = names + (["__lut__"] if lut_dram is not None else [])
    real = [dram[n] for n in names] + ([lut_dram] if lut_dram is not None else [])
    if ent is None:
        STREAM_CACHE_STATS["uncacheable"] += 1
        return _emit_uncached(compiler, sch, dram, dtype, kind, scale_num, lut_dram, temperature,
                              reduce_accumulate, indirect, rows=rows)
    if ent is False:
        fake = [(i + 1) * _FAKE_STRIDE for i in range(len(keys))]
        sink = _StreamSink()
        fdram = {n: fake[i] for i, n in enumerate(names)}
        _emit_uncached(sink, sch, fdram, dtype, kind, scale_num,
                       fake[-1] if lut_dram is not None else None, temperature,
                       reduce_accumulate, None, rows=rows)
        template = bytes(sink.instruction_stream)
        if not _template_ok(template, fake):
            _STREAM_CACHE[key] = None
            STREAM_CACHE_STATS["uncacheable"] += 1
            return _emit_uncached(compiler, sch, dram, dtype, kind, scale_num, lut_dram,
                                  temperature, reduce_accumulate, indirect, rows=rows)
        ent = (func, template, fake)
        _STREAM_CACHE[key] = ent
        STREAM_CACHE_STATS["miss"] += 1
    else:
        STREAM_CACHE_STATS["hit"] += 1
    compiler.instruction_stream.extend(_patch_template(ent[1], ent[2], real))
    return compiler.instruction_stream


def _emit_uncached(compiler, sch, dram, dtype=DType.INT8, kind="gemm", scale_num=0,
                   lut_dram=None, temperature=0, reduce_accumulate=False, indirect=None, rows=None):
    cg = Codegen(compiler, dram, dtype, kind)
    if rows:
        cg.dim_m = rows
    cg.scale_num = scale_num
    cg.lut_dram = lut_dram
    cg.temperature = temperature
    cg.indirect = dict(indirect or {})
    if reduce_accumulate:
        # The first REDUCE_SUMSQ ADDS onto the scalar already in SRAM instead of
        # overwriting it (used to fold RMSNorm's epsilon into the sum of squares).
        cg._reduce_count[ActivationMode.REDUCE_SUMSQ] = 1
    cg.visit(sch.mod["main"].body, {})
    return compiler.instruction_stream

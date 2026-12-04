#!/usr/bin/env python3
"""
FlagTree Hexagon Standalone `@triton.jit` Python AST -> TTIR MLIR -> Hexagon .so Frontend.

Allows writing standard FlagGems-style `@triton.jit` kernels in pure Python and
lowering them directly through:
  Python AST -> Real FlagTree Triton MLIR (tt.func, tt.load, tt.store, tt.reduce, tt.dot, arith.*, math.*)
             -> flagtree-hexagon-opt (--triton-to-hexagon-commonir --hexagon-bundle-vtcm-handoff --commonir-to-hexagon-c)
             -> hexagon-clang++ (Layer-2 pure ISA, ZERO QuRT/HAP!)
             -> Audited Hexagon .so
"""

from __future__ import annotations
import ast
import inspect
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from compiler import AuditResult, compile_mlir_to_hexagon_so


class _ConstExpr:
    pass


class tl:
    """Minimal Triton language namespace for standalone @triton.jit authoring."""
    constexpr = _ConstExpr
    float32 = "f32"
    float16 = "f16"
    int32 = "i32"

    @staticmethod
    def program_id(axis: int): ...
    @staticmethod
    def arange(start: int, end: int): ...
    @staticmethod
    def load(ptr, mask=None, other=0.0): ...
    @staticmethod
    def store(ptr, val, mask=None): ...
    @staticmethod
    def exp(x): ...
    @staticmethod
    def rsqrt(x): ...
    @staticmethod
    def sqrt(x): ...
    @staticmethod
    def tanh(x): ...
    @staticmethod
    def abs(x): ...
    @staticmethod
    def maximum(a, b): ...
    @staticmethod
    def minimum(a, b): ...
    @staticmethod
    def sum(x, axis: int = 0): ...
    @staticmethod
    def max(x, axis: int = 0): ...
    @staticmethod
    def dot(a, b): ...


class _TTIREmitter:
    def __init__(self, fn_name: str, arg_specs: List[Tuple[str, str]], constexprs: Dict[str, Any]):
        self.fn_name = fn_name
        self.arg_specs = arg_specs
        self.constexprs = dict(constexprs)
        self.lines: List[str] = []
        self.env: Dict[str, Tuple[str, str]] = {}  # name -> (ssa, mlir_type)
        self.tid = 0
        self.block_n = int(constexprs.get("BLOCK_SIZE", 4096))

    def fresh(self, pfx: str = "v") -> str:
        s = f"%{pfx}{self.tid}"
        self.tid += 1
        return s

    def emit(self, line: str):
        self.lines.append("    " + line)

    def _is_tensor(self, ty: str) -> bool:
        return ty.startswith("tensor<")

    def _elem_type(self, ty: str) -> str:
        if ty.startswith("tensor<"):
            inner = ty[len("tensor<"):-1]
            return inner.split("x")[-1]
        return ty

    def _broadcast_pair(self, a: Tuple[str, str], b: Tuple[str, str]) -> Tuple[str, str, str]:
        sa, ta = a
        sb, tb = b
        if ta == tb:
            return sa, sb, ta
        if self._is_tensor(ta) and not self._is_tensor(tb):
            sp = self.fresh("sp")
            self.emit(f"{sp} = tt.splat {sb} : {tb} -> {ta}")
            return sa, sp, ta
        if not self._is_tensor(ta) and self._is_tensor(tb):
            sp = self.fresh("sp")
            self.emit(f"{sp} = tt.splat {sa} : {ta} -> {tb}")
            return sp, sb, tb
        return sa, sb, ta

    def eval_expr(self, node: ast.AST) -> Tuple[str, str]:
        if isinstance(node, ast.Name):
            if node.id in self.constexprs:
                val = self.constexprs[node.id]
                if isinstance(val, int):
                    r = self.fresh("c")
                    self.emit(f"{r} = arith.constant {val} : i32")
                    return r, "i32"
                r = self.fresh("c")
                self.emit(f"{r} = arith.constant {float(val):.9g} : f32")
                return r, "f32"
            return self.env[node.id]

        if isinstance(node, ast.Constant):
            if isinstance(node.value, int):
                r = self.fresh("c")
                self.emit(f"{r} = arith.constant {node.value} : i32")
                return r, "i32"
            if isinstance(node.value, float):
                r = self.fresh("c")
                fv = repr(float(node.value))
                if "." not in fv and "e" not in fv and "E" not in fv:
                    fv += ".0"
                self.emit(f"{r} = arith.constant {fv} : f32")
                return r, "f32"
            raise ValueError(f"Unsupported constant: {node.value}")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            s, t = self.eval_expr(node.operand)
            r = self.fresh("neg")
            self.emit(f"{r} = arith.negf {s} : {t}")
            return r, t

        if isinstance(node, ast.BinOp):
            lhs = self.eval_expr(node.left)
            rhs = self.eval_expr(node.right)
            # Pointer addition: ptr + offset
            if lhs[1].startswith("!tt.ptr<"):
                p_ssa, p_ty = lhs
                o_ssa, o_ty = rhs
                if self._is_tensor(o_ty):
                    t_ptr = f"tensor<{self.block_n}x{p_ty}>"
                    sp = self.fresh("psp")
                    self.emit(f"{sp} = tt.splat {p_ssa} : {p_ty} -> {t_ptr}")
                    r = self.fresh("ptr")
                    self.emit(f"{r} = tt.addptr {sp}, {o_ssa} : {t_ptr}, {o_ty}")
                    return r, t_ptr
                r = self.fresh("ptr")
                self.emit(f"{r} = tt.addptr {p_ssa}, {o_ssa} : {p_ty}, {o_ty}")
                return r, p_ty

            sa, sb, ty = self._broadcast_pair(lhs, rhs)
            is_int = self._elem_type(ty) in ("i32", "i64")
            r = self.fresh("op")
            if isinstance(node.op, ast.Add):
                op = "arith.addi" if is_int else "arith.addf"
            elif isinstance(node.op, ast.Sub):
                op = "arith.subi" if is_int else "arith.subf"
            elif isinstance(node.op, ast.Mult):
                op = "arith.muli" if is_int else "arith.mulf"
            elif isinstance(node.op, ast.Div):
                op = "arith.divf"
            else:
                raise ValueError(f"Unsupported BinOp: {type(node.op)}")
            self.emit(f"{r} = {op} {sa}, {sb} : {ty}")
            return r, ty

        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "tl":
                name = fn.attr
                if name == "program_id":
                    axis = ast.literal_eval(node.args[0]) if node.args else 0
                    ax_s = ["x", "y", "z"][axis]
                    r = self.fresh("pid")
                    self.emit(f"{r} = tt.get_program_id {ax_s} : i32")
                    return r, "i32"
                if name == "arange":
                    s0 = ast.literal_eval(node.args[0])
                    s1 = self.constexprs[node.args[1].id] if isinstance(node.args[1], ast.Name) else ast.literal_eval(node.args[1])
                    n = int(s1) - int(s0)
                    self.block_n = n
                    r = self.fresh("rng")
                    self.emit(f"{r} = tt.make_range {{end = {s1} : i32, start = {s0} : i32}} : tensor<{n}xi32>")
                    return r, f"tensor<{n}xi32>"
                if name == "load":
                    ps, pt = self.eval_expr(node.args[0])
                    elem = pt.split("!tt.ptr<")[1].rstrip(">")
                    r = self.fresh("ld")
                    self.emit(f"{r} = tt.load {ps} : {pt}")
                    res_ty = f"tensor<{self.block_n}x{elem}>" if self._is_tensor(pt) else elem
                    return r, res_ty
                if name == "store":
                    ps, pt = self.eval_expr(node.args[0])
                    vs, vt = self.eval_expr(node.args[1])
                    self.emit(f"tt.store {ps}, {vs} : {pt}")
                    return "", ""
                if name in ("exp", "rsqrt", "sqrt", "tanh", "abs"):
                    xs, xt = self.eval_expr(node.args[0])
                    mop = {"exp": "math.exp", "rsqrt": "math.rsqrt", "sqrt": "math.sqrt",
                           "tanh": "math.tanh", "abs": "math.absf"}[name]
                    r = self.fresh(name)
                    self.emit(f"{r} = {mop} {xs} : {xt}")
                    return r, xt
                if name in ("maximum", "minimum"):
                    a = self.eval_expr(node.args[0])
                    b = self.eval_expr(node.args[1])
                    sa, sb, ty = self._broadcast_pair(a, b)
                    op = "arith.maximumf" if name == "maximum" else "arith.minimumf"
                    r = self.fresh(name[:3])
                    self.emit(f"{r} = {op} {sa}, {sb} : {ty}")
                    return r, ty
                if name in ("sum", "max"):
                    xs, xt = self.eval_expr(node.args[0])
                    comb = "arith.addf" if name == "sum" else "arith.maximumf"
                    r = self.fresh("red")
                    self.emit(f'{r} = "tt.reduce"({xs}) <{{axis = 0 : i32}}> ({{')
                    self.emit("^bb0(%_u: f32, %_v: f32):")
                    self.emit(f"  %_r = {comb} %_u, %_v : f32")
                    self.emit("  tt.reduce.return %_r : f32")
                    self.emit(f"}}) : ({xt}) -> f32")
                    return r, "f32"
        raise ValueError(f"Unsupported AST node: {ast.dump(node)}")

    def emit_func(self, fn_ast: ast.FunctionDef) -> str:
        sig_parts = []
        for idx, (aname, aty) in enumerate(self.arg_specs):
            ssa = f"%arg{idx}"
            self.env[aname] = (ssa, aty)
            sig_parts.append(f"{ssa}: {aty}")
        for stmt in fn_ast.body:
            if isinstance(stmt, ast.Assign):
                val = self.eval_expr(stmt.value)
                assert isinstance(stmt.targets[0], ast.Name)
                self.env[stmt.targets[0].id] = val
            elif isinstance(stmt, ast.Expr):
                self.eval_expr(stmt.value)
        header = f"module {{\n  tt.func public @{self.fn_name}({', '.join(sig_parts)}) {{\n"
        body = "\n".join(self.lines) + "\n    tt.return\n  }\n}\n"
        return header + body


class HexagonTritonKernel:
    def __init__(self, fn):
        self.fn = fn
        self.name = fn.__name__

    def compile(
        self,
        signature: Dict[str, str],
        constexprs: Dict[str, Any],
        out_dir: str | Path,
        target: str = "v73-noieee",
        async_hmx: bool = True,
    ) -> Tuple[Path, AuditResult]:
        src = textwrap.dedent(inspect.getsource(self.fn))
        tree = ast.parse(src)
        fn_ast = next(n for n in tree.body if isinstance(n, ast.FunctionDef))

        arg_specs = []
        for a in fn_ast.args.args:
            if a.arg in constexprs:
                continue
            arg_specs.append((a.arg, signature[a.arg]))

        emitter = _TTIREmitter(self.name, arg_specs, constexprs)
        mlir_text = emitter.emit_func(fn_ast)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mlir_path = out_dir / f"{self.name}.mlir"
        mlir_path.write_text(mlir_text)

        audit = compile_mlir_to_hexagon_so(
            mlir_path, out_dir, name=self.name, target=target, async_hmx=async_hmx
        )
        return mlir_path, audit


def jit(fn):
    return HexagonTritonKernel(fn)

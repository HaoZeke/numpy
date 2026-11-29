import time

import numpy as np
import pytest

from numpy.f2py import crackfortran

from . import util

_NAMES = ("index", "len", "size", "int", "type")
_EXT = (
    ("ext_ls", "len", "scale", "len", "scale"),
    ("ext_sl", "len", "scale", "scale", "len"),
    ("ext_if", "index", "foo", "index", "foo"),
    ("ext_fi", "index", "foo", "foo", "index"),
)

def _sub(name, pad="", tail=""):
    return (
        f"{pad}subroutine {name}(n){tail}\n{pad}  integer, intent(inout) :: n\n"
        f"{pad}  n = n + 1\n{pad}end subroutine\n")
def _build(code, module_name):
    return util.build_code(code, suffix=".f90", module_name=module_name)
_CODE = "".join(
    f"integer function cb_{n}({n}, n)\n integer :: n\n external {n}\n"
    f" interface\n  integer function {n}(n)\n   integer :: n\n  end function\n"
    f" end interface\n cb_{n} = {n}(n)\nend function\n" for n in _NAMES)
_CODE += "".join(
    f"function {tag}({a}, {b})\n external {e1}, {e2}\n"
    f" {tag} = {a}(1)+{b}(2.0)\nend function\n" for tag, a, b, e1, e2 in _EXT)
_CODE += (
    "function pure_scale(scale, x)\n external scale\n pure_scale = scale(x)\n"
    "end function\n" + "".join(_sub(n) for n in ("bar", "int", "type"))
    + "integer function clen(len)\n integer :: len\n character(len=len) :: s\n"
    " s = 'xy'\n clen = len\nend function\ninteger function alen()\n"
    " alen = len('abcd')\nend function\nmodule m\ncontains\n" + _sub("min", "  ")
    + "".join(f"  integer function {n}(k)\n    integer, intent(in) :: k\n"
              f"    {n} = k + 1\n  end function\n" for n in ("size", "int"))
    + "end module\n")
_FUNCS = "".join(
    f"{head}\n {decl}, intent(in) :: a(:)\n {body}\nend function\n"
    for head, decl, body in (
        ("real function int(a)", "real", "int = a(1) + 1.5"),
        ("integer function size(a)", "integer", "size = a(1) + 2"),
        ("integer function rank(a)", "integer", "rank = a(1) + 3"),
        ("integer function foo(a)", "integer", "foo = a(1)"),
        ("integer function len(a) result(r)", "integer", "r = a(1) + 4")))
_BINDC = (_sub("bar") + _sub("int", tail=" bind(c)")
          + _sub("float", tail=" bind(c)")
          + _sub("type", tail=' bind(c, name="TypeSym")'))
def _functions(node):
    if isinstance(node, list):
        return [b for item in node for b in _functions(item)]
    if not isinstance(node, dict):
        return []
    here = [node] if node.get("block") == "function" else []
    return here + _functions(node.get("body") or [])
@pytest.mark.slow
class TestReservedRoutine(util.F2PyTest):
    def _main(self):
        return _build(_CODE, "reserved_routine_main")
    @pytest.mark.parametrize("name", _NAMES)
    def test_r1_interface_callback(self, name):
        assert getattr(self._main(), f"cb_{name}")(lambda n: n + 1, 4) == 5
    @pytest.mark.parametrize("name", [row[0] for row in _EXT])
    def test_r2_external_order(self, name):
        assert getattr(self._main(), name)(lambda n: 11, lambda x: 2.5) == 13.5
    def test_r3_callback_value(self):
        assert self._main().pure_scale(lambda x: float(x) + 1.5, 2.0) == 3.5
    def test_r4_top_level(self):
        mod, arr = self._main(), np.array(4, np.int32)
        for entry in (mod.bar, mod.int_bn, mod.type_bn):
            entry(arr)
        assert int(arr) == 7
    def test_r5_bindc(self):
        mod, arr = _build(_BINDC, "reserved_bindc"), np.array(4, np.int32)
        mod.bar(arr)
        assert int(arr) == 5
        for name in ("int", "float", "type"):
            assert not hasattr(mod, name) and not hasattr(mod, f"{name}_bn")
    def test_r6_length_and_module(self):
        mod, arr = self._main(), np.array(4, np.int32)
        assert mod.clen(4) == mod.alen() == 4
        mod.m.min_bn(arr)
        assert int(arr) == 5 and mod.m.size_bn(4) == mod.m.int_bn(4) == 5
    def test_function_result(self):
        mod, arr = _build(_FUNCS, "reserved_func_ret"), np.array([4], np.int32)
        assert mod.int_bn(np.array([2.0], np.float32)) == pytest.approx(3.5)
        got = (mod.size_bn(arr), mod.rank_bn(arr), mod.foo(arr), mod.len_bn(arr))
        assert got == (6, 7, 4, 8)
def test_operator_names(tmp_path):
    pairs = (("+", "operator(+)"), ("-", "operator(-)"),
             (".item.", "operator(.item.)"), (" .x. ", "operator(.x. )"))
    text = "module m\n" + "".join(
        " interface operator(%s)\n  module procedure op%d\n end interface\n" % (src, i)
        for i, (src, _name) in enumerate(pairs)) + "end module\n"
    path = tmp_path / "ops.f90"
    path.write_text(text)
    mod = crackfortran.crackfortran([str(path)])
    got = [(b["name"], b.get("args")) for b in mod[0]["body"]
           if b.get("block") == "interface"]
    assert got == [(name, []) for _src, name in pairs]
def test_long_external_expr(tmp_path):
    expr = "scale(a+b+c+d+e+f+g+h+i+j+k+l+m+n*2)"
    marked = crackfortran.markouterparen(expr)
    assert "(?P<args>[\\w\\s,]*)" in crackfortran.nameargspattern.pattern
    started = time.perf_counter()
    assert crackfortran.nameargspattern.match(marked) is None
    assert time.perf_counter() - started < 1.0
    (tmp_path / "long_call.f90").write_text(
        "function run(scale)\n external scale\n run = %s\nend function\n" % expr)
    crackfortran.reset_global_f2py_vars()
    try:
        mod = crackfortran.crackfortran([str(tmp_path / "long_call.f90")])
    finally:
        crackfortran.reset_global_f2py_vars()
    scale = next(b for b in _functions(mod) if b.get("name") == "scale")
    assert scale.get("result") in (None, "") and scale["vars"]["scale"]["typespec"] == "real"
    assert any(b.get("name") == "run__user__routines" for b in mod)

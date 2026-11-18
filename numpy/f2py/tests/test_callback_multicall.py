import re

import pytest

from numpy.f2py import crackfortran

from . import util

# Return type and argument order for every callback in this module.
_ABI = {
    "take_two": (("f", "int", ("x",)), ("g", "int", ("x",))),
    "subscr": (("f", "int", ("e_a_1_e",)),),
    "nest": (("f", "int", ("e_g_x_e",)), ("g", "int", ("x",))),
    "both": (("f", "int", ("e_a_1_e",)), ("g", "int", ("e_a_2_e",))),
    "none": (("f", "int", ("e_a_1_e",)),),
    "nrb": (("f", "float", ("e_n_x_e",)), ("n", "float", ("x",))),
    "two": (
        ("f", "int", ("e_g_x_e", "e_h_x_e")),
        ("g", "int", ("x",)),
        ("h", "int", ("x",)),
    ),
    "deep": (
        ("f", "int", ("e_g_x_1__e", "e_x_2_e")),
        ("g", "int", ("e_x_1_e",)),
    ),
    "csize": (("f", "int", ("size_a_",)),),
    "celem": (("f", "float", ("abs_a_1__",)),),
    "clen": (("f", "int", ("e_len__abcd__e",)),),
    "cplus": (("f", "int", ("e_a_1__1_e",)),),
    "cmax": (("f", "int", ("max_x_1_",)),),
    "cabs": (("f", "int", ("abs_x_",)),),
}


def _callback_abi(doc):
    note = doc.split("Call-back functions::", 1)[1]
    found = re.findall(
        r"def\s+(\w+)\(([^)]*)\).*?Return objects:\s*\n\s*\w+\s*:\s*(\w+)",
        note,
        re.S,
    )
    return tuple(
        (name, ret, tuple(arg.strip() for arg in args.split(",") if arg.strip()))
        for name, args, ret in found
    )


class TestCallbackMultiCall(util.F2PyTest):
    suffix = ".f90"
    code = """
subroutine take_two(f, g, x, y)
  integer :: f, g, x, y
  external f, g
  !f2py intent(out) y
  y = f(x) + g(x)
end subroutine take_two

subroutine subscr(f, a, y)
  integer :: f, a(2), y
  external f
  !f2py intent(out) y
  y = f(a(1))
end subroutine subscr

subroutine nest(f, g, x, y)
  integer :: f, g, x, y
  external f, g
  !f2py intent(out) y
  y = f(g(x))
end subroutine nest

subroutine both(f, g, a, y)
  integer :: f, g, a(2), y
  external f, g
  !f2py intent(out) y
  y = f(a(1)) + g(a(2))
end subroutine both

subroutine none(f, a, y)
  implicit none
  integer :: f, a(2), y
  external f
  !f2py intent(out) y
  y = f(a(1))
end subroutine none

subroutine nrb(f, n, x, y)
  real, external :: f, n
  real :: x, y
  !f2py intent(out) y
  y = f(n(x))
end subroutine nrb

subroutine two(f, g, h, x, y)
  integer, external :: f, g, h
  integer :: x, y
  !f2py intent(out) y
  y = f(g(x), h(x))
end subroutine two

subroutine deep(f, g, x, y)
  integer, external :: f, g
  integer :: x(2), y
  !f2py intent(out) y
  y = f(g(x(1)), x(2))
end subroutine deep

subroutine csize(f, a, y)
  implicit none
  integer, external :: f
  integer :: a(2), y
  !f2py intent(out) y
  y = f(size(a))
end subroutine csize

subroutine celem(f, a, y)
  implicit none
  real, external :: f
  real :: a(2), y
  !f2py intent(out) y
  y = f(abs(a(1)))
end subroutine celem

subroutine clen(f, y)
  implicit none
  integer, external :: f
  integer :: y
  !f2py intent(out) y
  y = f(len('abcd'))
end subroutine clen

subroutine cplus(f, a, y)
  implicit none
  integer, external :: f
  integer :: a(2), y
  !f2py intent(out) y
  y = f(a(1)+1)
end subroutine cplus

subroutine cmax(f, x, y)
  implicit none
  integer, external :: f
  integer :: x, y
  !f2py intent(out) y
  y = f(max(x,1))
end subroutine cmax

subroutine cabs(f, x, y)
  implicit none
  integer, external :: f
  integer :: x, y
  !f2py intent(out) y
  y = f(abs(x))
end subroutine cabs
"""

    def test_callback_abi(self):
        for name, abi in _ABI.items():
            assert _callback_abi(getattr(self.module, name).__doc__) == abi

    @pytest.mark.parametrize(
        "name,args,expected",
        [
            ("take_two", (lambda x: x + 1, lambda x: x + 2, 3), 9),
            ("subscr", (lambda z: int(z) + 1, [4, 5]), 5),
            ("nest", (lambda z: int(z) + 1, lambda z: int(z) * 2, 3), 7),
            ("both", (lambda z: int(z) + 1, lambda z: int(z) + 2, [4, 5]), 12),
            ("none", (lambda z: int(z) + 1, [4, 5]), 5),
            ("nrb", (lambda t: t + 1, lambda x: x + 2, 3.0), 6.0),
            ("two", (lambda a, b: a + b, lambda x: x + 2, lambda x: x + 3, 3), 11),
            ("deep", (lambda a, b: a + b, lambda z: int(z) + 1, [4, 3]), 8),
            pytest.param(
                "celem", (lambda z: z + 1, [-2.0, 8.0]), 3.0, id="abs_element"),
            pytest.param(
                "cmax", (lambda z: int(z) + 1, 0), 2, id="max_two"),
        ],
    )
    def test_call(self, name, args, expected):
        assert getattr(self.module, name)(*args) == expected

    @pytest.mark.parametrize(
        "name,args",
        [
            pytest.param(
                "csize", (lambda z: int(z) + 1, [4, 5]), id="size_actual"),
            pytest.param(
                "clen", (lambda z: int(z) + 1,), id="len_literal"),
            pytest.param(
                "cplus", (lambda z: int(z) + 1, [4, 5]), id="plus_element"),
            pytest.param(
                "cabs", (lambda z: int(z) + 1, -3), id="abs_scalar"),
        ],
    )
    def test_call_runs(self, name, args):
        getattr(self.module, name)(*args)


def test_paren_matcher_omits_lhs_result(tmp_path):
    line = "y = f(g(x(1)), x(2)) + h(a(1))"
    assert crackfortran._find_call_args(line, "f")[1] == "g(x(1)), x(2)"
    assert crackfortran._find_call_args(line, "g")[1] == "x(1)"
    assert crackfortran._find_call_args(line, "h")[1] == "a(1)"
    path = tmp_path / "cb.f90"
    path.write_text(TestCallbackMultiCall.code)
    verbose = crackfortran.verbose
    crackfortran.verbose = 0
    try:
        post = crackfortran.crackfortran([str(path)])
    finally:
        crackfortran.verbose = verbose

    def walk(blocks):
        if isinstance(blocks, list):
            for block in blocks:
                yield from walk(block)
            return
        if isinstance(blocks, dict) and blocks.get("block") == "function":
            yield blocks
        for child in (blocks.get("body") if isinstance(blocks, dict) else []) or []:
            yield from walk(child)

    for block in walk(post):
        assert block.get("result") in (None, block.get("name"))
        iface = block.get("saved_interface") or ""
        assert "result (" not in iface
        assert "result(" not in iface


class TestEarlierCallback(util.F2PyTest):
    suffix = ".f90"
    code = """
subroutine ah(f, x, y)
  external f
  real :: x, y
  !f2py intent(out) y
  y = f(x)
end subroutine ah

subroutine second(g, a, y)
  implicit integer (a-z)
  external g
  dimension a(2)
  !f2py intent(out) y
  y = g(a(1))
end subroutine second
"""

    def test_ah(self):
        assert self.module.ah(lambda x: float(x) * 2.5, 2.0) == 5.0

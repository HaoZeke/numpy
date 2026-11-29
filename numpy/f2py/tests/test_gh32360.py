import pytest
from numpy.f2py import crackfortran, f2py2e, rules
from . import util
def _side(name, fn, inc):
    return (f"      MODULE {name}\n      IMPLICIT NONE\n      CONTAINS\n\n    "
            f"  PURE REAL FUNCTION {fn}(INVAR)\n            REAL, INTENT(IN) :"
            f": INVAR\n            {fn} = INVAR + {inc}\n      ENDFUNCTION "
            f"{fn}\n\n      ENDMODULE {name}\n")
def _row(spec, ff=(), err=None):
    body, rout = (spec.split("@@") + [""])[:2]
    pairs = [it.partition(":") for it in rout.split(",") if it]
    rs = [("demo." + n, a.split()) for n, _, a in pairs]
    us = ["use "+n.replace(".", ", only : ", 1) for n,_,_ in pairs if "." in n]
    text = "".join("      " + ln + "\n" for ln in body.split("|"))
    return ([("t.f", text)], rs, us, list(ff), err)
def _mod(name, head, tail="function f(a)|end|subroutine s(b)", rs=None):
    rs = rs or f"{name}.f:a,{name}.s:b"
    return _row(f"module {name}|{head}|contains|{tail}|end|end module@@{rs}")
MAIN = ("      PROGRAM MAIN\n      USE SIDE_A_MOD\n      USE SIDE_B_MOD\n"
        "      IMPLICIT NONE\n      INTEGER I\n      I=0\n\n\n"
        "      PRINT *, ADDONE(1.0)\n\n      PRINT *, ADDTWO(2.0)\n\n"
       "      CALL ADDTHREE(3,I)\n      PRINT *, I\n\n      ENDPROGRAM MAIN\n")
SUB_C = ("      SUBROUTINE ADDTHREE(INVAR,OUTVAR)\n      INTEGER, INTENT(IN) "
         ":: INVAR\n      INTEGER, INTENT(OUT) :: OUTVAR\n\n      OUTVAR = "
         "INVAR + 3\n      ENDSUBROUTINE ADDTHREE\n")
SIZE_BN = ("      module size_bn\n      contains\n      integer function "
           "f(a)\n      integer, intent(in) :: a\n      f = a + 1\n      end\n"
           "      subroutine s(a)\n      integer, intent(inout) :: a\n      a "
           "= a + 2\n      end\n      end module\n")
_HE = "extern void F_FUNC(hello,HELLO)(int*);"
_AF = "extern void F_FUNC(after,AFTER)(int*);"
_SS = "extern void F_FUNC(s,S)(int*);"
_FOO = "extern void F_FUNC(foo,FOO)(int*);"
_ADD3 = "extern void F_FUNC(ADDTHREE,ADDTHREE)(int*,int*);"
_EXT = "extern void F_FUNC(ext,EXT)(int*);"
_CB = "extern void F_FUNC(s,S)(cb_foo_in_s__user__routines_typedef);"
_IA = "integer interface|interface = foo(1)|interface(1) = 2|interface%x = 1|"
_PROG = "TypeError: All blocks must be python module blocks but got 'program'"
CASES = [([("main.f", MAIN), ("sub_c.f", SUB_C),
    ("mod_a.f", _side("SIDE_A_MOD", "ADDONE", 1)),
    ("mod_b.f", _side("SIDE_B_MOD", "ADDTWO", 2))], [
    ("demo.ADDTHREE",["INVAR","OUTVAR"]),("demo.SIDE_A_MOD.ADDONE",["INVAR"]),
    ("demo.SIDE_B_MOD.ADDTWO",["INVAR"])], [
    "use SIDE_A_MOD, only : ADDONE", "use SIDE_B_MOD, only : ADDTWO"],
    [_ADD3], None), ([("size_bn.f", SIZE_BN)], [
    ("demo.size_bn.f", ["a"]), ("demo.size_bn.s", ["a"])],
    ["use size_bn, only : f", "use size_bn, only : s"], [], None),
    _row("MODULE SUBROUTINE hello(a)|integer a|end|subroutine after(b)|"
        "integer b|end@@hello:a,after:b", (_HE, _AF)),
    _row("MODULE FUNCTION f(a)|integer a|f = a|end|subroutine after(b)|"
        "integer b|end@@f:a,after:b", (_AF,)),
    _row("integer module function g(a)|integer a|g = a|end|"
        "subroutine after(b)|integer b|end@@g:a,after:b", (_AF,)),
    _row("MODULE = 1|subroutine s(a)|integer a|end|subroutine foo(b)|"
        "module = 1|integer b|end@@s:a,foo:b", (_SS, _FOO)),
    _row("modulex = 1|subroutine s(a)|integer a|end@@s:a", (_SS,)),
    _row("interface g|module procedure s, t|end interface|subroutine s|end|"
        "subroutine t|end", err=_PROG),
    _mod("m_x", "interface|subroutine ext(x)|end|end interface"),
    _mod("m_ai", "abstract interface|subroutine body(x)|end|end interface"),
    _mod("m_y", "type t|integer x|end type"),
    _mod("m_op", "interface operator(+)|module procedure add|end interface",
        "function add(a,b)", "m_op.add:a b"),
    _mod("m_as", "interface assignment(=)|module procedure set|end interface",
        "subroutine set(a,b)", "m_as.set:a b"),
    _mod("m_cl", "type :: t|integer :: x|end type"),
    _mod("m_bd", "type, bind(c) :: t|integer x|end type"),
    _mod("m_et", "type t|integer x|endtype"),
    _row("subroutine ext(x)|integer x|end|program p|end|module m_ap|contains|"
        "subroutine s(b)|integer b|end|end module@@ext:x,m_ap.s:b", (_EXT,)),
    _row("module m_t1|contains|function f(a)|end|end module|module m_t2|"
        "contains|subroutine s(b)|end|end module@@m_t1.f:a,m_t2.s:b"),
    _mod("m_i2", "interface|subroutine e1(x)|end|end interface|interface|"
        "subroutine e2(y)|end|end interface"),
    *[_row(f"module m_{a}|contains|subroutine s|{b}|end|subroutine t|end|"
           f"end module@@m_{a}.s:,m_{a}.t:") for a, b in
          [("ts", "TYPE *, I"), ("tg", "TYPE*, I"), ("tl", "TYPE 100, I"),
 ("iv","TYPE IVAR, I"),("st","select type (x)|type is (integer)|end select"),
 ("ci","type, i"),("ab","TYPE, A, B"),("bc","type ::")]],
    _row("interface subroutine ext(x)|integer x|end@@ext:x", (_EXT,)),
    _row("type function f(a)|integer a|end@@f:a"),
    _row("abstract interface subroutine body(x)|integer x|end@@body:x",
        ("extern void F_FUNC(body,BODY)(int*);",)),
    _row("subroutine s(foo)|external foo|integer type|type = foo(1)|"
        "end@@s:foo", (_CB,)),
    _row("subroutine s(foo)|external foo|" + _IA + "end@@s:foo", (_CB,)),
    _row("module m|contains|subroutine s(foo)|external foo|" + _IA
        + "end|subroutine t(a)|integer a|end|end module@@m.s:foo,m.t:a"),
    _row("module m|type t|endtype = 1|contains|subroutine s|end|end module@@"),
    _row("subroutine s|contains|interface|subroutine e(x)|end|end interface"
        "@@s:", ("extern void F_FUNC(s,S)(void);",)),
    _mod("m","","subroutine s(a)|integer a, i|interface: do i = 1, a|"
        "end do interface|end|subroutine t(b)|integer b","m.s:a,m.t:b"),
    _mod("m","type foo|endtypefoo","subroutine s|end|subroutine t","m.s,m.t"),
    *[_row("module m|contains|subroutine s(foo)|external foo|"
        "integer interface|" + b
        + "|end|subroutine t(a)|integer a|end|end module@@m.s:foo,m.t:a")
      for b in ("interface .eq. foo(1)", "interface / foo(1)")],
    *[_row("module m|contains|subroutine s(a)|integer a, interface|" + b
        + "|end|subroutine t|end|end module@@m.s:a,m.t:")
      for b in ("interface,", "interface + 1", "interface foo = 1")],
    *[_mod("m","type foo|"+e,"subroutine s|end|subroutine t","m.s,m.t")
      for e in ("endtype if","endtype do","endtypedo","endtype enum",
        "endtype select")],
    _mod("m_eq","interface operator(.eq.)|module procedure cmp|end interface",
        "function cmp(a,b)","m_eq.cmp:a b"),
    _mod("m_sl","interface operator(//)|module procedure cat|end interface",
        "function cat(a,b)","m_sl.cat:a b"),
    _row("module m|type t|endtype(1) = 2|contains|subroutine s|end|"
        "end module@@"),
    *[_mod("m", h, "subroutine s|end|subroutine u", "m.s,m.u") for h in (
        "type t(*)", "type, :: t")],
    *[_mod("m", h + "|end type", "subroutine s|end|subroutine v", "m.s,m.v")
      for h in ("type t(n)", "type, extends(a(1)) :: u")],
    *[_row("module m|contains|subroutine s|" + b + "|end|subroutine u|end|"
           "end module@@m.s:,m.u:") for b in ("type x", "type x, y")],
    _row("module m|contains|subroutine s(a)|integer a|read(5,*) a|"
        "write(6,*) a|end|subroutine u(b)|integer b|end|end module"
        "@@m.s:a,m.u:b"),
    _mod("m_my", "interface operator(.myop.)|module procedure add|"
        "end interface", "function add(a,b)", "m_my.add:a b"),
    *[_mod("m", h, "subroutine s|end|subroutine u", "m.s,m.u") for h in (
        "TYPE, A, B", "type is (integer)", "TYPE, A, B|end type")],
    *[_row("module m|contains|" + h + "subroutine s|end|subroutine u|"
           "end|end module@@m.s:,m.u:") for h in
          ("TYPE, A, B|", "type is (integer)|")],
    _mod("m", "type function f(a)|end", "subroutine s|end|subroutine u",
         "m.f:a,m.s,m.u"),
    _row("module m|contains|type function f(a)|end|subroutine s|end|"
        "subroutine u|end|end module@@m.f:a,m.s,m.u"),
    _row("module m|contains|subroutine s|type t|integer x|end type t|"
        "end|subroutine u|end|end module@@m.s:,m.u:"),
    _row("module m|interface|type t|end type|subroutine e|end|"
        "end interface|contains|subroutine s|end|end module@@m.s:"),
    _mod("m", "type, extends(p(n=1)) :: u|integer x|end type",
         "subroutine s", "m.s:") + ((("m", "u", "x"),),),
    _mod("m", "type, bind(c, name='foo') :: t|integer y|end type",
         "subroutine s", "m.s:") + ((("m", "t", "y"),),),
    _row("subroutine s|module foo|end|subroutine t|end@@s:,t:", (
        "extern void F_FUNC(s,S)(void);", "extern void F_FUNC(t,T)(void);")),
    _row("program p|module m|end program|subroutine t|end@@t:",
         ("extern void F_FUNC(t,T)(void);",)),
    _row("block data bd|module m|integer x|end|subroutine t(a)|end@@t:a",
         ("extern void F_FUNC(t,T)(float*);",)) + ((), (
         ("block data", "bd", "x"),)),
    ([("t.f90", "type, a=b\nend\n")], [], [], [], None, (),
     (("type", "unknown_type", None),)),
    ([("t.f90", "type, a='b'\nend\n")], [], [], [], None, (),
     (("type", "unknown_type", None),)),
    _row("module m|type, a=b|contains|subroutine s|end|subroutine u|end|"
         "end module@@m.s:,m.u:"),
    _row("module m|type, a='b'|contains|subroutine s|end|subroutine u|end|"
         "end module@@m.s:,m.u:"),
    *[_mod("m", h + "|integer x|end type", "subroutine s", "m.s:")
      + ((("m", "u", "x"),),) for h in (
        "type, extends(p(n=k+1)) :: u",
        "type, extends(p(n = k + 1)) :: u",
        "type, extends(p(n=k-1)) :: u",
        "type, extends(p(n=k*2)) :: u",
        "type, extends(p(n=k/2)) :: u")],
    _mod("m", "type :: is|integer x|end type", "subroutine s", "m.s:")
    + ((("m", "is", "x"),),),
    _mod("m", 'type, bind(c, name="foo") :: t|integer y|end type',
         "subroutine s", "m.s:") + ((("m", "t", "y"),),),
    *[_row(h + "|module m|end|subroutine t(a)|integer a|end", err=_PROG)
      + ((), (("subroutine", "t", "a"),))
      for h in ("implicit none", "external foo", "common /c/ x")],
    _row("subroutine run(f)|interface|subroutine f(x)|real x|"
         "end subroutine|end interface|end@@run:f",
         ("extern void F_FUNC(run,RUN)"
          "(cb_f_in_run__user__routines_typedef);",)) + ((), (), (
         "typedef void(*cb_f_in_run__user__routines_typedef)(float *);",)),
    _row("function run(f)|interface|function f(x)|real x|f = x|"
         "end function|end interface|run = 1.0|end@@run:f") + ((), (), (
         "typedef float(*cb_f_in_run__user__routines_typedef)(float *);",
         "extern void F_WRAPPEDFUNC(run,RUN)"
         "(float*,cb_f_in_run__user__routines_typedef);")),
    _row("subroutine run(f, g)|interface|subroutine f(x)|real x|"
         "end subroutine|subroutine g(k)|integer k|end subroutine|"
         "end interface|end@@run:f g",
         ("extern void F_FUNC(run,RUN)"
          "(cb_f_in_run__user__routines_typedef,"
          "cb_g_in_run__user__routines_typedef);",)) + ((), (), (
         "typedef void(*cb_f_in_run__user__routines_typedef)(float *);",
         "typedef void(*cb_g_in_run__user__routines_typedef)(int *);")),
    _row("subroutine run(f)|abstract interface|subroutine f(x)|real x|"
         "end subroutine|end interface|end@@run:f",
         ("extern void F_FUNC(run,RUN)"
          "(cb_f_in_run__user__routines_typedef);",)) + ((), (), (
         "typedef void(*cb_f_in_run__user__routines_typedef)(float *);",)),
    *[_row(h + "|subroutine run(f)|interface|subroutine f(x)|real x|"
           "end subroutine|end interface|end", err=_PROG)
      + ((), (("subroutine", "run", "f"),))
      for h in ("implicit none", "external foo", "common /c/ x")],
    _row("implicit none|interface|subroutine e(x)|end|end interface|"
         "subroutine t(a)|integer a|end", err=_PROG)
    + ((), (("subroutine", "t", "a"), ("subroutine", "e", None)), (),
       (("subroutine", "t"),)),
    _row("subroutine run(f)|interface f|subroutine g(x)|real x|end|"
        "end interface|end@@run:f", ("extern void F_FUNC(run,RUN)(float*);",)),
    _row("subroutine run(n)|integer n|interface n|subroutine g|end|"
         "end interface|end@@run:n", ("extern void F_FUNC(run,RUN)(int*);",)),
    _row("subroutine run(f)|abstract interface f|subroutine g(x)|real x|end|"
        "end interface|end@@run:f", ("extern void F_FUNC(run,RUN)(float*);",)),
    _row("implicit none|end|subroutine run(f)|interface|subroutine f(x)|"
         "real x|end subroutine|end interface|end", err=_PROG) + ((), (), (
         "typedef void(*cb_f_in_run__user__routines_typedef)(float *);",))]
def _lines(path, needle):
    raw = path.read_text().splitlines() if path.exists() else []
    return [ln.strip() for ln in raw if ln.strip().startswith(needle)]
def _rec(seen, orig, rout):
    mod = (rout.get("modulename") or "") and rout["modulename"] + "."
    seen.append(("demo." + mod + rout["name"], list(rout.get("args") or [])))
    return orig(rout)
def _scan(tmp_path, files):
    paths = [str(p) for n, t in files for p in [tmp_path / n]
             if p.write_text(t) or True]
    crackfortran.reset_global_f2py_vars()
    crackfortran.verbose, crackfortran.f77modulename = 0, "demo"
    seen, err, orig = [], None, rules.buildapi
    rules.buildapi = lambda rout: _rec(seen, orig, rout)
    try:
        f2py2e.run_main(["-m", "demo", "--quiet", "--build-dir",
                         str(tmp_path), *paths])
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        rules.buildapi = orig
    use = _lines(tmp_path / "demo-f2pywrappers2.f90", "use ")
    ff = _lines(tmp_path / "demomodule.c", "extern void F_FUNC(")
    return seen, use, [x for x in ff if "f2pyinit" not in x], err
def _flat(b):
    if isinstance(b, list):
        for c in b:
            yield from _flat(c)
        return
    if not isinstance(b, dict):
        return
    yield b
    yield from _flat(b.get("body") or [])
def _ok(b):
    if not isinstance(b, dict):
        return isinstance(b, list) and bool(b) and all(_ok(x) for x in b)
    body = b.get("body") or []
    rs = [x.get("name") for x in body if (x.get("block") or "")[:1] in "fs"]
    return len(rs) == len(set(rs)) and all(_ok(x) for x in body)
@pytest.mark.parametrize(
    "files,routines,use,ffunc,err,kinds,holds,cbs,roots",
    [c + ((),) * (9 - len(c)) for c in CASES])
def test_gh32360(tmp_path, files, routines, use, ffunc, err, kinds,
                 holds, cbs, roots):
    assert _scan(tmp_path, files) == (routines, use, ffunc, err)
    if cbs and err == _PROG:
        crackfortran.reset_global_f2py_vars()
        crackfortran.verbose, crackfortran.f77modulename = 0, "demo"
        post = crackfortran.crackfortran([str(tmp_path / n) for n, _ in files])
        mods = [b for b in post if b.get("block") == "python module"]
        for b in mods:
            b.update(coutput=b["name"]+"module.c", gil_used="Py_MOD_GIL_USED")
        f2py2e.buildmodules(mods)
    c_lines = [ln.split("/*")[0] for ln in _lines(tmp_path/"demomodule.c", "")]
    assert all(n in c_lines for n in cbs)
    for ln in c_lines:
        assert len(ln.split("#")) < 3 or not ln.split("#")[1].isidentifier()
    crackfortran.reset_global_f2py_vars()
    crackfortran.verbose = 0
    got = crackfortran.crackfortran([str(tmp_path / n) for n, _ in files])
    assert got and _ok(got) and (not any("interface" in t and "foo(1)" in t
        for _, t in files)
        or _lines(tmp_path / "demomodule.c", "typedef int(*cb_")
        or _lines(tmp_path / "demomodule.c", "typedef void(*cb_"))
    blocks = got if isinstance(got, list) else [got]
    for mod, name, comp in kinds:
        mods = [b for b in blocks if b.get("block") == "module"
                and b.get("name") == mod]
        types = [t for m in mods for t in m.get("body") or []
                 if t.get("block") == "type" and t.get("name") == name]
        assert types and comp in types[0].get("vars", {})
        assert all(comp not in m.get("vars", {}) for m in mods)
    trees = [got]
    if holds and err == _PROG:
        crackfortran.reset_global_f2py_vars()
        crackfortran.verbose = 0
        crackfortran.f77modulename = "demo"
        trees.append(crackfortran.crackfortran(
            [str(tmp_path / n) for n, _ in files]))
    for tree in trees:
        flat = list(_flat(tree))
        for kind, name, var in holds:
            hit = [b for b in flat if b.get("block") == kind
                   and b.get("name") == name]
            assert hit and (var is None or var in (hit[0].get("vars") or {}))
        progs = [c for p in flat if p.get("block") == "program"
                 for c in _flat(p.get("body") or [])]
        assert not any(c.get("block") == k and c.get("name") == n
                       for k, n in roots for c in progs)


@pytest.mark.slow
class TestFixedFormModule(util.F2PyTest):
    sources = [util.getpath("tests", "src", "crackfortran", "gh32360_mod.f")]

    def test_addone(self):
        assert self.module.side_a_mod.addone(1.0) == 2.0


@pytest.mark.slow
class TestFixedFormCallback(util.F2PyTest):
    sources = [util.getpath("tests", "src", "crackfortran", "gh32360_iface.f")]

    def test_run_calls_back(self):
        seen = []

        def f(x):
            seen.append(float(x))

        self.module.run(f)
        assert seen == [1.0]

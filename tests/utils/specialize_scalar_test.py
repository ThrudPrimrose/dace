# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace
import dace.libraries.comm.nodes
import dace.sdfg.utils as sdutil
from dace.codegen.control_flow import LoopRegion
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

N = dace.symbolic.symbol("N")


def _get_sdfg_for_dynamic_map_input():
    sdfg = dace.SDFG("dynamic_input")
    sdfg.add_scalar("nlev", dtype=dace.int32, transient=False)
    sdfg.add_symbol("nlev_sym", stype=dace.int32)
    s0 = sdfg.add_state("s0")
    sdfg.add_array("A", ["nlev_sym"], dtype=dace.float64, transient=False)
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"nlev_sym": "nlev"}))
    an = s1.add_access("A")
    _, _, _ = s1.add_mapped_tasklet(
        name="assign_map",
        map_ranges={
            "i": dace.subsets.Range(
                ranges=[
                    ("0", "nlev-1", "1"),
                ]
            )
        },
        inputs={},
        outputs={"_out": dace.memlet.Memlet("A[i]")},
        code="_out = 0",
        input_nodes=None,
        external_edges=True,
        output_nodes={"A": an},
    )
    return sdfg


def _get_sdfg_with_symbol_use_in_if():
    sdfg = dace.SDFG("basic1")
    _, A = sdfg.add_array(
        name="A",
        shape=[
            5,
        ],
        dtype=dace.float64,
        transient=False,
    )
    _, B = sdfg.add_array(
        name="B",
        shape=[
            5,
        ],
        dtype=dace.float64,
        transient=False,
    )
    cb = ConditionalBlock(label="cfb1", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(cb, is_start_block=True)
    cfg = dace.ControlFlowRegion(label="cfg1", sdfg=cb.sdfg, parent=cb)
    cb.add_branch(condition=CodeBlock("nlev < 100"), branch=cfg)
    s1 = cfg.add_state(label="s1")
    aA = s1.add_access("A")
    aB = s1.add_access("B")
    s1.add_edge(aA, None, aB, None, dace.memlet.Memlet.from_array("A", A))

    return sdfg


def _get_sdfg_with_symbol_use_in_for_cfg():
    sdfg = dace.SDFG("basic1")
    _, A = sdfg.add_array(
        name="A",
        shape=[
            5,
        ],
        dtype=dace.float64,
        transient=False,
    )
    _, B = sdfg.add_array(
        name="B",
        shape=[
            5,
        ],
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_scalar(name="nlev", dtype=dace.int64)
    loop = LoopRegion(
        label="cfb1",
        condition_expr="i < nlev",
        loop_var="i",
        initialize_expr="i = 0",
        update_expr="i = (i + 1)",
        sdfg=sdfg,
    )
    sdfg.add_node(loop, is_start_block=True)
    s1 = loop.add_state(label="s1")
    aA = s1.add_access("A")
    aB = s1.add_access("B")
    s1.add_edge(aA, None, aB, None, dace.memlet.Memlet.from_array("A", A))

    return sdfg


def test_specialize_with_dynamic_input():
    sdfg = _get_sdfg_for_dynamic_map_input()
    sdfg.validate()
    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")
    sdfg.validate()
    sdfg.compile()
    map_entries = set()
    for s in sdfg.states():
        for n in s.nodes():
            if isinstance(n, dace.nodes.MapEntry):
                map_entries.add(n)
    assert len(map_entries) == 1
    map_entry: dace.nodes.MapEntry = next(iter(map_entries))
    range: dace.subsets.Range = map_entry.map.range
    assert range == dace.subsets.Range(ranges=[("0", "89", "1")])


def test_use_in_if_block():
    sdfg = _get_sdfg_with_symbol_use_in_if()
    sdfg.validate()
    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")
    sdfg.validate()
    sdfg.compile()
    cbs = set()
    for n in sdfg.all_control_flow_regions():
        if isinstance(n, ConditionalBlock):
            cbs.add(n)
    assert len(cbs) == 1
    cb: ConditionalBlock = next(iter(cbs))
    assert len(cb.branches) == 1
    assert "nlev" not in cb.branches[0][0].as_string


def test_use_in_for_cfg():
    sdfg = _get_sdfg_with_symbol_use_in_for_cfg()
    sdfg.validate()
    sdfg.compile()
    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")
    sdfg.validate()
    sdfg.compile()


def test_interstate_assignment():
    sdfg = dace.SDFG("dynamic_input")
    sdfg.add_scalar("nlev", dtype=dace.int32, transient=False)
    sdfg.add_symbol("nlev_sym", stype=dace.int32)
    s0 = sdfg.add_state("s0")
    sdfg.add_array("A", ["nlev_sym"], dtype=dace.float64, transient=False)
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"nlev_sym": "nlev"}))
    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")
    for e in sdfg.all_interstate_edges():
        assert e.data.assignments == {"nlev_sym": "90"}


def test_interstate_read():
    # Reproducer (never remove): main dropped the write into the specialized scalar and specialized it anyway
    sdfg = dace.SDFG("interstate_read")
    _, nlev = sdfg.add_scalar("nlev", dtype=dace.int32, transient=True)
    sdfg.add_symbol("nlev_sym", stype=dace.int32)
    s1 = sdfg.add_state("s1")
    nlev_an = s1.add_access("nlev")
    tasklet = s1.add_tasklet(name="assign", inputs={}, outputs={"_out"}, code="_out = nlev_sym")
    tasklet.add_out_connector("_out")
    s1.add_edge(tasklet, "_out", nlev_an, None, dace.memlet.Memlet.from_array("nlev", nlev))

    sdfg.validate()

    with pytest.raises(ValueError, match="written in state .* eliminate it first"):
        sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")


def test_use_in_multi_arm_if_block():
    """Every guarded arm of a conditional is rewritten in place."""
    sdfg = dace.SDFG("multi_arm")
    _, A = sdfg.add_array(name="A", shape=[5], dtype=dace.float64, transient=False)
    sdfg.add_array(name="B", shape=[5], dtype=dace.float64, transient=False)
    sdfg.add_scalar(name="nlev", dtype=dace.int64)
    cb = ConditionalBlock(label="cfb1", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(cb, is_start_block=True)
    for label, condition in (("low", "nlev < 100"), ("high", "nlev > 200"), ("otherwise", None)):
        cfg = dace.ControlFlowRegion(label=f"cfg_{label}", sdfg=sdfg, parent=cb)
        cb.add_branch(condition=None if condition is None else CodeBlock(condition), branch=cfg)
        s = cfg.add_state(label=f"s_{label}")
        s.add_edge(s.add_access("A"), None, s.add_access("B"), None, dace.memlet.Memlet.from_array("A", A))
    bodies_before = [branch for _, branch in cb.branches]

    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val="90")

    sdfg.validate()
    assert [None if c is None else c.as_string for c, _ in cb.branches] == ["(90 < 100)", "(90 > 200)", None]
    assert [branch for _, branch in cb.branches] == bodies_before


def test_loop_iterator_is_rejected():
    """A scalar that is also a loop iterator cannot be specialized."""
    sdfg = _get_sdfg_with_symbol_use_in_for_cfg()
    next(iter(sdfg.nodes())).loop_variable = "nlev"

    with pytest.raises(ValueError, match="iterator"):
        sdutil.specialize_scalar(sdfg=sdfg, scalar_name="nlev", scalar_val=3)


def scalar_into_tasklet(name: str, dtype: dace.typeclass, out_dtype: dace.typeclass, code: str, language, value):
    """SDFG whose tasklet reads scalar ``s`` of ``dtype`` and writes ``out[0]``, specialized to ``value``."""
    sdfg = dace.SDFG(name)
    sdfg.add_scalar("s", dtype)
    sdfg.add_array("out", [1], out_dtype)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("compute", {"_in"}, {"o"}, code, language=language)
    state.add_edge(state.add_read("s"), None, tasklet, "_in", dace.Memlet("s[0]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdutil.specialize_scalar(sdfg, "s", value)
    sdfg.validate()
    return sdfg, tasklet


@pytest.mark.parametrize("language", ["Python", "CPP"])
def test_integer_value_keeps_floating_point_division(language: str):
    """An int for a float64 scalar stays a float literal, so `/` stays floating-point division."""
    code = "o = _in / 2" if language == "Python" else "o = _in / 2;"
    sdfg, tasklet = scalar_into_tasklet(
        f"int_value_float_division_{language}", dace.float64, dace.float64, code, dace.Language[language], 5
    )
    assert "5.0" in tasklet.code.as_string, tasklet.code.as_string
    out = np.zeros(1)
    sdfg(out=out, s=0.0)
    assert out[0] == 2.5


def test_float64_value_survives_bit_exactly():
    """A float64 value needing 17 significant digits reaches the generated code unchanged."""
    sdfg, _ = scalar_into_tasklet("float64_exact", dace.float64, dace.float64, "o = _in", dace.Language.Python, 1 / 3)
    out = np.zeros(1)
    sdfg(out=out, s=0.0)
    assert out[0] == 1 / 3


def test_cpp_tasklet_substitution_matches_unspaced_operators():
    """A C++ connector is replaced next to an operator without spaces."""
    sdfg, tasklet = scalar_into_tasklet(
        "cpp_unspaced", dace.float64, dace.float64, "o = _in/2;", dace.Language.CPP, 5.0
    )
    assert "_in" not in tasklet.code.as_string, tasklet.code.as_string
    out = np.zeros(1)
    sdfg(out=out, s=0.0)
    assert out[0] == 2.5


def test_unsigned_value_keeps_its_type():
    # Reproducer (never remove): a bare literal 0 for a uint32 scalar made `_in - 1` signed and gave -1
    sdfg, _ = scalar_into_tasklet("uint32_value", dace.uint32, dace.int64, "o = _in - 1", dace.Language.Python, 0)
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, s=np.uint32(0))
    assert out[0] == 2**32 - 1


def test_bool_value_in_cpp_tasklet():
    # Reproducer (never remove): a bool scalar reached C++ as the Python literal `True`
    sdfg, tasklet = scalar_into_tasklet("bool_cpp", dace.bool, dace.int32, "o = _in ? 3 : 4;", dace.Language.CPP, True)
    assert "True" not in tasklet.code.as_string, tasklet.code.as_string
    out = np.zeros(1, dtype=np.int32)
    sdfg(out=out, s=False)
    assert out[0] == 3


def test_symbolic_value_for_float_scalar_in_cpp_tasklet():
    # Reproducer (never remove): an integer symbol for a float64 scalar made C++ `_in / 2` integer division
    sdfg, _ = scalar_into_tasklet("symbol_cpp", dace.float64, dace.float64, "o = _in / 2;", dace.Language.CPP, "K")
    sdfg.add_symbol("K", dace.int64)
    out = np.zeros(1)
    sdfg(out=out, s=0.0, K=5)
    assert out[0] == 2.5


def test_negative_value_in_cpp_tasklet():
    """A negative value keeps its parentheses in C++: `1.0-x` must not become `1.0--1.5`."""
    sdfg, _ = scalar_into_tasklet("negative_cpp", dace.float64, dace.float64, "o = 1.0-_in;", dace.Language.CPP, -1.5)
    out = np.zeros(1)
    sdfg(out=out, s=9.0)
    assert out[0] == 2.5


def test_float32_value_keeps_its_width():
    """A float32 scalar gets the float32 nearest to the value, not the double."""
    sdfg, tasklet = scalar_into_tasklet(
        "float32_value", dace.float32, dace.float32, "o = _in", dace.Language.Python, 0.1
    )
    assert repr(float(np.float32(0.1))) in tasklet.code.as_string, tasklet.code.as_string
    out = np.zeros(1, dtype=np.float32)
    sdfg(out=out, s=np.float32(0))
    assert out[0] == np.float32(0.1)


@dace.program
def divide_by_scalar(A: dace.float64[N], C: dace.float64[N], n: dace.int64):
    for i in dace.map[0:N]:
        C[i] = A[i] / n


def test_tasklet_with_type_cast():
    """A frontend tasklet that casts the scalar (`dace.float64(n)`) is specialized and runs."""
    sdfg = divide_by_scalar.to_sdfg(simplify=True)
    sdutil.specialize_scalar(sdfg=sdfg, scalar_name="n", scalar_val=2)
    sdfg.validate()

    A = np.full(4, 3.0)
    C = np.zeros(4)
    sdfg(A=A, C=C, N=4, n=7)
    assert C.tolist() == [1.5] * 4


Y = dace.symbolic.symbol("Y")
X = dace.symbolic.symbol("X")


@dace.program
def gather_load(A: dace.float64[Y, X], B: dace.int64[Y, X], C: dace.float64[Y, X], scale: dace.float64):
    for i, j in dace.map[0:Y:1, 0:X:1]:
        C[i, j] = A[i, B[i, j]] * scale


def test_scalar_read_in_a_nested_sdfg():
    """A scalar read inside a nested SDFG takes the value."""
    rng = np.random.default_rng(42)
    sdfg = gather_load.to_sdfg()
    sdutil.specialize_scalar(sdfg, "scale", 2.0)
    sdfg.validate()

    A = rng.random((32, 16))
    B = rng.integers(0, 16, size=(32, 16), dtype=np.int64)
    C = np.zeros((32, 16))
    sdfg(A=A, B=B, C=C, Y=32, X=16, scale=5.0)
    np.testing.assert_allclose(C, A[np.arange(32)[:, None], B] * 2.0)


def test_dynamic_map_connector_with_another_name():
    # Reproducer (never remove): a dynamic map input named `cnt` kept `0:cnt` in the range after its edge was removed
    sdfg = dace.SDFG("dynamic_connector_name")
    sdfg.add_scalar("s", dace.int32)
    sdfg.add_array("out", [8], dace.int32)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("fill", {"i": "0:cnt"})
    entry.add_in_connector("cnt")
    state.add_edge(state.add_read("s"), None, entry, "cnt", dace.Memlet("s[0]"))
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1")
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()

    sdutil.specialize_scalar(sdfg, "s", 3)

    sdfg.validate()
    assert entry.map.range == dace.subsets.Range([(0, 2, 1)])
    out = np.zeros(8, dtype=np.int32)
    sdfg(out=out, s=np.int32(8))
    assert out.tolist() == [1, 1, 1, 0, 0, 0, 0, 0]


def test_while_loop_keeps_its_missing_statements():
    """A while loop's absent init and update statements stay absent."""
    sdfg = dace.SDFG("specialize_while")
    sdfg.add_scalar("limit", dace.int32)
    sdfg.add_symbol("i", dace.int32)
    loop = LoopRegion("while_loop", "i < limit", None, None, None)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)

    sdutil.specialize_scalar(sdfg, "limit", 3)

    assert loop.loop_condition.as_string == "(i < 3)"
    assert loop.init_statement is None and loop.update_statement is None


def test_one_scalar_feeding_two_nested_connectors():
    """A scalar feeding two connectors of one nested SDFG specializes both inner scalars."""
    inner = dace.SDFG("two_connectors_inner")
    for name in ("a", "b", "r"):
        inner.add_scalar(name, dace.int32)
    inner_state = inner.add_state(is_start_block=True)
    tasklet = inner_state.add_tasklet("add", {"x": None, "y": None}, {"o": None}, "o = x + 2 * y")
    inner_state.add_edge(inner_state.add_read("a"), None, tasklet, "x", dace.Memlet("a"))
    inner_state.add_edge(inner_state.add_read("b"), None, tasklet, "y", dace.Memlet("b"))
    inner_state.add_edge(tasklet, "o", inner_state.add_write("r"), None, dace.Memlet("r"))

    outer = dace.SDFG("two_connectors_outer")
    outer.add_scalar("v", dace.int32)
    outer.add_array("res", [1], dace.int32)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {"a": None, "b": None}, {"r": None})
    read = state.add_read("v")
    state.add_edge(read, None, nested, "a", dace.Memlet("v"))
    state.add_edge(read, None, nested, "b", dace.Memlet("v"))
    state.add_edge(nested, "r", state.add_write("res"), None, dace.Memlet("res[0]"))

    sdutil.specialize_scalar(outer, "v", 5)

    outer.validate()
    assert "a" not in inner.arrays and "b" not in inner.arrays
    res = np.zeros(1, dtype=np.int32)
    outer(res=res, v=0)
    assert res[0] == 15


def test_nested_sdfg_keeps_its_own_binding():
    """A nested SDFG's own scalar with the outer scalar's name is left alone."""
    inner = dace.SDFG("connector_inner")
    inner.add_scalar("n", dace.int32)
    inner.add_scalar("o", dace.int32)
    inner.add_symbol("x", dace.int32)
    first = inner.add_state(is_start_block=True)
    second = inner.add_state_after(first, assignments={"x": "n + 1"})
    tasklet = second.add_tasklet("use", {}, {"out": None}, "out = x")
    second.add_edge(tasklet, "out", second.add_write("o"), None, dace.Memlet("o"))

    outer = dace.SDFG("own_binding")
    outer.add_scalar("n", dace.int32)
    outer.add_scalar("m", dace.int32)
    outer.add_array("res", [1], dace.int32)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {"n": None}, {"o": None})
    state.add_edge(state.add_read("m"), None, nested, "n", dace.Memlet("m"))
    state.add_edge(nested, "o", state.add_write("res"), None, dace.Memlet("res[0]"))

    sdutil.specialize_scalar(outer, "n", 5)

    assert [edge.data.assignments for edge in inner.all_interstate_edges()] == [{"x": "n + 1"}]


def test_scalar_used_as_a_subscript_inside_a_nest():
    """A scalar passed into a nested SDFG and used there as an index takes the value."""
    inner = dace.SDFG("subscript_inner")
    inner.add_scalar("n", dace.int32)
    inner.add_array("r", [4], dace.float64)
    inner_state = inner.add_state(is_start_block=True)
    write = inner_state.add_tasklet("put", {}, {"o": None}, "o = 1.0")
    inner_state.add_edge(write, "o", inner_state.add_write("r"), None, dace.Memlet("r[n]"))
    outer = dace.SDFG("subscript_outer")
    outer.add_scalar("v", dace.int32)
    outer.add_array("r", [4], dace.float64)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {"n": None}, {"r": None})
    state.add_edge(state.add_read("v"), None, nested, "n", dace.Memlet("v"))
    state.add_edge(nested, "r", state.add_write("r"), None, dace.Memlet("r"))

    sdutil.specialize_scalar(outer, "v", 2)

    outer.validate()
    r = np.zeros(4)
    outer(r=r, v=0)
    assert r.tolist() == [0.0, 0.0, 1.0, 0.0]


def copy_to_out(name: str, memlet: dace.Memlet):
    """SDFG copying float64 scalar ``v`` into ``out[0]`` with ``memlet``."""
    sdfg = dace.SDFG(name)
    sdfg.add_scalar("v", dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("v"), None, state.add_write("out"), None, memlet)
    return sdfg, state


def test_copy_with_a_memlet_on_the_target():
    """A copy out of the scalar still writes the value into its target."""
    sdfg, state = copy_to_out("copy_target_memlet", dace.Memlet("out[0]"))

    sdutil.specialize_scalar(sdfg, "v", 2.0)

    assert not [n for n in state.data_nodes() if n.data == "v"]
    out = np.zeros(1)
    sdfg(out=out, v=9.0)
    assert out[0] == 2.0


def test_copy_keeps_its_reduction():
    """A copy out of the scalar with a write-conflict resolution keeps it."""
    sdfg, state = copy_to_out("copy_wcr", dace.Memlet("v[0] -> [0]", wcr="lambda a, b: a + b"))

    sdutil.specialize_scalar(sdfg, "v", 2.0)

    assert [e.data.wcr is not None for e in state.edges()] == [True]
    out = np.ones(1)
    sdfg(out=out, v=9.0)
    assert out[0] == 3.0


def test_copy_into_a_transient_keeps_the_value():
    """A copy into a transient read later still delivers the value."""
    sdfg = dace.SDFG("copy_out_of_specialized_scalar")
    sdfg.add_scalar("flag", dace.int32)
    sdfg.add_scalar("staged", dace.int32, transient=True)
    sdfg.add_array("out", [1], dace.int32)
    state = sdfg.add_state()
    staged = state.add_access("staged")
    state.add_nedge(state.add_read("flag"), staged, dace.Memlet("flag[0]"))
    read = state.add_tasklet("read", {"__in"}, {"__out"}, "__out = __in + 1")
    state.add_edge(staged, None, read, "__in", dace.Memlet("staged[0]"))
    state.add_edge(read, "__out", state.add_write("out"), None, dace.Memlet("out[0]"))

    sdutil.specialize_scalar(sdfg, "flag", 7)

    sdfg.validate()
    out = np.zeros(1, dtype=np.int32)
    sdfg(out=out, flag=np.int32(0))
    assert out[0] == 8


def test_copy_through_a_map_keeps_the_value():
    """A copy out of the scalar inside a map still writes the value."""
    sdfg = dace.SDFG("copy_through_map")
    sdfg.add_scalar("v", dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_array("out", [3], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("copy", {"i": "0:3"})
    held = state.add_access("t")
    tasklet = state.add_tasklet("pass_on", {"x": None}, {"o": None}, "o = x")
    state.add_memlet_path(state.add_read("v"), entry, held, memlet=dace.Memlet("v[0] -> [0]"))
    state.add_edge(held, None, tasklet, "x", dace.Memlet("t"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))

    sdutil.specialize_scalar(sdfg, "v", 2.0)

    sdfg.validate()
    out = np.zeros(3)
    sdfg(out=out, v=9.0)
    assert out.tolist() == [2.0, 2.0, 2.0]


def test_tasklet_in_a_map_keeps_its_scope():
    """A tasklet that loses its only map input stays inside the map."""
    sdfg = dace.SDFG("scope_after_fold")
    sdfg.add_scalar("v", dace.float64)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [2], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("both", {"i": "0:2"})
    folded = state.add_tasklet("folded", {"x": None}, {"o": None}, "o = x + 1")
    kept = state.add_tasklet("kept", {"x": None}, {"o": None}, "o = x")
    state.add_memlet_path(state.add_read("v"), entry, folded, dst_conn="x", memlet=dace.Memlet("v[0]"))
    state.add_memlet_path(state.add_read("a"), entry, kept, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(folded, exit_node, state.add_write("b"), src_conn="o", memlet=dace.Memlet("b[i]"))
    state.add_memlet_path(kept, exit_node, state.add_write("c"), src_conn="o", memlet=dace.Memlet("c[i]"))

    sdutil.specialize_scalar(sdfg, "v", 2.0)

    sdfg.validate()
    a, b, c = np.array([5.0, 6.0]), np.zeros(2), np.zeros(2)
    sdfg(a=a, b=b, c=c, v=9.0)
    assert b.tolist() == [3.0, 3.0] and c.tolist() == [5.0, 6.0]


def test_side_effect_tasklet_survives_losing_its_input():
    """A side-effect tasklet whose only input was the scalar is kept."""
    sdfg = dace.SDFG("side_effect")
    sdfg.add_scalar("v", dace.int32)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet(
        "report", {"x": None}, {}, 'printf("%d", x);', language=dace.Language.CPP, side_effects=True
    )
    state.add_edge(state.add_read("v"), None, tasklet, "x", dace.Memlet("v"))

    sdutil.specialize_scalar(sdfg, "v", 2)

    assert tasklet in state.nodes()
    assert tasklet.code.as_string == 'printf("%d", (static_cast<int>(2)));', tasklet.code.as_string


def test_library_node_keeps_its_scalar_connector():
    """A library node input fed by the scalar is fed by a transient holding the value."""
    sdfg = dace.SDFG("library_input")
    sdfg.add_scalar("root", dace.int32)
    sdfg.add_array("buf", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = dace.libraries.comm.nodes.Bcast("bcast")
    state.add_node(node)
    state.add_edge(state.add_read("buf"), None, node, "_inbuffer", dace.Memlet("buf"))
    state.add_edge(state.add_read("root"), None, node, "_root", dace.Memlet("root"))
    state.add_edge(node, "_outbuffer", state.add_write("buf"), None, dace.Memlet("buf"))

    sdutil.specialize_scalar(sdfg, "root", 0)

    sdfg.validate()
    feeding = [e for e in state.in_edges(node) if e.dst_conn == "_root"]
    assert len(feeding) == 1 and sdfg.arrays[feeding[0].data.data].transient
    assert sdfg.arrays[feeding[0].data.data].dtype == dace.int32


def branch_on(condition: str, name: str, language=dace.Language.Python):
    """SDFG with one conditional arm guarded by ``condition``."""
    sdfg = dace.SDFG(name)
    block = ConditionalBlock("branch")
    sdfg.add_node(block, is_start_block=True)
    region = ControlFlowRegion("taken", sdfg=sdfg)
    region.add_state("body", is_start_block=True)
    block.add_branch(CodeBlock(condition, language), region)
    return sdfg, block


def test_branch_value_keeps_operator_precedence():
    """A negative value under `**` keeps its sign: `-2 ** 2` must not become `-(2 ** 2)`."""
    sdfg, block = branch_on("n ** 2 > 3", "precedence")
    sdfg.add_scalar("n", dace.int32)

    sdutil.specialize_scalar(sdfg, "n", -2)

    assert eval(block.branches[0][0].as_string)


def test_condition_replaces_whole_names_only():
    """A name that contains the scalar's name as a prefix is not rewritten."""
    sdfg, block = branch_on("nlev_sym < nlev", "whole_names")
    sdfg.add_scalar("nlev", dace.int32)
    sdfg.add_symbol("nlev_sym", dace.int32)

    sdutil.specialize_scalar(sdfg, "nlev", 4)

    assert block.branches[0][0].as_string == "(nlev_sym < 4)"


def test_cpp_branch_keeps_its_language():
    """A C++ condition is rewritten as C++ text."""
    sdfg, block = branch_on("n > 0 && n < 9", "cpp_branch", dace.Language.CPP)
    sdfg.add_scalar("n", dace.int32)

    sdutil.specialize_scalar(sdfg, "n", 4)

    assert block.branches[0][0].language == dace.Language.CPP
    assert block.branches[0][0].as_string == "4 > 0 && 4 < 9"


def test_integer_value_on_a_float_branch_stays_float():
    """An int for a float64 scalar in a condition stays a float literal."""
    sdfg, block = branch_on("dt / 2 > 2.2", "float_branch")
    sdfg.add_scalar("dt", dace.float64)

    sdutil.specialize_scalar(sdfg, "dt", 5)

    assert block.branches[0][0].as_string == "((5.0 / 2) > 2.2)"


if __name__ == "__main__":
    test_specialize_with_dynamic_input()
    test_use_in_if_block()
    test_interstate_assignment()
    test_interstate_read()
    test_use_in_for_cfg()
    test_use_in_multi_arm_if_block()
    test_loop_iterator_is_rejected()
    test_integer_value_keeps_floating_point_division("Python")
    test_integer_value_keeps_floating_point_division("CPP")
    test_float64_value_survives_bit_exactly()
    test_cpp_tasklet_substitution_matches_unspaced_operators()
    test_unsigned_value_keeps_its_type()
    test_bool_value_in_cpp_tasklet()
    test_symbolic_value_for_float_scalar_in_cpp_tasklet()
    test_negative_value_in_cpp_tasklet()
    test_float32_value_keeps_its_width()
    test_tasklet_with_type_cast()
    test_scalar_read_in_a_nested_sdfg()
    test_dynamic_map_connector_with_another_name()
    test_while_loop_keeps_its_missing_statements()
    test_one_scalar_feeding_two_nested_connectors()
    test_nested_sdfg_keeps_its_own_binding()
    test_scalar_used_as_a_subscript_inside_a_nest()
    test_copy_with_a_memlet_on_the_target()
    test_copy_keeps_its_reduction()
    test_copy_into_a_transient_keeps_the_value()
    test_copy_through_a_map_keeps_the_value()
    test_tasklet_in_a_map_keeps_its_scope()
    test_side_effect_tasklet_survives_losing_its_input()
    test_library_node_keeps_its_scalar_connector()
    test_branch_value_keeps_operator_precedence()
    test_condition_replaces_whole_names_only()
    test_cpp_branch_keeps_its_language()
    test_integer_value_on_a_float_branch_stays_float()

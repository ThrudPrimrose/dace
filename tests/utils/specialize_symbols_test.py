# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.sdfg.utils import specialize_scalars, specialize_symbol, specialize_symbols

M = dace.symbolic.symbol("M")
K = dace.symbolic.symbol("K")
X = dace.symbolic.symbol("X")


@dace.program
def sym_scale(A: dace.float64[M], B: dace.float64[M]):
    for i in dace.map[0:M:1]:
        B[i] = A[i] * K


def test_specialize_symbol_bakes_and_removes():
    """A specialized symbol is no longer an SDFG symbol nor an argument."""
    sdfg = sym_scale.to_sdfg()
    specialize_symbol(sdfg, "K", 3)
    assert "K" not in sdfg.symbols and "K" not in sdfg.free_symbols

    A = np.random.rand(16)
    B = np.zeros(16)
    sdfg(A=A, B=B, M=16)
    np.testing.assert_allclose(B, A * 3.0)


def test_specialize_symbols_bakes_each():
    """Several symbols specialized in one call are all replaced and removed."""
    sdfg = sym_scale.to_sdfg()
    specialize_symbols(sdfg, {"M": 8, "K": 5})
    assert not {"M", "K"} & (sdfg.symbols.keys() | sdfg.free_symbols)

    A = np.random.rand(8)
    B = np.zeros(8)
    sdfg(A=A, B=B)
    np.testing.assert_allclose(B, A * 5.0)


def nest_mapping_n(name: str, mapping: str):
    """Outer SDFG whose nested SDFG writes its symbol ``n``, mapped to ``mapping``, into ``res[0]``."""
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("n", dace.int32)
    inner.add_array("o", [1], dace.int32)
    inner_state = inner.add_state(is_start_block=True)
    tasklet = inner_state.add_tasklet("use", {}, {"out": None}, "out = n")
    inner_state.add_edge(tasklet, "out", inner_state.add_write("o"), None, dace.Memlet("o[0]"))

    outer = dace.SDFG(name)
    outer.add_symbol("n", dace.int32)
    outer.add_array("res", [1], dace.int32)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {}, {"o": None}, symbol_mapping={"n": mapping})
    state.add_edge(nested, "o", state.add_write("res"), None, dace.Memlet("res[0]"))
    return outer, nested


def test_nested_symbol_takes_its_mapped_value():
    """A nested symbol mapped to an expression of the specialized symbol takes the expression's value."""
    outer, nested = nest_mapping_n("mapped_value", "n + 1")

    specialize_symbols(outer, {"n": 3})

    assert not nested.symbol_mapping and "n" not in nested.sdfg.symbols
    res = np.zeros(1, dtype=np.int32)
    outer(res=res)
    assert res[0] == 4


def test_unchanged_nested_mapping_is_kept():
    # Reproducer (never remove): a nested mapping that was already constant was baked into the nested SDFG too
    outer, nested = nest_mapping_n("unchanged_mapping", "7")
    outer.add_symbol("K", dace.int32)

    specialize_symbols(outer, {"K": 3})

    assert nested.symbol_mapping == {"n": 7} and "n" in nested.sdfg.symbols
    res = np.zeros(1, dtype=np.int32)
    outer(res=res)
    assert res[0] == 7


def test_nested_loop_keeps_its_iterator():
    """A nested SDFG's own loop iterator with the specialized name stays a loop iterator."""
    inner = dace.SDFG("loop_iterator_inner")
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    inner.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    outer = dace.SDFG("loop_iterator")
    outer.add_symbol("k", dace.int32)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {}, {})

    specialize_symbols(outer, {"k": 3})

    assert "k" not in nested.symbol_mapping
    assert loop.loop_variable == "k" and loop.init_statement.as_string == "k = 0"


def test_interstate_redefinition_is_rejected():
    # Reproducer (never remove): `N = N * 2` on an interstate edge was dropped and later uses read the constant
    sdfg = dace.SDFG("redefined_symbol")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("out", [1], dace.int32)
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state_after(first, assignments={"N": "N * 2"})
    tasklet = second.add_tasklet("use", {}, {"o": None}, "o = N")
    second.add_edge(tasklet, "o", second.add_write("out"), None, dace.Memlet("out[0]"))

    with pytest.raises(ValueError, match="assigned on interstate edge"):
        specialize_symbols(sdfg, {"N": 4})


def test_values_naming_other_keys_are_rejected():
    # Reproducer (never remove): `{"b": 2, "a": "b + 1"}` left a free `b` that depended on the dict order
    sdfg = sym_scale.to_sdfg()
    with pytest.raises(ValueError, match="must not name"):
        specialize_symbols(sdfg, {"b": 2, "K": "b + 1"})
    with pytest.raises(ValueError, match="must not name"):
        specialize_scalars(sdfg, {"b": 2, "a": "b + 1"})


def test_map_parameter_is_rejected():
    # Reproducer (never remove): specializing a map parameter's name silently did nothing
    sdfg = dace.SDFG("map_parameter_name")
    sdfg.add_array("out", [3], dace.int32)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet("loop", {"k": "0:3"}, {}, "o = k", {"o": dace.Memlet("out[k]")}, external_edges=True)

    with pytest.raises(ValueError, match="parameters of map"):
        specialize_symbols(sdfg, {"k": 5})


def test_loop_iterator_is_rejected():
    # Reproducer (never remove): specializing a loop iterator's name silently did nothing
    sdfg = dace.SDFG("loop_iterator_name")
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)

    with pytest.raises(ValueError, match="iterator"):
        specialize_symbols(sdfg, {"k": 5})


@dace.program
def affine(A: dace.float64[X], B: dace.float64[X], a: dace.float64, b: dace.float64, c: dace.float64):
    for i in dace.map[0:X:1]:
        B[i] = A[i] * a + b - c


def test_specialize_scalars_bakes_each():
    """Several scalars specialized in one call all take their values."""
    sdfg = affine.to_sdfg()
    specialize_scalars(sdfg, {"a": 2.0, "b": 3.0, "c": 4.0})

    A = np.random.rand(16)
    B = np.zeros(16)
    sdfg(A=A, B=B, X=16, a=7.0, b=7.0, c=7.0)
    np.testing.assert_allclose(B, A * 2.0 + 3.0 - 4.0)


if __name__ == "__main__":
    test_specialize_symbol_bakes_and_removes()
    test_specialize_symbols_bakes_each()
    test_nested_symbol_takes_its_mapped_value()
    test_unchanged_nested_mapping_is_kept()
    test_nested_loop_keeps_its_iterator()
    test_interstate_redefinition_is_rejected()
    test_values_naming_other_keys_are_rejected()
    test_map_parameter_is_rejected()
    test_loop_iterator_is_rejected()
    test_specialize_scalars_bakes_each()

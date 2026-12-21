#!/usr/bin/env python3
"""Skew-symmetric LABS (N odd, s[c + l] = (-1)^l s[c - l]): the plain search of skew_bb.c, and the lifted node bound
of sos_bound.py for a skew-symmetric node.

    skew.py exact N0 N1        exact search for odd N in N0..N1 against the table of skew-symmetric optima
    lift(s, n)                 (e, Q, L) for a node s (0 = free) of length n: E = e + z'Qz over the L free signs
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V = ctypes.c_void_p
_L = None


def table() -> dict:
    """The least energy of a skew-symmetric sequence, odd N up to 119 (Packebusch and Mertens 2016)."""
    return {int(k): v for k, v in json.loads((HERE.parent / "data" / "skew-optima-pm2016.json").read_text()).items()}


def lib() -> ctypes.CDLL:
    global _L
    if _L is None:
        so = Path(os.environ.get("LABS_SKEW_SO", str(Path.home() / ".cache/labs-t4/build/skew_bb.so")))
        src = HERE / "skew_bb.c"
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            so.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
        _L = ctypes.CDLL(str(so))
        _L.skew_exact.restype = ctypes.c_int
        _L.skew_energy.restype = ctypes.c_int
        _L.skew_frontier.restype = ctypes.c_int64
        _L.skew_subtree.restype = ctypes.c_int
        _L.skew_bound.restype = ctypes.c_int
    return _L


def exact(n: int, best: int | None = None, improve: bool = False):
    """(least energy found below `best`, nodes kept by depth); `best` defaults to the table's optimum + 1."""
    best = table()[n] + 1 if best is None else best
    nodes = np.zeros((n + 1) // 2 + 1, np.int64)
    e = lib().skew_exact(n, best, int(improve), nodes.ctypes.data_as(V))
    return e, nodes


def estimate(n: int, dives: int = 20000, seed: int = 1, best: int | None = None) -> np.ndarray:
    """Knuth's estimate of the nodes the plain search keeps at every depth."""
    best = table()[n] + 1 if best is None else best
    est = np.zeros((n + 1) // 2 + 1, np.float64)
    lib().skew_estimate(n, best, dives, ctypes.c_uint64(seed), est.ctypes.data_as(V))
    return est


def sample(n: int, depth: int, samples: int, seed: int = 1, best: int | None = None):
    """Kept nodes of one depth: (sequences with 0 = free, weights)."""
    best = table()[n] + 1 if best is None else best
    w = np.zeros(samples, np.float64)
    seqs = np.zeros((samples, n), np.int8)
    lib().skew_sample(n, best, depth, samples, ctypes.c_uint64(seed), w.ctypes.data_as(V), seqs.ctypes.data_as(V))
    return seqs[w > 0], w[w > 0]


def frontier(n: int, depth: int, best: int | None = None) -> np.ndarray:
    """Every node of one depth that the plain search keeps (rows with 0 = free)."""
    best = table()[n] + 1 if best is None else best
    cap = 1 << 16
    while True:
        buf = np.zeros((cap, n), np.int8)
        k = lib().skew_frontier(n, best, depth, buf.ctypes.data_as(V), ctypes.c_int64(cap))
        if k >= 0:
            return buf[:k].copy()
        cap *= 8


def subtree(n: int, node: np.ndarray, best: int | None = None):
    """(least energy below `best` among the node's completions, or `best`; nodes visited) by the plain search."""
    best = table()[n] + 1 if best is None else best
    m = int(np.flatnonzero(node == 0)[0]) if (node == 0).any() else (n + 1) // 2
    cnt = ctypes.c_int64(0)
    e = lib().skew_subtree(n, best, np.ascontiguousarray(node, np.int8).ctypes.data_as(V), m, ctypes.byref(cnt))
    return e, cnt.value


def lift_many(S: np.ndarray, n: int):
    """lift() for nodes of one depth: (e as an array, Q stacked, L)."""
    out = [lift(s, n) for s in S]
    return np.array([o[0] for o in out]), np.stack([o[1] for o in out]), out[0][2]


def lift_rows(S: np.ndarray, n: int):
    """lift() for a batch of nodes of one depth, without the product: (e, A, L) with A of shape (B, n - 1, D), the
    rows of the lags (rows with no free term zeroed, their squares in e), so that E = e + |A z|^2."""
    S = np.asarray(S)
    sign0, var, L = variables(S[0])
    fixed = var < 0
    sign = np.where(fixed[None, :], S.astype(np.int64), sign0[None, :])
    D = 1 + L + L * (L - 1) // 2
    ii, jj = np.triu_indices(L, 1)
    pair = np.zeros((L, L), np.int64)
    pair[ii, jj] = 1 + L + np.arange(len(ii))
    pair = pair + pair.T
    A = np.zeros((len(S), n - 1, D), np.int32)
    for k in range(1, n):
        a, b = var[: n - k], var[k:]
        col = np.where((a < 0) & (b < 0), 0, np.where(a < 0, 1 + b, np.where(b < 0, 1 + a, np.where(a == b, 0, pair[np.maximum(a, 0), np.maximum(b, 0)]))))
        sg = (sign[:, : n - k] * sign[:, k:]).astype(np.int32)
        np.add.at(A[:, k - 1, :].T, col, sg.T)
    active = np.abs(A[:, :, 1:]).sum(axis=2) > 0
    e = ((A[:, :, 0].astype(np.int64) ** 2) * ~active).sum(axis=1)
    A *= active[:, :, None]
    return e, A, L


_PLAN: dict = {}


def lift_plan(s0: np.ndarray, n: int):
    """For every node with the free positions of s0: (L, D, sign0, fixed, ia, ib, idx). Row k - 1, column c of the
    lag matrix A of lift_rows is the sum of sign[ia] * sign[ib] over the entries with idx = (k - 1) D + c, where
    sign is the node's signs at the fixed positions and sign0 at the free ones."""
    lo = int(np.flatnonzero(s0 == 0)[0])
    if (n, lo) not in _PLAN:
        sign0, var, L = variables(s0)
        D = 1 + L + L * (L - 1) // 2
        ii, jj = np.triu_indices(L, 1)
        pair = np.zeros((L, L), np.int64)
        pair[ii, jj] = 1 + L + np.arange(len(ii))
        pair = pair + pair.T
        ia, ib, idx = [], [], []
        for k in range(1, n):
            a, b = var[: n - k], var[k:]
            col = np.where((a < 0) & (b < 0), 0, np.where(a < 0, 1 + b, np.where(b < 0, 1 + a, np.where(a == b, 0, pair[np.maximum(a, 0), np.maximum(b, 0)]))))
            ia.append(np.arange(n - k)); ib.append(np.arange(k, n)); idx.append((k - 1) * D + col)
        _PLAN[(n, lo)] = (L, D, sign0, var < 0, np.concatenate(ia), np.concatenate(ib), np.concatenate(idx))
    return _PLAN[(n, lo)]


def variables(s: np.ndarray):
    """For a skew-symmetric node: per position (sign, variable), variable -1 for a set element; the free signs are
    the positions from the first free one to the centre."""
    n = len(s)
    c = (n - 1) // 2
    free = np.flatnonzero(s == 0)
    lo = int(free[0])
    sign = s.astype(np.int64).copy()
    var = np.full(n, -1, np.int64)
    for p in range(lo, n - lo):
        if p <= c:
            sign[p], var[p] = 1, p - lo
        else:
            l = p - c
            sign[p], var[p] = (-1 if l & 1 else 1), (c - l) - lo
    return sign, var, c - lo + 1


def lift(s: np.ndarray, n: int):
    """(e, Q, L): the energy of every skew-symmetric completion of the node is e + z'Qz with z = (1, y_i, y_i y_j)
    over the L free signs, Q = A'A integer (the layout of sos_bound.structure)."""
    sign, var, L = variables(s)
    D = 1 + L + L * (L - 1) // 2
    ii, jj = np.triu_indices(L, 1)
    pair = np.zeros((L, L), np.int64)
    pair[ii, jj] = 1 + L + np.arange(len(ii))
    pair = pair + pair.T
    A = np.zeros((n - 1, D), np.int64)
    for k in range(1, n):
        sg = sign[: n - k] * sign[k:]
        a, b = var[: n - k], var[k:]
        col = np.where((a < 0) & (b < 0), 0, np.where(a < 0, 1 + b, np.where(b < 0, 1 + a, np.where(a == b, 0, pair[np.maximum(a, 0), np.maximum(b, 0)]))))
        np.add.at(A[k - 1], col, sg)
    active = np.abs(A[:, 1:]).sum(axis=1) > 0
    e = int((A[~active, 0] ** 2).sum())
    Aa = A[active]
    return e, Aa.T @ Aa, L


if __name__ == "__main__":
    if sys.argv[1] == "exact":
        t = table()
        for n in range(int(sys.argv[2]) | 1, int(sys.argv[3]) + 1, 2):
            t0 = time.perf_counter()
            e, nodes = exact(n, 10 ** 9, improve=True)
            p, pn = exact(n)
            print(f"N={n}: least skew-symmetric energy {e} (table {t[n]}, {'ok' if e == t[n] else 'DIFFERS'}); proof nodes {int(pn.sum())}, {time.perf_counter() - t0:.2f} s", flush=True)

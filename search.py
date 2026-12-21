"""Driver for the exhaustive search of the paper.

general_search(N): no binary sequence of length N has energy below the target value in data/best-known.json, so that
value, attained by the sequence stored with it, is the minimum. Progress is written to a file after every chunk, and a
rerun resumes from it, so a search interrupted by a lost session continues where it stopped.

The code in src/ is byte-identical to that of the paper's scaling series (N = 40-66; see MANIFEST.sha256). record(),
_locate() and _energy_rows() below are copied from the driver of the paper's runs; the only change is the on_chunk
progress hook.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

BEST = json.loads((ROOT / "data" / "best-known.json").read_text())
GENERAL_OPTIONS = json.loads((ROOT / "data" / "general-options.json").read_text())

GENERAL_RANGE = (40, 97)      # the kernel accepts N <= 97; the paper's searches are N = 40 .. 71


def best_known(N: int) -> dict:
    """The target energy at length N, with a sequence attaining it (as run lengths) and its source."""
    if str(N) not in BEST:
        raise ValueError(f"no target energy for N = {N} in data/best-known.json")
    return BEST[str(N)]


def general_search(N: int, out: str | None = None, best: int | None = None, on_chunk=None) -> dict:
    """Show that no sequence of length N has energy below `best` (default: the best known energy).

    Returns the progress record: `complete`, the totals (nodes, GPU seconds, hits) and `found`, which equals `best`
    when no better sequence exists; otherwise `found_seqs` holds the better sequences."""
    lo, hi = GENERAL_RANGE
    if not lo <= N <= hi:
        raise ValueError(f"the general search supports {lo} <= N <= {hi}")
    best = best_known(N)["E"] if best is None else int(best)
    out = out or f"general-N{N}.json"
    record(out, N=N, best=best, on_chunk=on_chunk, **GENERAL_OPTIONS)
    return json.loads(Path(out).read_text())


# ---- copied from the driver of the published general runs (on_chunk hook added) ----

def _energy_rows(S):
    """Exact energies of the rows of S (n x N, entries +-1)."""
    import numpy as np
    S = S.astype(np.int64); N = S.shape[1]
    return sum(((S[:, :N - k] * S[:, k:]).sum(1)) ** 2 for k in range(1, N))


def _locate(g, N: int, best: int, rows, d: int, kw: dict) -> dict:
    """A sequence with E < best inside the subtrees `rows` (depth d), known to hold one: halve the rows until one
    holds it, expand that row two levels, repeat; brute force once few signs are free."""
    import itertools
    import numpy as np
    pthr = g.estar_of(N, best)
    while N - 2 * d > 18:
        while len(rows) > 1:
            h = rows[:len(rows) // 2]
            rows = h if g.run(N, best, d, front=h, **kw)["found"] < best else rows[len(rows) // 2:]
        rows = g.expand(N, rows, d, d + 2, pthr); d += 2
        if len(rows) == 0:
            raise RuntimeError("hit lost while locating")
        rows = rows if g.run(N, best, d, front=rows, **kw)["found"] < best else None
        if rows is None:
            raise RuntimeError("hit lost after expansion")
    while len(rows) > 1:                       # one subtree before the brute force (else every row costs 2^F rows)
        h = rows[:len(rows) // 2]
        rows = h if g.run(N, best, d, front=h, **kw)["found"] < best else rows[len(rows) // 2:]
    out = []
    for r in rows:
        s = np.zeros(N, np.int64); s[:d] = r[:d]; s[N - 1 - np.arange(d)] = r[d:]
        F = N - 2 * d
        Y = np.array(list(itertools.product((1, -1), repeat=F)), np.int64)
        S = np.repeat(s[None], len(Y), 0); S[:, d:N - d] = Y
        E = _energy_rows(S); i = int(np.argmin(E))
        if E[i] < best:
            out.append({"E": int(E[i]), "seq": "".join("+" if x > 0 else "-" for x in S[i])})
    return min(out, key=lambda x: x["E"]) if out else {}


def record(out: str, N: int = 67, best: int = 241, d_root: int = 11, d: int = 15, chunk: int = 20000,
           module: str = "general_gpu3", done: list | None = None, totals: dict | None = None,
           max_chunks: int | None = None, chunks: list | None = None, on_chunk=None, **kw) -> dict:
    """The whole exact search for E < best: the lex-leader depth-d_root frontier in chunks of `chunk` roots, each
    expanded to depth d and searched on the card (persistent warps sized to this card's SMs). Progress is written to
    `out` after every chunk (done chunks, totals, hits with their sequences). When `out` already exists (a retry on a
    fresh VM, restored by runq's checkpoint) the run resumes from it, provided N, best, d_root, d, chunk, module, the
    kernel options and the sha256 of the root list all match; otherwise it refuses. A chunk with found < best is
    searched down to its sequence, whose energy is recomputed exactly on the processor (`E_cpu`). `max_chunks` stops
    after that many chunks in this call (for testing the resume path). `chunks` restricts the call to those chunk
    indices (one part of a search split across cards): its progress file records the chunk set, a resume refuses
    another set, and the search is complete only when `record_merge` finds the parts disjoint and covering."""
    import hashlib
    import importlib
    import threading
    import time
    import numpy as np
    import cupy as cp
    g = importlib.import_module(module)
    pthr = g.estar_of(N, best)
    sms = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
    kw = dict(kw); kw["persist"] = sms * kw.get("minb", 5)
    t0 = time.time()
    fr = g.frontier(N, d_root, pthr, sym=True)
    fr = fr[g.lex_leader(N, fr, d_root)]           # every orbit keeps a member (checked exhaustively at N = 20-26,
                                                   # depths 5-7, even and odd)
    nch = (len(fr) + chunk - 1) // chunk
    roots_sha = hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest()
    opts = {k: v for k, v in kw.items() if k != "persist"}
    cset = None if chunks is None else sorted({int(c) for c in chunks})
    if cset is not None and (not cset or cset[0] < 0 or cset[-1] >= nch):
        raise ValueError(f"chunks must lie in [0, {nch})")
    if Path(out).exists():                         # resume: same search or refuse
        old = json.loads(Path(out).read_text())
        want = {"N": N, "best": best, "d_root": d_root, "d": d, "chunk": chunk, "module": module,
                "roots_sha256": roots_sha, "opts": opts, "n_roots": len(fr), "chunk_set": cset}
        got = {k: old.get(k) for k in want}
        if got.get("module") is None and old.get("kw") is not None:      # progress files written before resume
            got["module"] = module
            got["opts"] = {k: v for k, v in old["kw"].items() if k != "persist"}
            got["roots_sha256"] = roots_sha if old.get("n_roots") == len(fr) else None
        bad = [k for k in want if json.dumps(got[k], sort_keys=True) != json.dumps(want[k], sort_keys=True)]
        if bad:
            raise ValueError(f"{out} is from another search (differs in {bad}); move it away to start afresh")
        done = set(old["done"]) | set(done or []); totals = old["totals"]
        print(json.dumps({"resumed": len(done), "of": nch}), flush=True)
    done = set(done or []); tot = dict(totals or {"nodes_below": 0, "box_calls": 0, "card_s": 0.0, "hits": 0,
                                                  "subtrees": 0, "found": best, "found_seqs": []})
    mine = range(nch) if cset is None else cset
    todo = [c for c in mine if c not in done]
    if max_chunks is not None:
        todo = todo[:max_chunks]
    pre = {}
    def prep(c):
        pre[c] = g.expand(N, fr[c * chunk:(c + 1) * chunk], d_root, d, pthr)
    th = threading.Thread(target=prep, args=(todo[0],)) if todo else None
    if th: th.start()
    for i, c in enumerate(todo):
        th.join(); e = pre.pop(c)
        if i + 1 < len(todo):
            th = threading.Thread(target=prep, args=(todo[i + 1],)); th.start()
        r = g.run(N, best, d, front=e, **kw)
        for k in ("nodes_below", "box_calls", "card_s", "hits"):
            tot[k] += r[k]
        tot["subtrees"] += len(e)
        if r["found"] < best:
            hit = _locate(g, N, best, e, d, kw); hit["chunk"] = c
            if hit.get("seq"):                       # exact energy on the processor
                x = [1 if ch == "+" else -1 for ch in hit["seq"]]
                hit["E_cpu"] = sum(sum(x[i] * x[i + k] for i in range(N - k)) ** 2 for k in range(1, N))
            tot["found_seqs"].append(hit); tot["found"] = min(tot["found"], r["found"])
        done.add(c)
        prog = {"N": N, "best": best, "estar": pthr, "d_root": d_root, "d": d, "chunk": chunk, "n_roots": len(fr),
                "module": module, "roots_sha256": roots_sha, "opts": opts,
                "n_chunks": nch, "chunk_set": cset, "done": sorted(done), "totals": tot, "kw": kw, "sms": sms,
                "wall_s": time.time() - t0, "complete": len(done) == nch,
                "part_complete": set(mine) <= done}
        Path(out).write_text(json.dumps(prog, indent=1))
        print(json.dumps({"chunk": c, "done": len(done), "of": nch, "found": tot["found"], "card_s": tot["card_s"],
                          "wall_s": round(time.time() - t0, 1)}), flush=True)
        if on_chunk is not None:                     # added for the notebook: progress after every chunk
            on_chunk(prog)
    return {"complete": len(done) == nch, "part_complete": set(mine) <= done, "chunk_set": cset,
            "found": tot["found"], "found_seqs": tot["found_seqs"], "card_h": tot["card_s"] / 3600}

# binary-autocorrelation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thearn/binary-autocorrelation/blob/main/search.ipynb)

The search code of record for the paper *Branch and bound with dual certificates for low autocorrelation binary
sequences, with the optimal sequences of lengths 67–71*. A binary sequence $s_0, \dots, s_{N-1} \in \{-1, 1\}$ has
energy $E = \sum_{k=1}^{N-1} C_k^2$, with $C_k = \sum_{i=0}^{N-1-k} s_i s_{i+k}$. The code runs two exhaustive
searches on a GPU:

| search | lengths | runs in the paper |
|---|---|---|
| general: minimum energy of binary sequences of length $N$ | $40 \le N \le 97$ | $N = 40$–71 |
| skew-symmetric: minimum energy of skew-symmetric sequences of odd length $N$ | odd $63 \le N \le 127$ | $N = 121$, 125 |

The kernels need an NVIDIA GPU of compute capability 8.0 or newer (Ampere or later); on Colab choose an L4 or A100
runtime, not the T4.

## Running it

Open `search.ipynb` in Colab with the badge above, choose an L4 or A100 runtime, set `N` and run the cells. A
progress bar shows the chunks (general) or parts (skew) done. Progress is saved after each one, and rerunning a cell
resumes.

On a machine with such a GPU, CUDA, CuPy, NumPy and gcc:

```python
import search
search.general_search(52)          # writes general-N52.json
search.skew_search(93)             # writes skew-N93/part-0000.json ... part-0059.json
```

Times on the GPUs of the paper: general $N = 52$ about 10 minutes and $N = 66$ about 1.6 hours (RTX PRO 6000; at
small $N$ most of it is the expansion on the processor); skew-symmetric $N = 121$ 13.6 hours and $N = 125$
13.2 hours (RTX 5070 Ti). A Colab GPU is several times slower.

## Contents

| path | what |
|---|---|
| `search.py` | the two drivers; `record()` is the driver of the paper's general runs, with a progress hook added |
| `src/general_gpu2.py`, `src/general_gpu3.py` | general search: frontier, symmetry leaders, expansion, and the CUDA kernel with the box and trellis certificates |
| `src/skew_bits.py`, `src/skew.py`, `src/skew_bb.c` | skew-symmetric search: CUDA kernel with the box certificate; frontier and tables (`skew_bb.c` is compiled with gcc on first use into `build/`) |
| `data/general-options.json` | the kernel options of the scaling series $N = 40$–66 |
| `data/best-known.json` | the target energy of each search, with a sequence attaining it |
| `data/skew-optima-pm2016.json` | skew-symmetric optima of Packebusch and Mertens (2016), read by `src/skew.py` |
| `MANIFEST.sha256` | hashes of `src/` and `data/` |

The general code is byte-identical to that of the paper's scaling series ($N = 40$–66), and the skew-symmetric
code to that of the $N = 121$ and $N = 125$ searches. The general searches at $N = 67$–71 ran earlier versions of the
same kernel; for example, the $N = 70$ search used the threshold from the energy modulo 4 only, so its threshold was
291 where this code uses 287.

The CUDA C++ kernels are compiled at run time and launched with CuPy. The soundness of every pruning test is proved in
Lean 4, in the development that is
[Palomar registry entry PALOMAR-2026-12-20-000063](https://palomar-registry.org/entry?id=PALOMAR-2026-12-20-000063&version=1).
The proofs cover the mathematics of the tests; that the kernels implement them as stated is checked by tests and
comparisons with independent programs, not by the proof assistant.

## Citation

T. Hearn, *Branch and bound with dual certificates for low autocorrelation binary sequences, with the optimal
sequences of lengths 67–71*, 2026.

## License

MIT; see `LICENSE`.

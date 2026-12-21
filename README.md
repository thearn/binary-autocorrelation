# binary-autocorrelation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thearn/binary-autocorrelation/blob/main/search.ipynb)

The search code of record for the paper *Branch and bound with dual certificates for low autocorrelation binary
sequences, with the optimal sequences of lengths 67–71*. A binary sequence $s_0, \dots, s_{N-1} \in \{-1, 1\}$ has
energy $E = \sum_{k=1}^{N-1} C_k^2$, with $C_k = \sum_{i=0}^{N-1-k} s_i s_{i+k}$. The code runs two exhaustive
searches on a GPU:

| search | lengths | what a complete run shows | runs in the paper |
|---|---|---|---|
| general | $40 \le N \le 97$ | no sequence of length $N$ has energy below the best known value | $N = 40$–71 |
| skew-symmetric | odd $63 \le N \le 127$ | no skew-symmetric sequence of length $N$ has energy below the best known skew-symmetric value | $N = 121$, 125 |

## Running it

Open `search.ipynb` in Colab with the badge above, choose a GPU runtime, set `N` and run the cells. A progress bar
shows the chunks (general) or parts (skew) done. Progress is saved after each one, and a rerun resumes; set
`SAVE_TO_DRIVE = True` to keep it across Colab sessions.

On a machine with an NVIDIA GPU, CUDA, CuPy, NumPy and gcc:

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
| `search.py` | the two drivers; `record()` is the driver of the published general runs, with a progress hook added |
| `src/general_gpu2.py`, `src/general_gpu3.py` | general search: frontier, symmetry leaders, expansion, and the CUDA kernel with the box and trellis certificates |
| `src/skew_bits.py`, `src/skew.py`, `src/skew_bb.c` | skew-symmetric search: CUDA kernel with the box certificate; frontier and tables (`skew_bb.c` is compiled with gcc on first use into `build/`) |
| `data/general-options.json` | the kernel options of the published general runs |
| `data/best-known.json` | best known energies with one sequence each (general $N = 4$–222, skew-symmetric odd $N = 5$–127) and their sources |
| `data/skew-optima-pm2016.json` | skew-symmetric optima of Packebusch and Mertens (2016), read by `src/skew.py` |
| `MANIFEST.sha256` | hashes of `src/` and `data/`; the files in `src/` are byte-identical to those of the published runs |

The CUDA C++ kernels are compiled at run time and launched with CuPy. The soundness of every pruning test is proved in
Lean 4 (Palomar registry entry PALOMAR-2026-12-20-000063).

## Citation

T. Hearn, *Branch and bound with dual certificates for low autocorrelation binary sequences, with the optimal
sequences of lengths 67–71*, 2026.

## License

MIT; see `LICENSE`.

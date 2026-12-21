# binary-autocorrelation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thearn/binary-autocorrelation/blob/main/search.ipynb)

The search code of record for the paper *Branch and bound with dual certificates for low autocorrelation binary
sequences, with the optimal sequences of lengths 67–71*. A binary sequence $s_0, \dots, s_{N-1} \in \{-1, 1\}$ has
energy $E = \sum_{k=1}^{N-1} C_k^2$, with $C_k = \sum_{i=0}^{N-1-k} s_i s_{i+k}$. The code runs an exhaustive search
on a GPU that determines the minimum energy at length $N$, for $40 \le N \le 97$; the paper reports $N = 40$–71.

The kernels need an NVIDIA GPU of compute capability 8.0 or newer (Ampere or later); on Colab choose an L4 or A100
runtime, not the T4.

## Running it

Open `search.ipynb` in Colab with the badge above, choose an L4 or A100 runtime, set `N` and run the cells. A
progress bar shows the chunks done. Progress is saved after each chunk, and rerunning the cell resumes.

On a machine with such a GPU, CUDA, CuPy and NumPy:

```python
import search
search.general_search(52)          # writes general-N52.json
```

Times on the GPU of the paper (RTX PRO 6000): about 10 minutes at $N = 52$ and about 1.6 hours at $N = 66$; at
small $N$ most of the time is the expansion on the processor. A Colab GPU is several times slower.

## Contents

| path | what |
|---|---|
| `search.py` | the driver; `record()` is the driver of the paper's runs, with a progress hook added |
| `src/general_gpu2.py`, `src/general_gpu3.py` | frontier, symmetry leaders, expansion, and the CUDA kernel with the box and trellis certificates |
| `data/general-options.json` | the kernel options of the scaling series $N = 40$–66 |
| `data/best-known.json` | the target energy of each search ($N = 4$–222), with a sequence attaining it |
| `MANIFEST.sha256` | hashes of `src/` and `data/` |

The code is byte-identical to that of the paper's scaling series ($N = 40$–66). The searches at $N = 67$–71 ran
earlier versions of the same kernel; for example, the $N = 70$ search used the threshold from the energy modulo 4
only, so its threshold was 291 where this code uses 287.

The CUDA C++ kernel is compiled at run time and launched with CuPy. The soundness of every pruning test is proved in
Lean 4, in the development that is
[Palomar registry entry PALOMAR-2026-12-20-000063](https://palomar-registry.org/entry?id=PALOMAR-2026-12-20-000063&version=1).
The proofs cover the mathematics of the tests; that the kernel implements them as stated is checked by tests and
comparisons with independent programs, not by the proof assistant.

## Citation

T. Hearn, *Branch and bound with dual certificates for low autocorrelation binary sequences, with the optimal
sequences of lengths 67–71*, 2026.

## License

MIT; see `LICENSE`.

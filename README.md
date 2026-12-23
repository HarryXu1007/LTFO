# Influence minimization under linear threshold diffusion

Reproduction code for *Approximation Gaps and Path Ownership for Large-Scale Influence Minimization under Linear Threshold Diffusion*. The programs select blockers, evaluate expected influence decrease (EID) and aggregate the measurements behind the main experiments. All commands run from the repository root.

## Quick start

Use a 64-bit machine, Python 3.9+ with the standard library (including `lzma`), and a C++17 compiler supporting `unsigned __int128`. The original experiments used GCC 13.4 on Linux and Clang 23.1 with LLVM-MinGW on Windows. Choose the compiler with `--cxx clang++` or `CXX`. On Windows, use `python` in place of `python3` if needed.

~~~sh
python3 data/prepare.py EEC
python3 build.py
python3 run.py EEC --group 1 --repeat 1
python3 summarize.py
python3 sweep/run.py EEC 20 1 --smoke
~~~

The build runs the AdvancedGreedy self-test. The third command uses the paper's sample counts for one fixed-budget case. Open `work/fixed/EEC/g1/r1/main/results.csv`. The reference EIDs, rounded to six decimals, are 342.347063 for NGrd, 342.584669 for FGrd and 339.075503 for LTFO. The two NGrd rows use different sampling implementations. A one-case summary is marked partial. The last command checks all four budget-sweep methods at reduced counts and writes only to `work/sweep/smoke/`.

## Networks and seed sets

[Stanford Network Analysis Project (SNAP)](https://snap.stanford.edu/data/) provides the original networks. Follow the links for dataset-specific citations and terms. [graphs.json](data/graphs.json) records the original download URLs, byte counts and SHA-256 checksums for both the compressed sources and the processed graphs.

| ID | SNAP network | Vertices | Directed edges | FGrd divisor |
|---|---|---:|---:|---:|
| EEC | [email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html) | 1,005 | 24,929 | 4 |
| FB | [ego-Facebook](https://snap.stanford.edu/data/ego-Facebook.html) | 4,039 | 176,468 | 4 |
| EE | [email-EuAll](https://snap.stanford.edu/data/email-EuAll.html) | 265,214 | 418,956 | 16 |
| EP | [soc-Epinions1](https://snap.stanford.edu/data/soc-Epinions1.html) | 75,879 | 508,837 | 8 |
| TW | [ego-Twitter](https://snap.stanford.edu/data/ego-Twitter.html) | 81,306 | 1,768,135 | 4 |
| SF | [web-Stanford](https://snap.stanford.edu/data/web-Stanford.html) | 281,903 | 2,312,497 | 8 |
| YT | [com-Youtube](https://snap.stanford.edu/data/com-Youtube.html) | 1,134,890 | 5,975,248 | 8 |
| PK | [soc-Pokec](https://snap.stanford.edu/data/soc-Pokec.html) | 1,632,803 | 30,622,564 | 4 |

`python3 data/prepare.py PK` prepares Pokec alone. Omit the IDs to prepare all eight networks. The script checks existing outputs, unpacks local `data/*.xz` files where present and otherwise downloads the corresponding SNAP edge lists. The eight weighted files take about 1.40 GB together. Allow extra space for the input cache and temporary files.

To work offline, place the original gzip files under their original filenames in `work/raw/` and add `--offline`. To rebuild even bundled graphs from source, use a fresh destination, for example `python3 data/prepare.py EEC --from-raw --out work/rebuilt`. A checksum failure stops the script. Keep the original edge order and line endings.

Preprocessing removes self-loops, adds reverse edges on FB and YT, merges duplicate edges on TW and sorts unique edges on EP. IDs follow first appearance, except on PK where the original IDs are shifted down by one. Each `work/graphs/ID.txt` starts with `n m` and lists `source target weight`. Each edge entering a vertex has weight one divided by its processed in-degree. Blocking leaves weights unchanged.

[inputs/seeds](inputs/seeds) contains five actual sets of ten initial spreaders per network in processed vertex IDs. Each set was drawn from the 200 highest-outdegree vertices. The suffix in `EEC_1.txt` denotes the group. Repeats vary the random streams while keeping those vertices fixed.

## Fixed budget · Sections 7.2–7.4

~~~sh
python3 data/prepare.py
python3 run.py ALL
python3 summarize.py
~~~

There are 15 paired runs per network at a budget of 100 blockers. To run a subset, replace `ALL` with one ID and optionally pass `--group 1` through `--group 5`, `--repeat 1` through `--repeat 3` or one of the suites below.

| Suite | Comparison | Summary in `work/fixed/` |
|---|---|---|
| `--suite main` | NGrd, FGrd and LTFO with their configured sample counts | `main.csv` for Figure 4 and the FGrd vs. LTFO comparison |
| `--suite shared` | FGrd and LTFO select from the same paths | `selection_share.csv` for selector time as a percentage of total running time |
| `--suite ablation` | RawScore and LTFO select from the same paths | `ablation.csv` for EID gains, time overhead and duplicate credit |

`pairs.csv` retains the paired measurements. Under each `ID/gN/rN/suite/`, inspect `calibration.csv`, `blockers.csv` and `results.csv` for budgets, selected IDs, EID, approximate 95% intervals and timings. The intervals reflect evaluation uncertainty for fixed outputs. Each pair shares five million fresh evaluation attempts independent of selection and calibration.

[settings.json](inputs/settings.json) preserves the tuned divisors and the original EEC group 1 main calibration streams. A pilot LTFO set uses 20,000 attempts. Independent validation on 50,000 attempts gives the lower confidence bound on optimal EID. NGrd resamples each round. FGrd uses a fixed pool of `ceil(T0/d)` attempts, so the guarantee for the full `T0` does not apply. LTFO uses `Q` attempts calibrated for singleton scores. Failed attempts count. Shared-pool controls use their own calibration and the LTFO-sized pool.

## Blocker budgets · Section 7.5

The sweep uses seed group 1, three repeats and four methods in the order NGrd, AG, FGrd, LTFO. AG samples 10,000 forward LT worlds per round and uses no pilot. Run `python3 sweep/run.py EEC 20 1` for one paper case. Append `--calibrate-only` to check the budgets before a large job. The following Bash loop runs all 45 cases after data preparation and compilation.

~~~bash
set -e
for graph in EEC TW PK
do
  for b in 20 40 60 80 100
  do
    for r in 1 2 3
    do
      python3 sweep/run.py "$graph" "$b" "$r"
    done
  done
done
python3 sweep/run.py --summary
~~~

Only complete triples enter `work/sweep/figure5.csv`. Completed PK triples also produce `work/sweep/table6.csv`. The sweep uses ratios of median times. Individual PK cases can take hours. Start with one and check memory use before running concurrent jobs.

## Measurement and reruns

- Fixed-budget speedups are medians of paired baseline-to-method time ratios. On EEC and FB, the NGrd comparison uses linear sampling for FGrd and cumulative probabilities for LTFO. The driver checks that both NGrd implementations select identical blockers. Positive `kappa = 1 - EID(method)/EID(baseline)` means the method has lower EID.
- Running time (`training_ms` in fixed runs, `running_ms` in the sweep) includes sampling, indexing as needed, selection and cleanup. Graph loading, pilot calibration, independent evaluation and file output are separate. `median_with_pilot` adds calibration to both times and omits group 1 of EEC, FB and EE to match the available original pilot timings. The shared-pool percentage divides summed selection time by summed running time, charging each selector the full common pool cost.
- Each program uses one thread. The original main runs used Windows for EEC, FB and EE and Linux for the other networks. Some greedy jobs overlapped on PK. Hardware, system load, compilers and standard libraries can change measured times or random draws.
- Completed jobs are skipped. Use a fresh `--out-dir` for a new experiment and pass the same directory to its summary command. For a partial fixed run, inspect its folder before retrying. Keep smoke tests and paper runs separate.

## Algorithm references

The fixed-pool greedy baseline follows the LT blocking approach of [Sun, Rui and Chen](https://arxiv.org/abs/2209.00892). The [AdvancedGreedy implementation](sweep/src/AdvancedGreedyLT.hpp) adapts the approach of [Xie et al.](https://arxiv.org/abs/2312.17488) to LT live-edge forests. The main selection routines are in [algorithms.hpp](src/algorithms.hpp) and the sampling routines in [sampling.hpp](src/sampling.hpp).

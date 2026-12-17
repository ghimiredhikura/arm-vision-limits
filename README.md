# Concurrent Vision on ARM Edge Devices

This project measures how vision services share resources on five ARM edge boards. Matched solo and concurrent tests of tracking by detection and semantic segmentation show how input rate, runtime, operating system, and CPU or GPU placement affect deadline delivery, output quality, and worker memory. Multi-camera replays measure how capture timing and buffering affect stream capacity.

## Quick start

Set up a Python 3.12 environment using the [setup guide](docs/setup.md), then run this command from the repository root.

~~~sh
python scripts/run_analysis.py
~~~

The script checks the measurements and generates plots, tables, and replay summaries in `outputs/`. It runs offline on a CPU.

## Representative result

Of 36 reserved cases on Jetson Nano and AGX Orin, 20 passed the 120-second reference runs, with at least 99% on-time delivery and 95% of solo quality per service, and no more than 256 MiB of peak worker RSS. Both solo checks and targeted probes found all 20. The probes found more feasible cases than the other co-run rules at similar co-run cost.

| Decision rule | Feasible cases found | False approvals | Undecided | Mean added co-run time (s) |
| --- | ---: | ---: | ---: | ---: |
| Solo checks | 20 | 1 | 0 | 0.0 |
| Spread across the grid | 10 | 0 | 12 | 100.3 |
| Rate coverage only | 16 | 0 | 8 | 100.3 |
| Targeted co-runs | 20 | 2 | 8 | 100.3 |

Co-run time is per board and input block. The matched short solo controls took 265.6 seconds on average.

![Rate-pair decision outcomes for regular frame arrivals and bursty tracking arrivals](https://github.com/ghimiredhikura/arm-edge-concurrent-vision/releases/download/v1.0.0/profiling-decisions.png)

## Repository layout

- [data/](data/) contains the benchmark measurements and test configurations, grouped by experiment.
- [scripts/](scripts/) contains the analysis command, metric calculations, and plotting code.
- [docs/setup.md](docs/setup.md) describes the environment, input data, and outputs.

## Citation and license

Please cite this project using [CITATION.cff](CITATION.cff) if you use the code or measurements.

The code and documentation use the [MIT License](LICENSE). The benchmark data use [CC BY 4.0](LICENSE-DATA.md).

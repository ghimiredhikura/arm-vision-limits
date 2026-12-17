# Set up the analysis

## Set up Python

Create a virtual environment with Python 3.12 from the repository root.

~~~sh
python -m venv .venv
~~~

Activate it with the command for your shell.

| Shell | Activation |
| --- | --- |
| macOS or Linux | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

Install the analysis dependency.

~~~sh
python -m pip install -r requirements.txt
~~~

On Windows, `.venv\Scripts\python.exe` can invoke the environment's Python directly. Run `python scripts/run_analysis.py` once setup is complete.

## Benchmark inputs

The analysis replays the supplied measurements and runs on a workstation CPU with the files under `data/`.

| Input | Coverage |
| --- | --- |
| [Platforms](../data/platforms.csv) and [runtimes](../data/runtimes.csv) | Boards, OS versions, power modes, runtime versions, and task coverage. |
| [Co-location](../data/co-location/) | Matched solo and concurrent trials, runtime comparisons, and Jetson CPU/GPU placement. |
| [OS crossover](../data/os-crossover/) | Six Pi 4B boots across two operating systems. |
| [Camera streams](../data/camera-streams/) | Stream capacity, synchronized and staggered capture, and software pacing. |
| [Rate-pair profiling](../data/rate-pair-profiling/) | Calibration measurements, short probes, and 120-second validation runs. |
| [Memory](../data/memory/) | Orin resident-memory traces and trace-retention measurements. |

## Generated outputs

The analysis writes six PDF plots, a PNG of the profiling decisions, seven CSV tables, a Markdown table summary, and the supporting measurement checks to `outputs/`. To choose another directory, run `python scripts/run_analysis.py --output path/to/outputs`.

The analysis was tested with Python 3.12 and Matplotlib 3.10.8.

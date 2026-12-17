"""Render the benchmark charts from the study settings and measurements."""

from collections import defaultdict
from itertools import accumulate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from benchmark_metrics import BOARDS, POLICIES, RSS_LIMIT, csv_rows, read_json, require, sum_profile


COLORS = {"ink": "#233349", "blue": "#286E99", "green": "#397C70", "amber": "#BE672F",
          "grid": "#CFD9E3", "grey": "#E3E8EF"}
RESULT_STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 9, "text.color": COLORS["ink"],
                     "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"],
                     "ytick.color": COLORS["ink"], "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42}


def plot_crossover(boots, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.16, 2.45), layout="constrained")
    images = ("Raspberry Pi OS", "Ubuntu")
    for index, image in enumerate(images):
        group = sorted((row for row in boots if row["image"] == image), key=lambda row: row["session"])
        color = COLORS["blue"] if index == 0 else COLORS["amber"]
        for ax in (left, right):
            ax.axvspan(index - 0.42, index + 0.42, facecolor=color, alpha=0.09, linewidth=0, zorder=0)
        x = [index - 0.17, index, index + 0.17]
        left.scatter(x, [boot["miss_pp"] for boot in group], color=color, s=31, zorder=3)
        for offset, boot in zip(x, group):
            right.plot([offset, offset], [boot["pss"], boot["rss"]], color=color, alpha=0.24, linewidth=1)
        right.scatter(x, [boot["rss"] for boot in group], color=color, s=31, zorder=3)
        right.scatter(x, [boot["pss"] for boot in group], facecolors="white", edgecolors=color, s=31, zorder=3)
    left.set(ylabel="Extra tracking deadline misses\n(percentage points)",
             ylim=(-0.55, 10), yticks=(0, 2, 4, 6, 8, 10))
    right.set(ylabel="Peak worker memory (MiB)", ylim=(164, 332), yticks=(180, 220, 256, 300, 330))
    left.set_title("(a)", loc="left", fontsize=8)
    right.set_title("(b)", loc="left", fontsize=8)
    right.axhline(RSS_LIMIT, color=COLORS["ink"], linewidth=0.8, linestyle="--")
    right.text(1.37, 260, "256 MiB ceiling", ha="right", va="bottom", fontsize=7)
    right.scatter([], [], color=COLORS["ink"], s=23, label="Summed resident memory (RSS)")
    right.scatter([], [], facecolors="white", edgecolors=COLORS["ink"], s=23, label="Proportional memory (PSS)")
    right.legend(loc="upper left", frameon=False, handletextpad=0.35, fontsize=7)
    for ax in (left, right):
        ax.set(xticks=[0, 1], xticklabels=images, xlim=(-0.42, 1.42))
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, alpha=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    fig.savefig(output / "pi4b-os-crossover.pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def plot_camera(camera, output):
    sizes = {"nano": (3, 4), "xavier": (3, 4, 6, 8, 12), "orin": (8, 9, 10, 11, 12)}
    rows = (("litert", "staggered"), ("litert", "synchronized"),
            ("tensorrt", "staggered"), ("tensorrt", "synchronized"))
    cells = {"all": "#B6DBD0", "some": "#E1F0EB", "memory": "#F7E4C8",
             "service": "#E8EDF2", "blank": "#F8F9FB"}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.53), gridspec_kw={"width_ratios": [2, 5, 5]})
    fig.subplots_adjust(left=0.16, right=0.994, top=0.81, bottom=0.32, wspace=0.13)
    for ax, (board, name) in zip(axes, BOARDS.items()):
        for i, count in enumerate(sizes[board]):
            for j, (engine, arrival) in enumerate(rows):
                windows = camera.get((board, count, engine, arrival), [])
                length = len(windows)
                good = sum(window[0] for window in windows)
                full = sum(window[1] for window in windows)
                if length == 0:
                    kind, summary = "blank", "–"
                else:
                    kind = "all" if full == length else "some" if full else "memory" if good else "service"
                    summary = f"{good}/{length}\n{full}/{length}"
                ax.add_patch(Rectangle((i - 0.47, j - 0.43), 0.94, 0.86, facecolor=cells[kind],
                                       edgecolor="white", linewidth=0.5))
                ax.text(i, j, summary, ha="center", va="center", fontsize=7.6, linespacing=1.22)
        ax.set(xlim=(-0.52, len(sizes[board]) - 0.47), ylim=(3.5, -0.5),
               xticks=range(len(sizes[board])), xticklabels=sizes[board], yticks=range(len(rows)),
               yticklabels=["CPU, staggered", "CPU, synchronized", "GPU, staggered", "GPU, synchronized"]
               if board == "nano" else [""] * len(rows), title=name)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.57, 0.25, "Number of camera streams (3 fps each)", ha="center", fontsize=8)
    fig.text(0.5, 0.16, "Passes / tested windows. Upper count meets deadline and quality targets.",
             ha="center", fontsize=7.3)
    fig.text(0.5, 0.105, "Lower count also meets the 256 MiB worker memory limit.     – = Untested",
             ha="center", fontsize=7.3)
    handles = [Patch(facecolor=cells[key], label=label) for key, label in
               (("all", "All windows pass"), ("some", "Some windows pass"),
                ("memory", "Memory limit blocks a pass"), ("service", "Every window misses a service target"))]
    fig.legend(handles=handles, frameon=False, ncols=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.006), fontsize=7.0, handlelength=1.25,
               handletextpad=0.35, columnspacing=0.9)
    fig.savefig(output / "camera-capacity.pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def plot_profiling(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.49), sharey=True)
    fig.subplots_adjust(left=0.23, right=0.99, top=0.875, bottom=0.30, wspace=0.25)
    styles = (("valid_approvals", "Correct approval", COLORS["green"], ""),
              ("correct_rejections", "Correct rejection", COLORS["blue"], ""),
              ("false_approvals", "False approval", COLORS["amber"], ""),
              ("false_rejections", "False rejection", "#B94A50", "///"),
              ("deferrals", "Undecided", COLORS["grey"], ""))
    panels = (("periodic", "Regular frame arrivals", 24), ("burst", "Bursty tracking arrivals", 12))
    for ax, (arrival, title, maximum) in zip(axes, panels):
        for i, policy in enumerate(POLICIES):
            stats = sum_profile(rows, policy, 0 if i < 2 else 120, arrival)
            start = 0
            for field, _, color, hatch in styles:
                amount = stats[field]
                if amount > 0:
                    ax.barh(i, amount, left=start, height=0.62, color=color,
                            edgecolor="white", linewidth=0.4, hatch=hatch, zorder=3)
                    if amount >= 4 or (field == "false_approvals" and amount >= 1):
                        label = f"{amount:g}" if amount.is_integer() else f"{amount:.1f}"
                        ax.text(start + amount / 2, i, label, va="center", ha="center", fontsize=7.2,
                                color=COLORS["ink"] if field == "deferrals" else "white", zorder=4)
                start += amount
        ax.set(xlim=(0, maximum), xticks=range(0, maximum + 1, 6 if maximum == 24 else 3),
               yticks=range(len(POLICIES)), yticklabels=list(POLICIES.values()), ylim=(len(POLICIES) - 0.5, -0.5),
               title=title, xlabel="Number of rate-pair decisions")
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=4)
        ax.xaxis.grid(color=COLORS["grid"], lw=0.6)
    axes[1].tick_params(axis="y", labelleft=False)
    handles = [Patch(facecolor=color, label=label, hatch=hatch, edgecolor="white")
               for _, label, color, hatch in styles]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.51, 0.045), ncols=5,
               frameon=False, fontsize=7.1, handlelength=1.25, handletextpad=0.4, columnspacing=0.8)
    fig.savefig(output / "profiling-decisions.pdf", bbox_inches="tight", pad_inches=0)
    fig.savefig(output / "profiling-decisions.png", dpi=220, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


METHOD_INK, METHOD_GREY = "#233349", "#C9D5DF"
METHOD_TRACK, METHOD_SEG = "#276E98", "#3A7C70"


def draw_schedule(ax):
    """Show the release rule for two services at one measured rate."""
    rate = 6
    frame_indices = range(6)
    regular = [index / rate * 1e3 for index in frame_indices]
    burst = [(2 * (index // 2) + (index % 2) * 0.35) / rate * 1e3 for index in frame_indices]
    phased = [time + 45 for time in regular]
    rows = [(3.5, regular, METHOD_TRACK, "Tracking"), (2.5, regular, METHOD_SEG, "Segmentation"),
            (1.0, burst, METHOD_TRACK, "Tracking"), (0.0, phased, METHOD_SEG, "Segmentation")]
    for y, releases, color, label in rows:
        ax.hlines(y, 0, 900, color=METHOD_GREY, lw=0.7, zorder=1)
        ax.vlines(releases, y - 0.22, y + 0.22, color=color, lw=1.6, zorder=2)
        ax.text(-28, y, label, ha="right", va="center", fontsize=7.6)
    ax.text(0, 4.07, "Regular arrivals for both services", fontsize=8.2, weight="normal")
    ax.text(0, 1.62, "Bursty tracking, delayed segmentation", fontsize=8.2, weight="normal")
    ax.set(xlim=(-6, 900), ylim=(-0.62, 4.42), xticks=(0, 200, 400, 600, 800),
           yticks=[], xlabel="Frame arrival time (ms)")
    ax.set_title("(a)", loc="left", fontsize=8)
    ax.xaxis.grid(color=METHOD_GREY, linestyle=":", linewidth=0.55)
    ax.spines["left"].set_visible(False)


def draw_pairs(ax, lock):
    """Read the candidate and held-out cells from the frozen policy."""
    candidates = {tuple(pair) for pair in lock["candidates"]}
    references = {tuple(pair) for pair in lock["queries"]}
    if len(candidates) != 10 or len(references) != 6 or candidates & references:
        raise ValueError("Expected ten candidate co-runs and six held-out rate pairs")
    for tracking, segmentation in sorted(candidates | references):
        reference = (tracking, segmentation) in references
        color = "#F6E5CD" if reference else "#D9EAF2"
        ax.add_patch(Rectangle((tracking - 0.46, segmentation - 0.42), 0.92, 0.84,
                               facecolor=color, edgecolor="none"))
        ax.text(tracking, segmentation, "Validation" if reference else "Short test",
                va="center", ha="center", fontsize=7.9)
    ax.set(xlim=(-0.51, 3.51), ylim=(-0.48, 3.48), xticks=range(4), yticks=range(4),
           xticklabels=range(1, 5), yticklabels=range(1, 5), xlabel="Tracking rate rank (1 = lowest, 4 = highest)",
           ylabel="Segmentation rate rank")
    ax.set_title("(b)", loc="left", fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=3)


def plot_methods_design(lock, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": METHOD_INK,
                         "axes.labelcolor": METHOD_INK, "axes.titlesize": 9, "axes.titlepad": 7,
                         "xtick.color": METHOD_INK, "ytick.color": METHOD_INK, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.23), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=0.117, right=0.995, top=0.9, bottom=0.155, wspace=0.25)
    draw_schedule(axes[0])
    draw_pairs(axes[1], lock)
    fig.savefig(output / "methods-design.pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


RATE_INK, RATE_MUTED, RATE_GRID = "#1c3044", "#40586d", "#d2dee5"
RATE_BLUE, RATE_TEAL, RATE_AMBER = "#276e98", "#33756a", "#a24b25"
RATE_BLUE_WASH, RATE_AMBER_WASH = "#edf5fa", "#fbefe7"
PROBE = (18.0, 19.5)
PAIRS = ((18.0, 15.0), (18.0, 18.0))


def read_example(profiling_dir):
    """Use the audited windows and feasibility criteria from the same comparison."""
    policy = read_json(profiling_dir / "locked-policy.json")
    orin = profiling_dir / "orin"
    probe_rows = read_json(orin / "probe-session-a-verified.json")
    same_rows = read_json(orin / "reference-session-a-verified.json")
    other_rows = read_json(orin / "reference-session-b-verified.json")

    def at_rate(rows, pair):
        return next(row for row in rows if tuple(row["rates"]) == pair)

    probe = at_rate(probe_rows, PROBE)
    same = [at_rate(same_rows, pair) for pair in PAIRS]
    other = [at_rate(other_rows, pair) for pair in PAIRS]
    qos = policy["qos"]
    limit = qos["worker_rss_limit_mib"]
    for row in [probe, *same, *other]:
        if row["status"] != "complete":
            raise ValueError("The example requires completed runs.")
        for service in ("tracking", "segmentation"):
            on_time = row["streams"][service]["fraction"]
            quality = row["relative_quality"][service]
            if on_time < qos["min_delivered_on_time"] or quality < qos["min_relative_timed_quality"]:
                raise ValueError("A selected run failed the deadline or quality target.")

    probe_rss = probe["peak_rss_mib"]
    same_rss = [row["peak_rss_mib"] for row in same]
    other_rss = [row["peak_rss_mib"] for row in other]
    if not (probe_rss <= limit < min(same_rss) and max(other_rss) <= limit):
        raise ValueError("The memory outcomes do not match the illustrated decisions.")

    return policy, probe_rss, same_rss, other_rss


def draw_probe(ax, policy, rss):
    rates = policy["board_settings"]["orin"]["rates"]
    low = rates[0] - 0.36
    ax.set(xlim=(low, rates[-1] + 0.27), ylim=(low, rates[-1] + 0.86),
           xticks=rates, yticks=rates, xticklabels=[f"{r:g}" for r in rates],
           yticklabels=[f"{r:g}" for r in rates], xlabel="Tracking input rate (fps)",
           ylabel="Segmentation input rate (fps)")
    ax.add_patch(Rectangle((low, low), PROBE[0] - low, PROBE[1] - low,
                           color=RATE_BLUE_WASH, ec="none", zorder=0))
    ax.grid(color=RATE_GRID, lw=0.55, alpha=0.76)
    ax.plot([low, PROBE[0], PROBE[0]], [PROBE[1], PROBE[1], low], color=RATE_BLUE,
            lw=0.85, ls=(0, (3, 3)), alpha=0.8)
    ax.text(15.12, 17.34, "Approval\nsupported", fontsize=8.7,
            fontweight="bold", color=RATE_BLUE, va="center")
    ax.scatter(*PROBE, marker="D", s=43, c=RATE_BLUE, edgecolors="white", lw=0.7, zorder=4)
    ax.annotate(f"{policy['probe_duration_s']} s probe passed  ·  {rss:.2f} MiB",
                xy=PROBE, xytext=(14.77, 20.01),
                va="center", color=RATE_INK, fontsize=8.0)
    for number, pair in enumerate(PAIRS, 1):
        ax.scatter(*pair, s=119, facecolors="white", edgecolors=RATE_BLUE, linewidths=1.0, zorder=4)
        ax.text(*pair, str(number), ha="center", va="center", color=RATE_BLUE,
                fontsize=7.2, fontweight="bold", zorder=5)
    ax.set_title("(a) Infer from a short probe", loc="left", y=1.10)


def draw_references(ax, policy, same, other):
    limit = policy["qos"]["worker_rss_limit_mib"]
    ax.set(xlim=(225, 266.5), ylim=(-0.58, 1.49), yticks=(1, 0),
           yticklabels=[f"{n}   {x:g} / {y:g}" for n, (x, y) in enumerate(PAIRS, 1)],
           xlabel="Peak worker RSS (MiB)", xticks=(230, 240, 250, 260))
    for label in ax.get_yticklabels():
        label.set_color(RATE_BLUE)
        label.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvspan(limit, 266.5, color=RATE_AMBER_WASH, zorder=0)
    ax.grid(axis="x", lw=0.55, color=RATE_GRID, alpha=0.76)
    ax.axvline(limit, color=RATE_AMBER, lw=1.0, ls=(0, (3, 3)))
    ax.text(limit - 0.7, 1.30, f"{limit} MiB limit", ha="right", va="center",
            color=RATE_AMBER, fontsize=8.1, fontweight="bold")
    for row, over, within in zip((1, 0), same, other, strict=True):
        ax.hlines(row, within, over, color=RATE_GRID, lw=1.1, zorder=1)
        ax.scatter(within, row, color=RATE_TEAL, marker="o", s=34, zorder=3)
        ax.scatter(over, row, color=RATE_AMBER, marker="D", s=35, zorder=3)
        ax.annotate(f"{within:.2f}", (within, row), xytext=(0, 6), textcoords="offset points",
                    ha="center", color=RATE_TEAL, fontsize=8.1)
        ax.annotate(f"{over:.2f}", (over, row), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", color=RATE_AMBER, fontsize=8.1, fontweight="bold")

    handles = [
        Line2D([], [], marker="D", ls="", color=RATE_AMBER, label="Probe's input block", ms=4.5),
        Line2D([], [], marker="o", ls="", color=RATE_TEAL, label="Other periodic block", ms=4.5),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
              fontsize=7.8, frameon=False, borderaxespad=0, labelspacing=0.25,
              handletextpad=0.35, handlelength=1.0)
    ax.text(0, 1.035, "Tracking / segmentation (fps)", transform=ax.transAxes,
            ha="left", va="center", fontsize=8.0, color=RATE_MUTED)
    ax.set_title(f"(b) Validate in {policy['reference_duration_s']} s tests", loc="left", y=1.10)


def plot_rate_pair_validation(folder, output):
    policy, probe, same, other = read_example(folder)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "text.color": RATE_INK,
        "axes.labelcolor": RATE_INK,
        "axes.edgecolor": RATE_MUTED,
        "axes.linewidth": 0.7,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.titlepad": 0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": RATE_INK,
        "ytick.color": RATE_INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1, 1.14]})
    fig.subplots_adjust(left=0.092, right=0.993, top=0.815, bottom=0.167, wspace=0.38)
    draw_probe(axes[0], policy, probe)
    draw_references(axes[1], policy, same, other)
    fig.savefig(output / "rate-pair-validation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


BUDGET = RSS_LIMIT
PROBE_SECONDS = 32
SEGMENTATION_RATES = (15, 18, 19.5)
BLOCKS = ("session-a", "session-b")
TRACE_INK, TRACE_MUTED, TRACE_GRID = "#1c3044", "#40586d", "#d5dfe6"
TRACE_COLORS = ("#276e98", "#33756a", "#584482")
TRACE_STYLES = ("-", (0, (4, 1.7)), (0, (1.25, 1.6)))


def load_traces(folder):
    """Calculate running peaks from measured RSS samples."""
    samples = defaultdict(list)
    for row in csv_rows(folder / "samples.csv"):
        key = row["block"], float(row["segmentation_fps"])
        samples[key].append((float(row["elapsed_s"]), int(row["rss_kib"]) / 1024))
    require(set(samples) == {(block, rate) for block in BLOCKS for rate in SEGMENTATION_RATES},
            "Expected six periodic RSS traces")
    traces = {}
    for key, series in samples.items():
        times, rss = zip(*series)
        require(0 <= times[0] <= PROBE_SECONDS < times[-1]
                and all(a < b for a, b in zip(times, times[1:]))
                and min(rss) >= 0, f"Invalid RSS samples for {key}")
        traces[key] = times, list(accumulate(rss, max))
    return traces


def plot_orin_duration(traces, trace_windows, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "text.color": TRACE_INK,
        "axes.labelcolor": TRACE_INK,
        "axes.edgecolor": TRACE_MUTED,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TRACE_INK,
        "ytick.color": TRACE_INK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
    })
    fig, (ax, logging_ax) = plt.subplots(1, 2, figsize=(7.16, 2.48), layout="constrained",
                                        sharey=True)
    ax.set_title("(a) Duration at three rate pairs", loc="left", fontsize=8.6)
    logging_ax.set_title("(b) Trace retention at 18 fps per service", loc="left", fontsize=8.6)
    ax.axvspan(0, PROBE_SECONDS, color="#edf5fa", zorder=0)
    ax.axvline(PROBE_SECONDS, color="#7992a4", linewidth=0.75, linestyle=(0, (3, 2)))
    ax.axhline(BUDGET, color="#a24b25", linewidth=0.9, linestyle=(0, (4, 2)))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=TRACE_GRID, linewidth=0.55)

    handles = []
    for rate, color, style in zip(SEGMENTATION_RATES, TRACE_COLORS, TRACE_STYLES, strict=True):
        for block in BLOCKS:
            times, peaks = traces[block, rate]
            line, = ax.step(times, peaks, where="post", color=color, linestyle=style,
                            linewidth=1.1, label=f"{rate:g}")
            first_over = next(((t, rss) for t, rss in zip(times, peaks)
                               if rss > BUDGET), None)
            if first_over is not None:
                ax.plot(*first_over, marker="o", markersize=4.1, markeredgewidth=0.9,
                        markerfacecolor="white", markeredgecolor=color, zorder=5)
            if block == BLOCKS[0]:
                handles.append(line)

    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.55, 0.485),
              title="Segmentation rate (fps)", title_fontsize=7.1, fontsize=7.3,
              ncol=3, frameon=True, facecolor="white", edgecolor="none",
              handlelength=1.55, handletextpad=0.4, borderpad=0.4, columnspacing=0.98)
    ax.text(PROBE_SECONDS / 2, 249.8, "A · MOT17-04", ha="center", fontsize=6.75, weight="bold")
    ax.text(PROBE_SECONDS / 2, 228.9, "B · MOT17-05", ha="center", fontsize=6.75, weight="bold")
    ax.text(117.5, 258.9, "256 MiB limit", color="#a24b25",
            ha="right", va="center", fontsize=7.7)
    ax.set(xlim=(0, 121), ylim=(218, 261), xticks=(0, 32, 60, 90, 120),
           yticks=(220, 230, 240, 250, 260), xlabel="Elapsed time (s)",
           ylabel="Running peak RSS (MiB)")
    logging_ax.axvspan(0, PROBE_SECONDS, color="#edf5fa", zorder=0)
    logging_ax.axhline(BUDGET, color="#a24b25", linewidth=0.9, linestyle=(0, (4, 2)))
    logging_ax.set_axisbelow(True)
    logging_ax.grid(axis="y", color=TRACE_GRID, linewidth=0.55)
    mode_labels = {"retained": "Retained records", "bounded": "Bounded batches"}
    block_colors = {"session-a": TRACE_COLORS[0], "session-b": TRACE_COLORS[1]}
    mode_lines = {"retained": "-", "bounded": (0, (4, 2))}
    for row in sorted(trace_windows, key=lambda row: (row["block"], row["trace_mode"])):
        times, rss = zip(*row["rss_samples"])
        memory = list(accumulate((value / 1024 for value in rss), max))
        block, mode = row["block"], row["trace_mode"]
        letter = block[-1].upper()
        logging_ax.step(times, memory, where="post", color=block_colors[block],
                        linestyle=mode_lines[mode], lw=1.15, label=f"{letter}  {mode_labels[mode]}")
        crossing = next(((t, value) for t, value in zip(times, memory) if value > BUDGET), None)
        if crossing is not None:
            logging_ax.plot(*crossing, marker="o", markersize=4.1, markeredgewidth=0.9,
                            markerfacecolor="white", markeredgecolor=block_colors[block], zorder=5)
    handles, labels = logging_ax.get_legend_handles_labels()
    display_order = (1, 3, 0, 2)
    logging_ax.legend([handles[i] for i in display_order], [labels[i] for i in display_order],
                      loc="center", bbox_to_anchor=(0.51, 0.40), ncol=2, fontsize=7.3,
                      frameon=True, facecolor="white", edgecolor="none",
                      handlelength=1.7, handletextpad=0.4, columnspacing=0.9)
    logging_ax.set(xlim=(0, 121), xticks=(0, 32, 60, 90, 120), xlabel="Elapsed time (s)")
    fig.savefig(output / "orin-rss-duration.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def render_figures(data_dir, output, boots, camera, profiles):
    profiling = data_dir / "rate-pair-profiling/sustained"
    with plt.rc_context(RESULT_STYLE):
        plot_crossover(boots, output)
        plot_camera(camera, output)
        plot_profiling(profiles, output)
    with plt.rc_context():
        plot_methods_design(read_json(profiling / "locked-policy.json"), output)
    with plt.rc_context():
        plot_rate_pair_validation(profiling, output)
    with plt.rc_context():
        plot_orin_duration(load_traces(data_dir / "memory/orin-duration"),
                           read_json(data_dir / "memory/trace-retention-windows.json"), output)

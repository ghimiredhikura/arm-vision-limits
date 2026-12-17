"""Analyze the measured runs and generate benchmark charts and tables."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from benchmark_metrics import (
    BOARDS, DEADLINE, POLICIES, QUALITY, ROUTES, RSS_LIMIT, camera_summary, crossover, csv_rows,
    delivery, descriptive_checks, fmt_count, matched_placements, matched_services, read_json,
    profiling_summary, sum_profile, tracking_runtime_rows,
)
from plot_results import render_figures


ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def capture_rows(data_dir):
    """Summarize the two matched input blocks for each capture schedule."""
    groups = defaultdict(list)
    for window in read_json(data_dir / "camera-streams/capture-windows.json"):
        scores = window["streams"]
        assert len(scores) == window["cameras"]
        delivery = min(stream["on_time"] / window["offered_per_stream"] for stream in scores)
        quality = [stream["hota"] / stream["offline_hota"] for stream in scores]
        rss = max(window["rss_samples_kib"]) / 1024
        passed = delivery >= DEADLINE and min(quality) >= QUALITY and rss <= RSS_LIMIT
        groups[window["board"], window["arrival"]].append((window["block"], delivery, passed))

    schedules = ("synchronized", "staggered", "software-paced")
    boards = (("pi4b", "Pi 4B (Ubuntu)", 2), ("xavier", "Jetson Xavier NX", 4),
              ("orin", "Jetson AGX Orin", 9))
    assert set(groups) == {(key, arrival) for key, _, _ in boards for arrival in schedules}
    for key, label, count in boards:
        cells = []
        for arrival in schedules:
            group = groups[key, arrival]
            assert len(group) == 2 and {block for block, _, _ in group} == {"a", "b"}
            minimum = 100 * min(delivery for _, delivery, _ in group)
            passes = sum(passed for _, _, passed in group)
            cells.append(f"{minimum:.1f}% ({passes}/2)")
        yield label, str(count), *cells


def table_inputs(data_dir, services, placements, profiles):
    for number, key, title in (
        ("I", "platforms", "Boards and software stacks"),
        ("II", "runtimes", "Runtime versions and task coverage"),
    ):
        settings = csv_rows(data_dir / f"{key}.csv")
        yield number, key, title, tuple(settings[0]), [tuple(row.values()) for row in settings]

    delivery_rows = []
    for board, rate, duration, group in services:
        delivery_rows.append((
            board, rate, duration, fmt_count(delivery(group, "tracking", True)),
            fmt_count(delivery(group, "tracking")), fmt_count(delivery(group, "segmentation")),
            f'{max(float(row["rss_mib"]) for row in group):.1f}',
            f'{sum(row["passes_all"] == "True" for row in group)}/{len(group)}',
        ))
    yield "III", "paired-delivery", "Deadline delivery with LiteRT on the CPU", (
        "Board", "Rate per service (fps)", "Test length (s)",
        "Tracking alone, on time / offered", "Tracking co-run, on time / offered",
        "Segmentation co-run, on time / offered", "Peak worker RSS (MiB)", "Tests meeting all limits",
    ), delivery_rows

    yield "IV", "tracking-runtimes", "CPU tracking runtimes with fixed LiteRT segmentation", (
        "Tracking runtime", "Pi 4B p95 (ms)", "Pi 4B RSS (MiB)", "Pi 4B tests passed",
        "Nano p95 (ms)", "Nano RSS (MiB)", "Nano tests passed",
    ), tracking_runtime_rows(data_dir)

    placement_rows = []
    for board, name in BOARDS.items():
        cells = []
        for route in ROUTES:
            group = placements[board, route]
            passed = sum(row["timing_quality"] == "True" for row in group)
            peak = max(float(row["rss_mib"]) for row in group)
            cells.append(f"{passed}/{len(group)} ({peak:,.1f})")
        placement_rows.append((name, *cells))
    yield "V", "jetson-placement", "Jetson CPU/GPU placement at 6 fps per service", (
        "Board", *(f"{setting} tests (RSS MiB)" for setting in ROUTES.values()),
    ), placement_rows

    yield "VI", "camera-capture", "Camera delivery from capture to tracker output", (
        "Board", "Streams", "Synchronized capture", "Staggered capture", "Software pacing",
    ), list(capture_rows(data_dir))

    policy_rows = []
    policies = [(policy, name, 0 if policy in {"solo", "fixed_headroom"} else 120)
                for policy, name in POLICIES.items()]
    policies.append(("targeted", "Targeted (200 s)", 200))
    for policy, name, budget in policies:
        stats = sum_profile(profiles, policy, budget)
        columns = ("valid_approvals", "false_approvals", "correct_rejections", "false_rejections", "deferrals")
        counts = [f"{stats[field]:.2f}" if policy == "random_order"
                  else str(int(stats[field])) for field in columns]
        policy_rows.append((name, *counts, f'{stats["probe_time"]:.1f}'))
    yield "VII", "profiling", "Rate-pair decisions against 120-second tests", (
        "Decision rule", "Correct approvals", "False approvals", "Correct rejections",
        "False rejections", "Undecided", "Mean added co-run time (s)",
    ), policy_rows


def write_tables(output, tables):
    table_folder = output / "tables"
    table_folder.mkdir(exist_ok=True)
    markdown = ["# Benchmark tables", ""]
    for number, key, title, headers, rows in tables:
        write_csv(table_folder / f"table-{number.lower()}-{key}.csv", headers, rows)
        markdown.extend((
            f"## Table {number}. {title}", "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), "",
        ))
    (output / "tables.md").write_text("\n".join(markdown), encoding="utf-8")


def write_trace_summary(data_dir, output):
    """Derive memory peaks and first crossings from the recorded samples."""
    rows = []
    for window in read_json(data_dir / "memory/trace-retention-windows.json"):
        samples = window["rss_samples"]
        first_over = next((elapsed for elapsed, rss in samples if rss > RSS_LIMIT * 1024), None)
        early = max(rss for elapsed, rss in samples if elapsed <= 32) / 1024
        peak = max(rss for _, rss in samples) / 1024
        rows.append((window["block"], window["trace_mode"], early, peak, first_over,
                     window["tracking_fraction"], window["tracking_hota"],
                     window["segmentation_fraction"], window["segmentation_miou"]))
    assert len(rows) == 4 and len({row[:2] for row in rows}) == 4
    write_csv(output / "trace-retention.csv",
              ("Input block", "Trace recording", "First 32 s RSS (MiB)", "Peak RSS (MiB)",
               "First sample above 256 MiB (s)", "Tracking on-time fraction", "Tracking HOTA",
               "Segmentation on-time fraction", "Segmentation mIoU"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs",
                        help="Directory for generated figures, tables, and checks")
    output = parser.parse_args().output.resolve()
    data_dir = (ROOT / "data").resolve()
    if output.is_relative_to(data_dir):
        parser.error("Choose an output directory outside data/.")
    output.mkdir(parents=True, exist_ok=True)

    boots, pss_passes = crossover(data_dir)
    placements = matched_placements(data_dir)
    services = matched_services(data_dir, placements)
    camera = camera_summary(data_dir)
    profiles = profiling_summary(data_dir)

    descriptive_checks(data_dir, boots, pss_passes, placements, camera, profiles, output)
    write_csv(output / "profiling-replay.csv", profiles[0].keys(),
              [row.values() for row in profiles])
    write_tables(output, table_inputs(data_dir, services, placements, profiles))
    write_trace_summary(data_dir, output)
    render_figures(data_dir, output, boots, camera, profiles)
    print(f"Wrote the benchmark charts and tables to {output}")


if __name__ == "__main__":
    main()

"""Validate measured inputs, replay profiling policies, and calculate table values."""

from collections import defaultdict
import csv
import hashlib
from itertools import permutations
import json
from math import dist
import re
from statistics import mean, median

TASKS = ("tracking", "segmentation")
DEADLINE = 0.99
QUALITY = 0.95
RSS_LIMIT = 256
BOARDS = {"nano": "Jetson Nano", "xavier": "Jetson Xavier NX", "orin": "Jetson AGX Orin"}
ROUTES = {"litert+litert": "CPU / CPU", "tensorrt+litert": "GPU / CPU",
          "litert+tensorrt": "CPU / GPU", "tensorrt+tensorrt": "GPU / GPU"}
POLICIES = {"solo": "Solo tests only", "fixed_headroom": "Solo + margin", "space_filling": "Spread across grid",
            "geometry_only": "Rate coverage only", "random_order": "Random test order", "targeted": "Targeted tests"}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(row, task, solo=False):
    prefix = task + ("_solo_" if solo else "_")
    return int(row[prefix + "on_time"]) / int(row[prefix + "scheduled"])


def delivery(rows, task, solo=False):
    prefix = task + ("_solo_" if solo else "_")
    return (sum(int(row[prefix + "on_time"]) for row in rows),
            sum(int(row[prefix + "scheduled"]) for row in rows))


def fmt_count(count):
    return f"{count[0]}/{count[1]}"


def score_csv_pair(row, quality_suffix, rss="rss_mib"):
    require(row.get("status", row.get("pair_status")) == "complete",
            "A result table includes an incomplete co-run")
    meets_service = all(
        ratio(row, task) >= DEADLINE
        and row[task + quality_suffix] != ""
        and float(row[task + quality_suffix]) >= QUALITY
        for task in TASKS
    )
    return meets_service, meets_service and float(row[rss]) <= RSS_LIMIT


def check_trials(rows, plan, expected, duration):
    by_id = {row["id"]: row for row in rows}
    require(len(rows) == len(by_id) == expected
            and set(by_id) == {case["id"] for case in plan["cases"]}, "Plan/audit trial IDs differ")
    for case in plan["cases"]:
        row = by_id[case["id"]]
        require(row["status"] == "complete" and row["seconds"] == duration
                and row["rates"] == case["rates"], f"Unexpected run condition for {case['id']}")
        if "solo_ids" in row:
            require(len(row["solo_ids"]) == len(TASKS), f"Missing controls for {row['id']}")
            for index, solo_id in enumerate(row["solo_ids"]):
                solo = by_id[solo_id]
                require(solo["seconds"] == row["seconds"] and solo["split"] == row["split"]
                        and solo["rates"][index] == row["rates"][index] and solo["rates"][1-index] == 0,
                        f"Unmatched solo control for {row['id']}")
                for field in ("models", "engines", "threads", "affinity", "allow_spinning"):
                    require(solo[field][index] == row[field][index],
                            f"Unmatched {field} for {row['id']}")
    return by_id


def meets_service_targets(trial):
    return all(
        trial["streams"][task]["fraction"] >= DEADLINE
        and trial["relative_quality"][task] not in (None, "")
        and trial["relative_quality"][task] >= QUALITY
        for task in TASKS
    )


def crossover(data_dir):
    platforms = {}
    images = ("Ubuntu", "Raspberry Pi OS")
    for descriptor in (data_dir / "os-crossover").glob("*/boot-*/platform.txt"):
        image, boot_id = descriptor.read_text(encoding="utf-8").splitlines()
        session = int(boot_id.rsplit("-", 1)[-1])
        require((image, session) not in platforms, "Duplicate Pi 4B boot")
        platforms[image, session] = (descriptor.parent, boot_id)
    require(set(platforms) == {(image, session) for image in images for session in (1, 2, 3)},
            "Expected three boots on each Pi 4B operating system")

    boots = []
    pss_passes = dict.fromkeys(images, 0)
    locked_plan, dependencies = None, None
    for image in images:
        for session in (1, 2, 3):
            folder, boot_id = platforms[image, session]
            plan = read_json(folder / "steady.json")
            pins = (folder / "dependencies.txt").read_bytes()
            if locked_plan is None:
                locked_plan, dependencies = plan, pins
            require(plan == locked_plan and pins == dependencies, "Crossover plan or runtime changed")
            trials = check_trials(read_json(folder / "steady-verified.json"), plan, 12, 120)
            concurrent = [row for row in trials.values() if "solo_ids" in row]
            require(len(concurrent) == 4 and {
                (row["split"], *row["rates"]) for row in concurrent
            } == {(clip, rate, rate) for clip in ("test-a", "test-b") for rate in (3.75, 4.5)},
                    "Unexpected crossover rates or clip blocks")

            rss_peaks, pss_peaks = [], []
            solo_on_time = solo_offered = co_on_time = co_offered = passes = 0
            for row in concurrent:
                service_pass = meets_service_targets(row)
                rss_pass = service_pass and row["peak_rss_mib"] <= RSS_LIMIT
                require(rss_pass == row["meets_qos"], f"Crossover re-score differs for {row['id']}")
                passes += rss_pass
                trace = row["memory_trace"]
                rss_peaks.append(max(sum(w["rss_kib"] for w in sample["workers"].values())
                                     for sample in trace) / 1024)
                pss_peaks.append(max(sum(w["pss_kib"] for w in sample["workers"].values())
                                     for sample in trace) / 1024)
                pss_passes[image] += service_pass and pss_peaks[-1] <= RSS_LIMIT
                if row["rates"][0] == 4.5:
                    solo = trials[row["solo_ids"][0]]["streams"]["tracking"]
                    co = row["streams"]["tracking"]
                    solo_on_time += solo["on_time"]
                    solo_offered += solo["scheduled"]
                    co_on_time += co["on_time"]
                    co_offered += co["scheduled"]

            boots.append({
                "image": image, "session": session, "boot": boot_id,
                "miss_pp": 100 * (solo_on_time / solo_offered - co_on_time / co_offered),
                "rss": max(row["peak_rss_mib"] for row in concurrent), "pss": max(pss_peaks),
                "rss_at_pss_inspections": max(rss_peaks),
                "rss_budget_passes_at_pss_inspections": sum(peak <= RSS_LIMIT for peak in rss_peaks),
                "pss_budget_passes_at_same_inspections": sum(peak <= RSS_LIMIT for peak in pss_peaks),
                "passes": passes,
            })
    require(len({boot["boot"] for boot in boots}) == 6, "Duplicate Pi 4B boot identity")
    return boots, pss_passes


def matched_placements(data_dir):
    source = data_dir / "co-location/jetson/matched-jetson-placement.csv"
    rows = csv_rows(source)
    require(len({(row["board"], row["route"], row["block"]) for row in rows}) == len(rows) == 24,
            "Expected 24 distinct matched placement windows")
    groups = defaultdict(list)
    for row in rows:
        gates, full = score_csv_pair(row, "_quality_retention")
        require(row["verified"] == "True" and (gates, full) ==
                (row["timing_quality"] == "True", row["passes_all"] == "True"),
                "Placement re-score differs from audit")
        groups[row["board"], row["route"]].append(row)
    require(set(groups) == {(board, route) for board in BOARDS for route in ROUTES}
            and all({row["block"] for row in group} == {"test-a", "test-b"} for group in groups.values()),
            "Matched placement grid is incomplete")
    return groups


def pairs_from_trials(plan_path, audit_path, count, duration):
    plan = read_json(plan_path)
    trials = read_json(audit_path)
    by_id = check_trials(trials, plan, count, duration)
    outputs = []
    for row in trials:
        if "solo_ids" not in row:
            continue
        pair = {"rss_mib": row["peak_rss_mib"], "rates": row["rates"], "status": row["status"],
                "flags": ",".join(row["pi_flags"]), "passes_all": str(row["meets_qos"])}
        for task, solo_id in zip(TASKS, row["solo_ids"]):
            for metric in ("on_time", "scheduled"):
                pair[f"{task}_{metric}"] = row["streams"][task][metric]
                pair[f"{task}_solo_{metric}"] = by_id[solo_id]["streams"][task][metric]
            pair[task + "_quality_retention"] = row.get("relative_quality", {}).get(task, "")
        require(score_csv_pair(pair, "_quality_retention")[1] == row["meets_qos"],
                f"Re-scoring disagrees with {row['id']}")
        outputs.append(pair)
    return outputs, plan


def matched_services(data_dir, placements):
    services_data = data_dir / "co-location"
    runtime_tests = services_data / "runtime-tests"
    pi4, pi4_plan = pairs_from_trials(runtime_tests / "litert-matched-6fps-plan.json",
                                     runtime_tests / "litert-matched-6fps-measurements.json", 6, 60)
    jetson_plan = read_json(services_data / "jetson/placement.json")
    model_keys = ("engine-assets/det_nano.tflite", "engine-assets/seg_person.tflite")
    require(pi4_plan["data_inputs"] == jetson_plan["data_inputs"]
            and pi4_plan["task_qos"] == jetson_plan["task_qos"]
            and all(pi4_plan["model_inputs"][key] == jetson_plan["model_inputs"][key] for key in model_keys),
            "Pi 4B and Jetson anchor assets differ")
    pi3, _ = pairs_from_trials(services_data / "pi3b/power-anchor.json",
                              services_data / "pi3b/power-anchor-verified.json", 12, 120)
    require(all(any(int(flag, 16) & 1 for flag in re.findall(r"0x[0-9a-fA-F]+", row["flags"]))
                for row in pi3), "Pi 3B+ supply condition changed")
    require(all(row["rates"] == [6.0, 6.0] for row in pi4), "Unexpected Pi 4B anchor rate")
    services = [("Pi 4B (Raspberry Pi OS)", "6", "60", pi4)]
    services += [(name, "6", "60", placements[board, "litert+litert"]) for board, name in BOARDS.items()]
    for fps in (1.5, 2.25):
        services.append(("Pi 3B+", f"{fps:g}", "120", [row for row in pi3 if row["rates"] == [fps, fps]]))
    require(all(len(group) == 2 for _, _, _, group in services), "Anchor block count must be two")
    return services


CAMERA_SOURCES = {
    "nano": ("nano/runtime-boundary", "nano/capacity"),
    "xavier": ("xavier/sustained", "xavier/four-stream"),
    "orin": ("orin/runtime-boundary", "orin/capacity"),
    "pi4-ubuntu": ("pi4b-ubuntu/runtime-boundary",),
    "pi4-rpios": ("pi4b-raspberry-pi-os/runtime-boundary",),
    "pi3": ("pi3b/confirmation",),
}


def camera_summary(data_dir):
    groups = defaultdict(list)
    for board, folders in CAMERA_SOURCES.items():
        for folder in folders:
            source = data_dir / "camera-streams" / folder / "audited-windows.csv"
            rows = csv_rows(source)
            require(len(rows) == len({row["id"] for row in rows}), f"Duplicate camera case in {source}")
            for row in rows:
                if row["threads"] != "4" or row["engine"] not in {"litert", "tensorrt"}:
                    continue
                require(row["seconds"] == "120" and row["status"] == "complete", f"Unverified window in {source}")
                on_time = float(row["min_on_time_fraction"])
                quality = float(row["min_relative_hota"])
                service = on_time >= DEADLINE and quality >= QUALITY
                rss = float(row["peak_rss_mib"])
                full = service and rss <= RSS_LIMIT
                require((service, full) == (row["timing_and_quality"] == "True", row["passes_rss_256"] == "True"),
                        f"Camera re-score differs from audit in {source}: {row['id']}")
                groups[board, int(row["cameras"]), row["engine"], row["arrival"]].append((service, full, rss))
    return groups


def below(point, other):
    return all(first <= second for first, second in zip(point, other))


def recommendation(evidence, point):
    approval = any(passed and below(point, probe) for probe, passed in evidence.items())
    rejection = any(not passed and below(probe, point) for probe, passed in evidence.items())
    return approval if approval != rejection else None


def choose_probe(remaining, attempted, evidence, queries, prior, policy):
    pending = [point for point in queries if recommendation(evidence, point) is None]

    def priority(probe):
        distance = min((dist(probe, point) for point in attempted),
                       default=-dist(probe, (1.5, 1.5)))
        if policy == "space_filling":
            return distance, -probe[0], -probe[1]
        chance = prior[probe]
        coverage = sum(chance * below(point, probe) + (1 - chance) * below(probe, point)
                       for point in pending)
        return coverage, distance, -probe[0], -probe[1]

    return max(remaining, key=priority)


def replay_probes(probes, queries, prior, reservation, policy, budget, order=None):
    remaining = set(probes)
    attempted, evidence = [], {}
    elapsed = 0.0
    while remaining and elapsed + reservation <= budget:
        if order is None:
            point = choose_probe(remaining, attempted, evidence, queries, prior, policy)
        else:
            point = next(order, None)
            if point is None:
                break
        remaining.remove(point)
        trial = probes[point]
        elapsed += trial["wall_s"] or reservation
        if elapsed <= budget and trial["meets_qos"] is not None:
            evidence[point] = trial["meets_qos"]
        attempted.append(point)
    return {point: recommendation(evidence, point) for point in queries}, elapsed


def rate_grid(trials, rates):
    return {tuple(rates.index(rate) for rate in trial["rates"]): trial
            for trial in trials if "solo_ids" in trial}


def verify_fitted_policy(data_dir, board, settings, candidates):
    path = data_dir / f"rate-pair-profiling/calibration/{board}/profiling-grid-verified.json"
    require(digest(path) == settings["fit_audit_sha256"], f"Development inputs differ for {board}")
    trials = read_json(path)
    rates = settings["rates"]
    development = [
        rate_grid((row for row in trials if row["split"] == split), rates)
        for split in ("development-a", "development-b")
    ]
    probabilities = {}
    for point in candidates:
        known = [grid[point]["meets_qos"] for grid in development
                 if grid[point]["meets_qos"] is not None]
        probabilities[point] = (1 + sum(known)) / (2 + len(known))
    calibration = rate_grid((row for row in trials if row["split"] == "calibration"), rates)
    reservation = median(calibration[point]["wall_s"] for point in candidates
                         if calibration[point]["wall_s"] is not None)
    require(list(probabilities.values()) == settings["prior"]
            and reservation == settings["reservation_s"], f"Fitted policy differs for {board}")


def check_profile_runs(folder, stage, block, rates, points, count, duration):
    path = folder / f"{stage}-{block}"
    rows = read_json(path.with_name(path.name + "-verified.json"))
    check_trials(rows, read_json(path.with_suffix(".json")), count, duration)
    grid = rate_grid(rows, rates)
    require(set(grid) == set(points) and all(isinstance(row["meets_qos"], bool)
                                           for row in grid.values()), f"Unexpected {stage} grid: {path.name}")
    for trial in grid.values():
        expected = meets_service_targets(trial) and trial["peak_rss_mib"] <= RSS_LIMIT
        require(expected == trial["meets_qos"], f"Profiling window fails re-score: {trial['id']}")
    return grid, rows


def solo_decision(solos, rates, with_margin):
    streams = [row["streams"][task] for row, task in zip(solos, TASKS)]
    passed = sum(row["peak_rss_mib"] for row in solos) <= RSS_LIMIT and all(
        stream["fraction"] >= DEADLINE and stream["quality"] is not None
        and stream["quality"] > 0 for stream in streams
    )
    if with_margin:
        passed = passed and all(stream["p95_ms"] is not None and stream["p95_ms"] * rate <= 700
                                for stream, rate in zip(streams, rates))
    return passed


def replay_block(board, block, settings, candidates, queries, budgets, probes, trials, references):
    rates = settings["rates"]
    prior = dict(zip(candidates, settings["prior"]))
    uniform = dict.fromkeys(candidates, 0.5)
    reservation = settings["reservation_s"]
    solos = {tuple(row["rates"]): row for row in trials if "solo_ids" not in row}
    truth = {point: trial["meets_qos"] for point, trial in references.items()}
    policies = [("solo", 0), ("fixed_headroom", 0)]
    policies += [(policy, budget) for budget in budgets
                 for policy in ("space_filling", "geometry_only", "targeted")]
    policies.append(("random_order", budgets[0]))
    for policy, budget in policies:
        if policy in {"solo", "fixed_headroom"}:
            decisions = {
                (t, s): solo_decision((solos[rates[t], 0], solos[0, rates[s]]),
                                      (rates[t], rates[s]), policy == "fixed_headroom")
                for t, s in queries
            }
            predictions = [(decisions, 0.0)]
        elif policy == "random_order":
            fastest = min(reservation, *(row["wall_s"] or reservation for row in probes.values()))
            orders = permutations(candidates, int(budget / fastest))
            predictions = [replay_probes(probes, queries, uniform, reservation, "targeted", budget,
                                         iter(order)) for order in orders]
        else:
            chances = uniform if policy == "geometry_only" else prior
            predictions = [replay_probes(probes, queries, chances, reservation, policy, budget)]

        scores = [
            (sum(answers[point] is True and truth[point] for point in queries),
             sum(answers[point] is True and not truth[point] for point in queries),
             sum(answers[point] is False and truth[point] for point in queries),
             sum(answers[point] is None for point in queries), elapsed)
            for answers, elapsed in predictions
        ]
        correct, false, rejected, deferred, time = map(mean, zip(*scores))
        yield {
            "board": board, "block": block, "arrival": "burst" if block == "session-c" else "periodic",
            "policy": policy, "budget_s": budget, "reference_queries_scored": len(queries),
            "feasible_queries": sum(truth.values()), "valid_approvals": correct, "false_approvals": false,
            "false_rejections": rejected, "deferrals": deferred, "probe_wall_s": round(time, 2),
            "solo_wall_s": round(sum(row["wall_s"] for row in solos.values()), 2),
            "reference_trials": len(references) + len(solos), "orders_evaluated": len(predictions),
        }


def profiling_summary(data_dir):
    folder = data_dir / "rate-pair-profiling/sustained"
    lock = read_json(folder / "locked-policy.json")
    require(lock["qos"] == dict(min_delivered_on_time=DEADLINE, min_relative_timed_quality=QUALITY,
                                worker_rss_limit_mib=RSS_LIMIT), "Profiling limits differ")
    candidates = tuple(map(tuple, lock["candidates"]))
    queries = tuple(map(tuple, lock["queries"]))
    require(len(candidates) == 10 and len(queries) == 6 and not set(candidates) & set(queries)
            and lock["probe_duration_s"] == 32 and lock["reference_duration_s"] == 120,
            "Unexpected profiling design")
    decisions = []
    for board in ("nano", "orin"):
        settings = lock["board_settings"][board]
        verify_fitted_policy(data_dir, board, settings, candidates)
        for block in lock["blocks"]:
            probes, trials = check_profile_runs(folder / board, "probe", block, settings["rates"],
                                                candidates, 18, 32)
            references, _ = check_profile_runs(folder / board, "reference", block, settings["rates"],
                                               queries, 14, 120)
            decisions.extend(replay_block(board, block, settings, candidates, queries,
                                          lock["budgets_s"], probes, trials, references))
    return decisions


def sum_profile(rows, policy, budget, arrival=None):
    group = [row for row in rows if row["policy"] == policy and int(row["budget_s"]) == budget
             and (arrival is None or row["arrival"] == arrival)]
    require(len(group) == {None: 6, "periodic": 4, "burst": 2}[arrival], "Missing profiling block")
    fields = ("valid_approvals", "false_approvals", "false_rejections", "deferrals",
              "feasible_queries", "reference_queries_scored")
    stats = {field: sum(float(row[field]) for row in group) for field in fields}
    stats["correct_rejections"] = (stats["reference_queries_scored"] - stats["valid_approvals"]
                                   - stats["false_approvals"] - stats["false_rejections"]
                                   - stats["deferrals"])
    require(stats["correct_rejections"] >= -1e-6, "Impossible count of correct rejections")
    stats["probe_time"] = mean(float(row["probe_wall_s"]) for row in group)
    return stats


def tracking_runtime_rows(data_dir):
    """Compare CPU tracking backends with the LiteRT segmenter held fixed."""
    folder = data_dir / "co-location/runtime-tests"
    plan = read_json(folder / "tracking-runtime-plan.json")
    trials = read_json(folder / "tracking-runtime-measurements.json")
    boards = ("pi4b", "nano")
    names = {
        "tvm": "Apache TVM", "armnn": "Arm NN", "executorch": "ExecuTorch",
        "litert": "LiteRT", "mnn": "MNN", "ncnn": "NCNN", "ort": "ONNX Runtime",
        "opencv": "OpenCV DNN", "openvino": "OpenVINO", "paddle-lite": "Paddle Lite",
        "pytorch": "PyTorch", "tengine": "Tengine Lite",
    }
    groups = defaultdict(list)
    for board in boards:
        board_plan = folder / f"tracking-runtime-plan-{board}.json"
        require(read_json(board_plan) == plan, f"Runtime comparison plan changed on {board}")
        by_id = check_trials([trial for trial in trials if trial["board"] == board], plan, 192, 16)
        for row in by_id.values():
            if row["models"] != ["det_tiny", "seg_person"] or row["rates"] != [1.25, 3.75]:
                continue
            if row["engines"][1] != "litert":
                continue
            require(row["threads"] == [2, 2] and "solo_ids" in row, "Unmatched runtime trial")
            pair = {"rss_mib": row["peak_rss_mib"], "status": row["status"]}
            for index, task in enumerate(TASKS):
                stream = row["streams"][task]
                solo = by_id[row["solo_ids"][index]]["streams"][task]
                require(stream["scheduled"] == solo["scheduled"] == (20, 60)[index],
                        f"Unexpected frame count in {row['id']}")
                pair[task + "_scheduled"] = stream["scheduled"]
                pair[task + "_on_time"] = stream["on_time"]
                reference = solo["quality"]
                measured = stream["quality"] / reference if reference and stream["quality"] is not None else ""
                audited = row["relative_quality"].get(task, "")
                require(audited == measured or (audited != "" and measured != "" and abs(audited - measured) < 1e-9),
                        f"Runtime quality ratio differs from its solo control in {row['id']}")
                pair[task + "_quality_retention"] = measured
            _, full = score_csv_pair(pair, "_quality_retention")
            require(full == row["meets_qos"], f"Runtime window re-score differs in {row['id']}")
            groups[row["engines"][0], board].append((row, full))
    require(set(groups) == {(engine, board) for engine in names for board in boards},
            "Expected the same twelve CPU runtimes on both boards")
    rows = []
    for engine, name in names.items():
        metrics = [name]
        for board in boards:
            runs = groups[engine, board]
            require(len(runs) == 2 and {row["split"] for row, _ in runs} == {"fit-a", "fit-b"},
                    "Runtime comparison requires two shared input blocks per board")
            metrics.extend((
                f'{median(row["streams"]["tracking"]["p95_ms"] for row, _ in runs):,.1f}',
                f'{max(row["peak_rss_mib"] for row, _ in runs):.1f}',
                f'{sum(full for _, full in runs)}/{len(runs)}',
            ))
        rows.append(tuple(metrics))
    return rows


def short_reference_summary(data_dir):
    """Recompute the earlier matched 32-second decisions from measured runs."""
    lock = read_json(data_dir / "rate-pair-profiling/sustained/locked-policy.json")
    candidates = tuple(map(tuple, lock["candidates"]))
    queries = tuple(map(tuple, lock["queries"]))
    comparison = {"targeted": [0, 0], "space_filling": [0, 0]}
    for board, settings in lock["board_settings"].items():
        path = data_dir / f"rate-pair-profiling/calibration/{board}/profiling-grid-verified.json"
        trials = read_json(path)
        prior = dict(zip(candidates, settings["prior"]))
        for block in ("validation-a", "validation-b"):
            grid = rate_grid((row for row in trials if row["split"] == block), settings["rates"])
            probes = {point: grid[point] for point in candidates}
            for policy, counts in comparison.items():
                answers, _ = replay_probes(probes, queries, prior, settings["reservation_s"],
                                           policy, lock["budgets_s"][0])
                for point, answer in answers.items():
                    if answer is True:
                        label = grid[point]["meets_qos"]
                        counts[0] += label is True
                        counts[1] += label is False
    return comparison


def descriptive_checks(data_dir, boots, pss_passes, placements, camera, profiles, output):
    rows = [row for group in placements.values() for row in group]
    service_passes = [row for row in rows if row["timing_quality"] == "True"]
    limits = [sum(float(row["rss_mib"]) <= threshold for row in service_passes)
              for threshold in (256, 1024, 2048)]
    target200 = sum_profile(profiles, "targeted", 200)
    fit = {}
    for board in ("nano", "orin"):
        trial = data_dir / f"rate-pair-profiling/calibration/{board}/profiling-grid-verified.json"
        fit[board] = sum(row["wall_s"] for row in read_json(trial)
                         if row["split"] in {"development-a", "development-b", "calibration"}) / 60
    solo_time = mean(float(row["solo_wall_s"]) for row in profiles if row["policy"] == "solo")
    pi4_camera = {}
    for image in ("pi4-rpios", "pi4-ubuntu"):
        counts = [camera[image, 2, "litert", arrival] for arrival in ("staggered", "synchronized")]
        pi4_camera[image] = [sum(row[1] for row in group) for group in counts]
    metrics = {"boot_metrics": boots, "jetson_placement_timing_quality_passes": len(service_passes),
               "jetson_conditional_rss_sensitivity": dict(zip(("256 MiB", "1 GiB", "2 GiB"), limits)),
               "pi4b_descriptive_pss_sensitivity": pss_passes, "pi4b_2stream_litert_passes_by_arrival": pi4_camera,
               "short_reference_correct_false_approvals": short_reference_summary(data_dir), "targeted_200": target200,
               "solo_seconds_per_board_block": solo_time, "development_and_calibration_minutes": fit}
    (output / "verified-summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics

"""Check the released source and aggregate tables. Requires only Python 3.10+."""
import ast
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("MOT17-04", "MOT17-09")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(name):
    return read("results/" + name + ".csv")


def one(data, **filters):
    found = [r for r in data if all(r[k] == v for k, v in filters.items())]
    require(len(found) == 1, f"Expected one row for {filters}")
    return found[0]


def check_sources():
    files = read("docs/notebook_sources.csv")
    paths = {p.relative_to(ROOT).as_posix() for p in (ROOT / "notebooks").rglob("*.ipynb")}
    require(paths == {r["path"] for r in files} and len(paths) == 19, "Notebook list changed")
    for row in files:
        path = ROOT / row["path"]
        book = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in book["cells"] if c["cell_type"] == "code"]
        require(all(not c["outputs"] and c["execution_count"] is None for c in cells),
                f"Unexpected outputs in {path.name}")
        code = ["".join(c["source"]) for c in cells]
        digest = hashlib.sha256(json.dumps(code).encode()).hexdigest()
        require(digest == row["published_code_sha256"], f"Code changed in {path.name}")
        for cell in code:
            lines = [s if not s.startswith("%pip ") else "pass" for s in cell.splitlines()]
            compile("\n".join(lines), path.name, "exec")
        if row["stage"] in {"04 v4", "04B"}:
            settings = {n.targets[0].id: n.value.value for n in ast.parse(code[0]).body
                        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                        and isinstance(n.value, ast.Constant)}
            flags = ["ENABLE_LOCKED"] if row["stage"] == "04 v4" else ["ENABLE_04B", "APPROVED_BEFORE_ACCESS"]
            require(settings.get("MODE") == "check" and all(settings.get(k) is False for k in flags),
                    f"Unsafe mode in {path.name}")
    print("Verified 19 notebook sources and both review settings.")


def check_overview():
    """Read the numerical inputs to the worked example without executing the notebook."""
    book = json.loads((ROOT / "00_Start_here.ipynb").read_text(encoding="utf-8"))
    example = one(book["cells"], id="gains", cell_type="code")
    display = rows("test_display")
    filters = dict(scene="MOT17-09", candidate="Y_selected_trained", seed="pooled", missing_frames="30")
    rule = one(display, policy="v2 rematched", **filters)
    six = one(display, policy="First 6 frames", **filters)
    primary = one(rows("test_precision"), scene="MOT17-09", mask="pooled")
    expected = {
        "rule_matches": int(rule["tp"]), "rule_scored": int(rule["scored"]),
        "six_matches": int(six["tp"]), "six_scored": int(six["scored"]),
        "time_matched_pct": float(primary["time_reference_pct"]),
    }
    tree = ast.parse("".join(example["source"]))
    for name, value in expected.items():
        assignments = [n.value for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        require(len(assignments) == 1 and isinstance(assignments[0], ast.Constant)
                and assignments[0].value == value, f"Check {name} in 00_Start_here.ipynb")

    offsets = read("docs/00/offsets.csv")
    require(len(offsets) == 60, "Expected 30 missing frames per camera")
    for scene in SCENES:
        points = [one(offsets, camera=scene[-2:], step=str(i)) for i in range(1, 31)]
        for p in points:
            require(isclose(float(p["precision"]), int(p["tp"]) / int(p["scored"])),
                    f"Check frame {p['step']} on {scene}")
        filters["scene"] = scene
        all_frames = one(display, policy="All", **filters)
        require(sum(int(p["labelled"]) for p in points) == int(all_frames["gt"]),
                f"Check the label total for {scene}")
        for policy, subset in [("All", points), ("First 6 frames", points[:6])]:
            totals = one(display, policy=policy, **filters)
            for field in ("tp", "scored"):
                require(sum(int(p[field]) for p in subset) == int(totals[field]),
                        f"Check {field} for {scene}, {policy}")
    print("Verified the overview example and the per-frame precision data.")


def check_detectors():
    data = rows("test_detection")
    require(len(data) == 12, "Expected 12 detection rows")
    print("\nIntact video, AP50-95 (%)")
    print("Model       04      09  pooled")
    for run in ("Y11", "F3", "Y3", "Z960"):
        a, b, pooled = group = [one(data, split=s, run=run) for s in (*SCENES, "pooled")]
        for r in group:
            tp, fp, fn = (int(r[k]) for k in ("TP", "FP", "FN"))
            require(tp + fn == int(r["GT_count"]), f"Label count mismatch for {run}")
            for key, value in [("precision_025", tp/(tp+fp)), ("recall_025", tp/(tp+fn)),
                               ("F1_025", 2*tp/(2*tp+fp+fn))]:
                require(isclose(float(r[key]), value, abs_tol=1e-9), f"{run} {key}")
        for key in ("TP", "FP", "FN", "GT_count", "frames"):
            require(int(a[key]) + int(b[key]) == int(pooled[key]), f"Incorrect sum for {run} {key}")
        print(f"{run:6}" + "".join(f"{100*float(r['AP50_95']):8.2f}" for r in group))


def check_tracking():
    print("\nOne-second gaps, primary detector Y3")
    for scene in SCENES:
        r = one(rows("test_precision"), scene=scene, mask="pooled")
        measured = 100 * int(r["retained_tp"]) / int(r["retained_scored"])
        delta = measured - float(r["time_reference_pct"])
        require(isclose(delta, float(r["delta_pp"]), abs_tol=1e-9), "Precision gain mismatch")
        policy = dict(scene=scene, candidate="Y_selected_trained", seed="pooled", missing_frames="30")
        six = one(rows("test_display"), policy="First 6 frames", **policy)
        rule = one(rows("test_display"), policy="v2 rematched", **policy)
        require(isclose(measured, 100*float(rule["precision"])), "Policy precision mismatch")
        count = one(rows("test_counts"), scene=scene)
        diff = float(count["B2_MAE"]) - float(count["Hold_MAE"])
        require(isclose(diff, float(count["B2_minus_Hold"]), abs_tol=1e-9), "Count mismatch")
        print(f"{scene}   vs time-matched {delta:+.3f} pp   vs first six "
              f"{measured - 100 * float(six['precision']):+.3f} pp   count MAE difference {diff:+.3f}")


def check_history():
    ssd = rows("history/ssdlite")
    start = one(ssd, run="V0", epoch="0")
    end = one(ssd, run="V0", epoch="5")
    require(float(end["other_frames_AP50"]) > float(start["other_frames_AP50"])
            and float(end["AP50"]) < float(start["AP50"]), "SSDLite transfer check failed")

    pilot = [r for r in rows("history/pilot_detection") if r["stage"] == "01d"]
    models = {r["model"] for r in pilot}
    require(len(models) == 6, "Incomplete six-model screen")
    for name in models:
        before = one(pilot, model=name, state="zero_shot")
        after = one(pilot, model=name, state="epoch_5")
        require(float(before["AP50_95"]) > float(after["AP50_95"]), f"Check {name} scores")

    paired = rows("history/rife_replay")
    require(len(paired) == 48, "Incomplete paired results")
    for run in ("original", "replay"):
        key = "gap_F1_" + run
        margins = []
        for seed in ("447", "448", "449"):
            for frames in ("2", "6", "12", "25"):
                group = [r for r in paired if r["seed"] == seed and r["missing_frames"] == frames]
                rife = float(one(group, method="RIFE")[key])
                for method in ("M1", "Repeat", "Blend"):
                    margins.append(100 * (rife - float(one(group, method=method)[key])))
        require(min(margins) > 0, f"Check {run} ranking")
        print(f"RIFE {run}: {len(margins)} positive margins, smallest {min(margins):.2f} pp")


def check_validation():
    scores = rows("secondary_screen")
    require(len(scores) == 138, "Incomplete secondary screen")
    leader = max(scores, key=lambda r: float(r["AP50_95"]))
    require((leader["run"], leader["epoch"]) == ("Y11", "2"), "Check validation selection")
    curve = rows("frame_curve")
    full = one(curve, pct="100", epoch="2")
    require(isclose(float(full["val_AP50_95"]), float(leader["AP50_95"])), "Y11 full-set mismatch")
    replay = rows("replay_check")
    require(int(one(replay, method="RIFE")["raw_different"]) > 0, "Check the replay record")
    print("\nValidated the Y11 selection, the full-data score and the RIFE exclusion record.")


if __name__ == "__main__":
    check_sources()
    check_overview()
    check_detectors()
    check_tracking()
    check_validation()
    check_history()
    print("All checks passed. These are saved-table checks only.")

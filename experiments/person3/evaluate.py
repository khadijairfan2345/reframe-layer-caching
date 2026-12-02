"""
evaluate.py - Person 3: one evaluation tool for every recorded run.

What it does
  1. Latency: for every policy, pools all repeats (r1, r2, ...), drops the warm-up frame, and reports
     mean / p50 / p95 / p99 / max, jitter (std of frame time) and the share of frames over the 30 fps
     budget (33.3 ms). Also reports how much the repeats disagree.
  2. Prediction check: predicts each policy's mean and worst frame from three measured constants
     (full refresh frame, cached frame, cached frame without the unused 3D work), then compares with
     the measurement (target: within 2 ms).
  3. Quality: % of mask pixels that change vs No Cache (from the age_error CSVs), and FLIP vs No Cache
     from the composited images.
  4. Peak GPU memory per policy (from time_parts_mem.py's mem.json files), when present.
  5. Writes final tables (CSV + Markdown) and the figures for the report.

Usage
  New full run (record_final.sh output; run on Cannon from ~/implicit-depth, FLIP needs flip_evaluator):
    python evaluate.py --runs ~/p3_results/final --flip-root example_data/composited --out ~/p3_results/final/final
  Without FLIP (anywhere, e.g. your laptop after copying the results folder):
    python evaluate.py --runs p3_results/final --out p3_results/final/final
  Old Person 2 results already in the team repo (no GPU, no images):
    python evaluate.py --legacy --repo ~/reframe-layer-caching --out results_legacy
"""
import argparse, csv, glob, json, os
import numpy as np

BUDGET_MS = 1000 / 30

# name, file prefix, runtime-model kind, N or G
POLICIES = [
    ("No Cache",                "nocache",     "nocache",    1),
    ("Every-5 (ReFrame)",       "every5",      "every",      5),
    ("Every-10",                "every10",     "every",      10),
    ("Every-20",                "every20",     "every",      20),
    ("Delta-L",                 "deltaL",      "delta",      None),
    ("pipe-5 (keeps 3D waste)", "pipe5",       "pipe",       5),
    ("Every-5 + skip",          "every5_skip", "every_skip", 5),
    ("pipe3d-3",                "pipe3d3",     "pipe3d",     3),
    ("pipe3d-4",                "pipe3d4",     "pipe3d",     4),
    ("pipe3d-5",                "pipe3d5",     "pipe3d",     5),
    ("pipe3d-10",               "pipe3d10",    "pipe3d",     10),
]


def layout(args):
    """Where each policy's files are: (timing folder, timing prefix, accuracy CSV, accuracy run name, mem files)."""
    if not args.legacy:
        d = os.path.expanduser(args.runs)
        return {p: (d, p, os.path.join(d, f"{p}_accuracy_per_frame.csv"), f"out_p3_{p}_r1")
                for _, p, _, _ in POLICIES}
    P2 = os.path.join(os.path.expanduser(args.repo), "results", "person2")
    A, B = os.path.join(P2, "20261122_1716"), os.path.join(P2, "20261122_1814_3d")
    return {
        "nocache": (A, "nocache", None, None),
        "every5": (A, "every5", f"{A}/age_error_per_frame.csv", "out_p2_every5_r1"),
        "every10": (A, "every10", f"{B}/every10_accuracy_per_frame.csv", "out_p2_every10"),
        "every20": (A, "every20", f"{B}/every20_accuracy_per_frame.csv", "out_p2_every20"),
        "deltaL": (A, "deltaL", None, None),
        "pipe5": (A, "pipe5", f"{B}/pipe5_accuracy_per_frame.csv", "out_p2_pipe5_r1"),
        "every5_skip": (B, "every5_skip", f"{A}/age_error_per_frame.csv", "out_p2_every5_r1"),
        "pipe3d3": (B, "pipe3d3", f"{B}/pipe3d3_accuracy_per_frame.csv", "out_p2_pipe3d3_r1"),
        "pipe3d5": (B, "pipe3d5", f"{B}/pipe3d5_accuracy_per_frame.csv", "out_p2_pipe3d5_r1"),
        "pipe3d10": (B, "pipe3d10", f"{B}/pipe3d10_accuracy_per_frame.csv", "out_p2_pipe3d10_r1"),
    }


def load_repeats(folder, prefix):
    """All repeats of one policy: <prefix>_r<k>_part_times.csv, or a single <prefix>_part_times.csv."""
    files = sorted(glob.glob(os.path.join(folder, f"{prefix}_r[0-9]*_part_times.csv")))
    single = os.path.join(folder, f"{prefix}_part_times.csv")
    if not files and os.path.exists(single):
        files = [single]
    runs = []
    for f in files:
        rows = [r for r in csv.DictReader(open(f)) if int(r["frame"]) > 1]   # frame 1 = warm-up
        if not rows:
            continue
        mem = f.replace("_part_times.csv", "_mem.json")
        runs.append({"file": f, "t": np.array([float(r["TOTAL"]) for r in rows]),
                     "kind": [r["kind"] for r in rows],
                     "mem": json.load(open(mem)) if os.path.exists(mem) else None})
    return runs


def lat_stats(t):
    return {"mean": t.mean(), "p50": np.percentile(t, 50), "p95": np.percentile(t, 95),
            "p99": np.percentile(t, 99), "max": t.max(), "jitter": t.std(),
            "over_budget_pct": 100 * (t > BUDGET_MS).mean(), "frames": len(t)}


def mask_error(acc_csv, run):
    if not acc_csv or not os.path.exists(acc_csv):
        return np.nan, np.nan
    v = [float(r["pct_pixels_flipped"]) for r in csv.DictReader(open(acc_csv))
         if r["run"].rstrip("/") == run and int(r["frame"]) > 1]
    return (np.mean(v), np.max(v)) if v else (np.nan, np.nan)


def constants(data):
    """The three numbers the runtime model needs, each measured on its own run."""
    R = data["No Cache"]["pooled"].mean()
    c_waste = np.mean([t for r in data["Every-5 (ReFrame)"]["runs"] for t, k in zip(r["t"], r["kind"]) if k == "cached"])
    c_skip = np.mean([t for r in data["Every-5 + skip"]["runs"] for t, k in zip(r["t"], r["kind"]) if k == "cached"])
    return R, c_waste, c_skip


def predict(kind, n, R, cw, cs):
    """(predicted mean, predicted worst frame) in ms."""
    if kind == "nocache":    return R, R
    if kind == "every":      return (R + (n - 1) * cw) / n, R
    if kind == "every_skip": return (R + (n - 1) * cs) / n, R
    if kind == "pipe":       return cw + (R - cw) / n, cw + (R - cw) / n
    if kind == "pipe3d":     return cs + (R - cs) / n, cs + (R - cs) / n
    return np.nan, np.nan    # Delta-L depends on the content


def flip_scores(ref_dir, test_dir):
    """Per-frame FLIP of test vs ref. Folders hold .png/.jpg images or .npy masks; warm-up frame dropped."""
    import flip_evaluator, cv2, tempfile
    def as_png(path, tmp):
        out = os.path.join(tmp, os.path.splitext(os.path.basename(path))[0] + ".png")
        if path.endswith(".npy"):
            cv2.imwrite(out, (np.clip(np.load(path).squeeze(), 0, 1) * 255).astype("uint8")); return out
        if path.endswith(".jpg"):
            cv2.imwrite(out, cv2.imread(path)); return out
        return path
    names = sorted(f for f in os.listdir(ref_dir) if f.endswith((".png", ".jpg", ".npy")))[1:]
    scores = []
    with tempfile.TemporaryDirectory() as tr, tempfile.TemporaryDirectory() as tt:
        for f in names:
            _, s, _ = flip_evaluator.evaluate(as_png(os.path.join(ref_dir, f), tr),
                                              as_png(os.path.join(test_dir, f), tt), "LDR")
            scores.append(float(s))
    return np.array(scores)


def write_table(path_base, header, rows):
    with open(path_base + ".csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    with open(path_base + ".md", "w") as fh:
        fh.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(x) for x in r) + " |\n")


def fmt(x, d=1):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.expanduser("~/p3_results/final"), help="record_final.sh output folder")
    ap.add_argument("--legacy", action="store_true", help="read Person 2's results in the team repo instead")
    ap.add_argument("--repo", default=os.path.expanduser("~/reframe-layer-caching"), help="team repo (for --legacy)")
    ap.add_argument("--flip-root", help="folder holding p3_<policy>/ composite images (from record_final.sh)")
    ap.add_argument("--out", default="final")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    where = layout(args)

    # ---- 1. latency ----
    data = {}
    for name, prefix, kind, n in POLICIES:
        if prefix not in where:
            continue
        folder, fprefix, acc, accrun = where[prefix]
        runs = load_repeats(folder, fprefix)
        if not runs:
            print(f"  (no timing files for {name}, skipped)"); continue
        pooled = np.concatenate([r["t"] for r in runs])
        mems = [r["mem"]["peak_allocated_mb"] for r in runs if r["mem"]]
        data[name] = dict(prefix=prefix, runs=runs, pooled=pooled, stats=lat_stats(pooled),
                          per_repeat=[lat_stats(r["t"]) for r in runs], kind=kind, n=n,
                          mask=(0.0, 0.0) if prefix == "nocache" else mask_error(acc, accrun),
                          mem=max(mems) if mems else np.nan)

    # ---- 2. prediction ----
    R, cw, cs = constants(data)

    # ---- 3. FLIP ----
    flip = {"No Cache": (0.0, 0.0)}
    if args.flip_root:
        ref = os.path.join(args.flip_root, "p3_nocache")
        for name in data:
            d = os.path.join(args.flip_root, f"p3_{data[name]['prefix']}")
            if name == "No Cache" or not os.path.isdir(d):
                continue
            s = flip_scores(ref, d)
            flip[name] = (s.mean(), s.max())
            with open(os.path.join(args.out, f"flip_{data[name]['prefix']}.csv"), "w", newline="") as fh:
                csv.writer(fh).writerows([["frame_index", "flip"]] + [[i + 2, f"{x:.5f}"] for i, x in enumerate(s)])
            print(f"  FLIP {name}: mean {s.mean():.4f}  worst {s.max():.4f}  ({len(s)} frames)")

    # ---- 4. tables ----
    main_rows, pred_rows, rep_rows = [], [], []
    for name, d in data.items():
        s = d["stats"]
        pm, pw = predict(d["kind"], d["n"], R, cw, cs)
        me, mw = d["mask"]
        fm, fw = flip.get(name, (np.nan, np.nan))
        main_rows.append([name, len(d["runs"]), fmt(s["mean"]), fmt(s["p50"]), fmt(s["p95"]), fmt(s["p99"]),
                          fmt(s["max"]), fmt(s["jitter"]), fmt(s["over_budget_pct"]),
                          fmt(me, 2), fmt(mw, 2), fmt(fm, 4), fmt(fw, 4), fmt(d["mem"], 0)])
        if not np.isnan(pm):
            # worst-frame check uses p99, so one noisy frame doesn't decide it; max is shown too
            ok = abs(pm - s["mean"]) <= 2.0 and abs(pw - s["p99"]) <= 2.0
            pred_rows.append([name, fmt(pm), fmt(s["mean"]), fmt(s["mean"] - pm), fmt(pw), fmt(s["p99"]),
                              fmt(s["p99"] - pw), fmt(s["max"]), "yes" if ok else "no"])
        if len(d["runs"]) > 1:
            for key in ["mean", "p95", "p99", "max"]:
                v = [p[key] for p in d["per_repeat"]]
                rep_rows.append([name, key, len(v), fmt(np.mean(v)), fmt(np.std(v)), fmt(min(v)), fmt(max(v))])

    write_table(os.path.join(args.out, "final_table"),
                ["policy", "repeats", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "jitter_ms",
                 "pct_frames_over_33ms", "mask_px_changed_mean_pct", "mask_px_changed_worst_pct",
                 "flip_mean", "flip_worst", "peak_gpu_mem_mb"], main_rows)
    write_table(os.path.join(args.out, "predicted_vs_measured"),
                ["policy", "pred_mean_ms", "meas_mean_ms", "mean_err_ms", "pred_worst_ms", "meas_p99_ms",
                 "p99_err_ms", "meas_max_ms", "within_2ms"], pred_rows)
    write_table(os.path.join(args.out, "repeat_spread"),
                ["policy", "stat", "repeats", "mean_ms", "std_ms", "min_ms", "max_ms"], rep_rows)
    with open(os.path.join(args.out, "constants.txt"), "w") as fh:
        fh.write(f"refresh frame R (No Cache mean)                  {R:.2f} ms\n"
                 f"cached frame, unused 3D work kept (Every-5)      {cw:.2f} ms\n"
                 f"cached frame, unused 3D work skipped (+skip)     {cs:.2f} ms\n"
                 f"refresh work spread by pipe3d = R - cached(skip) {R - cs:.2f} ms\n"
                 f"model: Every-N mean = (R + (N-1) c) / N, worst = R;  pipe-G frame = c + (R - c) / G\n")

    # ---- 5. figures ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    NAVY, BLUE, ORANGE, GREY = "#14213d", "#3a6ea5", "#e07a2f", "#9aa0a6"

    # (a) latency trace: spike vs flat
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name, col in [("No Cache", GREY), ("Every-5 + skip", ORANGE), ("pipe3d-5", BLUE)]:
        if name in data:
            t = data[name]["runs"][0]["t"][:60]
            ax.plot(np.arange(2, 2 + len(t)), t, label=name, color=col, lw=1.8)
    ax.axhline(BUDGET_MS, color=NAVY, ls="--", lw=1); ax.text(61, BUDGET_MS + 2, "30 fps budget", ha="right", fontsize=10)
    ax.set_xlabel("frame"); ax.set_ylabel("frame time (ms)"); ax.set_ylim(0, 120)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_latency_trace.png"), dpi=220); plt.close(fig)

    # (b) trade-off: worst frame vs error (FLIP if every point has it, else mask pixels changed)
    use_flip = all(name in flip for name in data if name != "Delta-L")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for name, d in data.items():
        y = flip.get(name, (np.nan,))[0] if use_flip else d["mask"][0]
        if np.isnan(y) or name == "Every-5 + skip":   # same output as Every-5
            continue
        ours = name.startswith("pipe3d")
        ax.scatter(d["stats"]["max"], y, s=70, color=BLUE if ours else ORANGE, zorder=3)
        ax.annotate(name, (d["stats"]["max"], y), textcoords="offset points", xytext=(-6, 6), ha="right", fontsize=9)
    ax.axvline(BUDGET_MS, color=NAVY, ls="--", lw=1)
    ax.set_xlabel("worst frame (ms), left is smoother")
    ax.set_ylabel("mean FLIP vs No Cache" if use_flip else "mask pixels changed vs No Cache (%)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_tradeoff.png"), dpi=220); plt.close(fig)

    # (c) predicted vs measured
    if pred_rows:
        pm = [float(r[1]) for r in pred_rows]; mm = [float(r[2]) for r in pred_rows]
        pw = [float(r[4]) for r in pred_rows]; mw = [float(r[5]) for r in pred_rows]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(pm, mm, label="mean", color=BLUE, zorder=3)
        ax.scatter(pw, mw, label="worst (p99)", color=ORANGE, marker="s", zorder=3)
        lim = [0, max(pm + mm + pw + mw) * 1.08]
        ax.plot(lim, lim, color=GREY, lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("predicted (ms)"); ax.set_ylabel("measured (ms)"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_predicted_vs_measured.png"), dpi=220); plt.close(fig)

    for f in ["constants.txt", "final_table.md", "predicted_vs_measured.md", "repeat_spread.md"]:
        print(open(os.path.join(args.out, f)).read())
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Generate the README images from committed artifacts and a real CLI run.

Every number rendered here comes from committed JSON produced by actual runs
(reports/champion_report.json, reports/backtest_records.json) or from the
verbatim stdout and stderr of a live backtest. No text or figure in
docs/images/ is hand-written.

The terminal capture runs the pipeline in a throwaway directory with a copy of
config/default.yaml, so regenerating the images never overwrites the committed
artifacts in reports/ and benchmark/results/. The run is a documented subset
(one SKU per segment, all three models, 6 folds each); the full 20-SKU run is
the same command without --skus and takes about 92 s.

Usage:
    python scripts/make_readme_images.py                 # run the CLI, then draw
    python scripts/make_readme_images.py --capture-only  # only the terminal shot
    python scripts/make_readme_images.py --reuse-capture # redraw from the saved
                                                         # transcript (no CLI run)

Requires the docs extra: pip install -e ".[docs]"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "images"
TRANSCRIPT = OUT / "cli_backtest.txt"
SCRATCH = Path("/tmp/rx-readme-capture")

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BLUE = "#2563eb"
LIGHT_BLUE = "#93c5fd"
RED = "#dc2626"
GREY = "#94a3b8"
GREEN = "#16a34a"

CAPTURE_SKUS = ["SKU-01", "SKU-06", "SKU-10", "SKU-13", "SKU-16", "SKU-19"]
TERM_WIDTH = 100
MAX_LINES = 40


def load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


# --------------------------------------------------------------------------- #
# chart 1: champion vs seasonal-naive baseline on the holdout window
# --------------------------------------------------------------------------- #
def champion_vs_baseline_chart() -> None:
    report = load("reports/champion_report.json")
    segments = report["segment_summary"]
    holdout = report["holdout"]
    horizon = report["config"]["horizon"]
    seed = report["config"]["seed"]

    labels = [s["segment"].replace("_", "\n") for s in segments]
    champ = [s["mean_test_mase_champion"] for s in segments]
    base = [s["mean_test_mase_baseline"] for s in segments]
    wins = [(s["champion_beats_baseline"], s["n_skus"]) for s in segments]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), width_ratios=[1.15, 1])

    x = range(len(segments))
    w = 0.38
    b1 = ax1.bar([i - w / 2 for i in x], champ, w, label="selected champion", color=BLUE)
    b2 = ax1.bar([i + w / 2 for i in x], base, w, label="seasonal-naive baseline",
                 color=LIGHT_BLUE)
    ax1.bar_label(b1, fmt="%.3f", fontsize=8, padding=1)
    ax1.bar_label(b2, fmt="%.3f", fontsize=8, padding=1)
    top = max(base) * 1.42
    for i, (k, n) in enumerate(wins):
        color = RED if k < n - k else "#334155"
        ax1.annotate(f"wins {k}/{n}", (i, max(champ[i], base[i])), xytext=(0, 16),
                     textcoords="offset points", ha="center", fontsize=8.5, color=color)
    ax1.axhline(1.0, ls=":", color=GREY, lw=1.2,
                label="MASE = 1.0: no better than the naive scaling series")
    ax1.set_xticks(list(x), labels, fontsize=8.5)
    ax1.set_ylim(0, top)
    ax1.set_ylabel("mean test MASE (lower is better, unitless)")
    ax1.set_xlabel("demand segment")
    ax1.set_title("Mean holdout MASE by segment", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    rows = sorted(holdout.values(), key=lambda v: v["baseline_test_mase"] - v["test_mase"])
    names = [r["sku_id"] for r in rows]
    delta = [round(r["test_mase"] - r["baseline_test_mase"], 4) for r in rows]
    colors = []
    for r, d in zip(rows, delta, strict=True):
        if d > 0:
            colors.append(RED)
        elif r["champion"] == "seasonal_naive":
            colors.append(GREY)
        else:
            colors.append(GREEN)
    ax2.barh(names, delta, color=colors, height=0.68)
    ax2.axvline(0, color="#334155", lw=1)
    ax2.invert_yaxis()
    ax2.set_xlabel("test MASE of champion minus test MASE of baseline")
    ax2.set_title("Per-SKU margin over the baseline", fontsize=11)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.grid(axis="x", alpha=0.25)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREEN),
        plt.Rectangle((0, 0), 1, 1, color=GREY),
        plt.Rectangle((0, 0), 1, 1, color=RED),
    ]
    n_win = sum(1 for d in delta if d < 0)
    n_tie = sum(1 for r, d in zip(rows, delta, strict=True) if d == 0)
    n_loss = sum(1 for d in delta if d > 0)
    losers = ", ".join(
        f"{r['sku_id']} ({r['champion']})" for r, d in zip(rows, delta, strict=True) if d > 0
    )
    ax2.legend(
        handles,
        [
            f"champion beats the baseline ({n_win} SKUs)",
            f"baseline was itself the champion, exact tie ({n_tie} SKUs)",
            f"champion lost to the baseline on holdout ({n_loss}: {losers})",
        ],
        loc="upper left", fontsize=7.8,
    )
    ax2.set_xlim(min(delta) * 1.08, max(max(delta) * 2.6, 0.05))
    for r, d in zip(rows, delta, strict=True):
        if d > 0:
            ax2.annotate(f"+{d:.3f}", (d, r["sku_id"]), xytext=(4, 0),
                         textcoords="offset points", va="center", fontsize=8, color=RED)

    fig.suptitle(
        f"Champion vs seasonal-naive baseline on the untouched {horizon}-week holdout window, "
        "20 SKUs",
        fontsize=12.5,
    )
    fig.text(
        0.5, 0.012,
        "Source: reports/champion_report.json, committed run of 'rx-forecast all' at seed "
        f"{seed}. Synthetic seeded demand data; no commercial data. "
        "Champions are picked on validation folds only and scored once on the holdout.",
        ha="center", fontsize=7.8, color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.945))
    fig.savefig(OUT / "champion_vs_baseline.png", dpi=125)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# chart 2: forecast vs actual for the SKU where the champion lost the holdout
# --------------------------------------------------------------------------- #
def forecast_vs_actual_chart(sku: str = "SKU-15", context_weeks: int = 26) -> None:
    records = load("reports/backtest_records.json")["records"]
    report = load("reports/champion_report.json")
    entry = report["holdout"][sku]
    horizon = report["config"]["horizon"]
    champion = entry["champion"]

    test = {r["model"]: r for r in records if r["role"] == "test" and r["sku_id"] == sku}
    actual = test[champion]["actual"]

    with open(REPO / "data" / "sku_weekly_demand.csv", newline="", encoding="utf-8") as fh:
        panel = [r for r in csv.DictReader(fh) if r["sku_id"] == sku]
    weeks = [r["week"] for r in panel]
    history = [float(r["demand"]) for r in panel]
    hist_weeks = weeks[-(context_weeks + horizon):-horizon]
    hist_vals = history[-(context_weeks + horizon):-horizon]
    test_weeks = weeks[-horizon:]

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.plot(hist_weeks + test_weeks, hist_vals + actual, color="#0f172a", lw=1.8,
            marker="o", ms=3.5, label="actual weekly demand")
    ax.plot(test_weeks, test[champion]["forecast"], color=RED, lw=2, marker="s", ms=4,
            label=f"selected champion: {champion} (test MASE {entry['test_mase']:.3f})")
    ax.plot(test_weeks, test["seasonal_naive"]["forecast"], color=BLUE, lw=2, ls="--",
            marker="^", ms=4,
            label=f"seasonal-naive baseline (test MASE {entry['baseline_test_mase']:.3f})")
    band = ax.axvspan(test_weeks[0], test_weeks[-1], color="#fde68a", alpha=0.45,
                      label=f"{horizon}-week holdout window: scored once, "
                            "never used for selection")
    ax.axvline(hist_weeks[-1], color=GREY, lw=1, ls=":")
    ax.set_xlabel("week starting (weekly buckets)")
    ax.set_ylabel("demand (units per week)")
    ax.set_title(
        f"{sku} ({entry['segment']}): the validation winner that lost the holdout\n"
        f"{champion.upper()} was picked on validation MASE "
        f"{entry['val_mase_champion']:.3f}, then scored "
        f"{entry['test_mase']:.3f} on test against the baseline's "
        f"{entry['baseline_test_mase']:.3f}",
        fontsize=11,
    )
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    for i, lbl in enumerate(ax.get_xticklabels()):
        lbl.set_visible(i % 2 == 0)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 3, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower left", fontsize=8.5)
    assert band is not None
    ax.grid(alpha=0.25)
    fig.text(
        0.5, 0.015,
        "Source: reports/backtest_records.json (test-role records) and "
        "data/sku_weekly_demand.csv, committed run at seed 42. Synthetic seeded data.",
        ha="center", fontsize=7.8, color="#475569",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(OUT / "forecast_vs_actual_sku15.png", dpi=125)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# terminal capture of a real backtest run
# --------------------------------------------------------------------------- #
def run_cli() -> str:
    """Run the pipeline in a scratch directory and return verbatim stderr+stdout."""
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    (SCRATCH / "config").mkdir(parents=True)
    cfg = SCRATCH / "config" / "default.yaml"
    shutil.copy(REPO / "config" / "default.yaml", cfg)

    env = dict(os.environ, RX_CONFIG=str(cfg))
    cmd = [sys.executable, "-m", "rx_forecast.cli", "all", "--skus", *CAPTURE_SKUS]
    proc = subprocess.run(cmd, cwd=SCRATCH, env=env, capture_output=True, text=True, check=True)
    # library logs go to stderr, the CLI summary to stdout, exactly as in a terminal
    return proc.stderr + proc.stdout


def _wrapped_len(text: str) -> int:
    return max(1, -(-len(text) // TERM_WIDTH))


def _elide(lines: list[str], keep_head: int = 9, keep_tail: int = 9) -> list[str]:
    """Drop whole log lines from the middle until the wrapped render fits MAX_LINES."""
    total = sum(_wrapped_len(ln) for ln in lines)
    if total <= MAX_LINES:
        return lines
    head, middle, tail = lines[:keep_head], lines[keep_head:-keep_tail], lines[-keep_tail:]
    dropped = 0
    while middle and sum(_wrapped_len(ln) for ln in head + middle + tail) + 1 > MAX_LINES:
        middle.pop(len(middle) // 2)
        dropped += 1
    marker = (
        f"... {dropped} log lines elided for this screenshot; "
        "full transcript in docs/images/cli_backtest.txt ..."
    )
    cut = len(middle) // 2
    return head + middle[:cut] + [marker] + middle[cut:] + tail


def terminal_capture(output: str) -> None:
    prompt = [
        "$ pip install -e '.[dev]'   # then, in a scratch dir so committed reports stay put:",
        "$ RX_CONFIG=/tmp/rx-readme-capture/config/default.yaml \\",
        "    python -m rx_forecast.cli all --skus " + " ".join(CAPTURE_SKUS),
    ]
    body = _elide(output.splitlines())
    source = [("prompt", ln) for ln in prompt] + [("out", ln) for ln in body]

    lines: list[tuple[str, str]] = []
    for kind, raw in source:
        rest = raw
        while len(rest) > TERM_WIDTH:  # wrap long lines exactly as a terminal would
            lines.append((kind, rest[:TERM_WIDTH]))
            rest = rest[TERM_WIDTH:]
        lines.append((kind, rest))

    font = ImageFont.truetype(MONO, 15)
    bold = ImageFont.truetype(MONO_BOLD, 15)
    ch_w = font.getbbox("M")[2]
    line_h, pad, bar_h = 22, 18, 34
    img_w = pad * 2 + ch_w * TERM_WIDTH
    img_h = bar_h + pad * 2 + line_h * len(lines)

    img = Image.new("RGB", (img_w, img_h), "#0d1117")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, img_w, bar_h), fill="#161b22")
    for i, color in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        cx = 18 + i * 22
        d.ellipse((cx, bar_h // 2 - 6, cx + 12, bar_h // 2 + 6), fill=color)
    d.text((img_w - pad - ch_w * 22, bar_h // 2 - 8), "rx-demand-forecast", font=font,
           fill="#6e7681")

    y = bar_h + pad
    for kind, text in lines:
        if kind == "prompt":
            d.text((pad, y), text, font=bold, fill="#7ee787")
        elif text.startswith("... "):
            d.text((pad, y), text, font=font, fill="#d29922")
        elif text.startswith(("dataset written", "reports written", "  ")):
            d.text((pad, y), text, font=bold, fill="#e6edf3")
        else:
            d.text((pad, y), text, font=font, fill="#9da5b4")
        y += line_h
    img.save(OUT / "cli_backtest.png", optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture-only", action="store_true",
                    help="run the CLI and render only the terminal screenshot")
    ap.add_argument("--reuse-capture", action="store_true",
                    help="redraw from docs/images/cli_backtest.txt instead of running the CLI")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.reuse_capture:
        output = TRANSCRIPT.read_text()
    else:
        output = run_cli()
        TRANSCRIPT.write_text(output)
    terminal_capture(output)

    if not args.capture_only:
        champion_vs_baseline_chart()
        forecast_vs_actual_chart()

    for f in sorted(OUT.glob("*.png")):
        print(f"{f.relative_to(REPO)}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

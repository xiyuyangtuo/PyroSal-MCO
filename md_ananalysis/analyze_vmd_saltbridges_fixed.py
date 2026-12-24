#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze all files whose names start with 'saltbr-' in the current directory.

Expected VMD format shown by the user:
    0 6.861703490830942
    1 7.727801446381435
The first column is treated as frame index/time, and the second column as
salt-bridge distance in Angstrom.

A residue pair is considered to form a salt bridge when distance <= cutoff.
Each saltbr-*.dat file represents one residue pair and is counted once per frame.

Outputs in ./saltbridge_analysis:
  saltbridge_pair_summary.csv
  saltbridge_count_per_frame.csv
  saltbridge_occupancy.png
  saltbridge_count_timeseries.png
  saltbridge_distance_traces.png
  parse_report.txt
"""

from pathlib import Path
import argparse
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_distance_file(path):
    """Read VMD two-column numeric file; skip blank, comment, and header lines."""
    frames = []
    distances = []
    skipped = 0

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(("#", "@", ";", "//")):
                continue

            fields = re.split(r"[\s,]+", line)
            if len(fields) < 2:
                skipped += 1
                continue

            try:
                frame = float(fields[0])
                distance = float(fields[1])
            except ValueError:
                skipped += 1
                continue

            if not np.isfinite(frame) or not np.isfinite(distance):
                skipped += 1
                continue

            frames.append(frame)
            distances.append(distance)

    if not frames:
        return None, None, skipped, "No valid two-column numeric data"

    return np.asarray(frames), np.asarray(distances), skipped, ""


def longest_true_run(values):
    best = current = 0
    for value in values:
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def main():
    parser = argparse.ArgumentParser(
        description="Analyze all saltbr-*.dat files from VMD."
    )
    parser.add_argument(
        "--input-dir", default=".",
        help="Directory containing saltbr-*.dat files (default: current directory)"
    )
    parser.add_argument(
        "--output-dir", default="saltbridge_analysis",
        help="Output directory (default: ./saltbridge_analysis)"
    )
    parser.add_argument(
        "--cutoff", type=float, default=4.0,
        help="Salt-bridge distance cutoff in Angstrom (default: 4.0)"
    )
    parser.add_argument(
        "--time-step-ps", type=float, default=None,
        help="Optional frame interval in ps; if provided, output time_ps = frame_index * interval"
    )
    parser.add_argument(
        "--min-occupancy", type=float, default=0.0,
        help="Only include pairs with occupancy >= this percentage in occupancy plot"
    )
    parser.add_argument(
        "--top", type=int, default=40,
        help="Maximum number of residue pairs displayed in occupancy plot (default: 40)"
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read ALL files whose basename starts with saltbr- and whose suffix is .dat.
    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.name.startswith("saltbr-") and p.suffix.lower() == ".dat"
    )
    if not files:
        sys.exit(f"ERROR: No files matching {input_dir}/saltbr-*.dat")

    pair_data = {}
    report_lines = []
    for path in files:
        frames, distances, skipped, error = read_distance_file(path)
        if error:
            report_lines.append(f"SKIP {path.name}: {error}; skipped_lines={skipped}")
            continue

        # Use filename after 'saltbr-' as residue-pair identifier.
        pair = path.stem[len("saltbr-"):]
        present = distances <= args.cutoff
        pair_data[pair] = {
            "frames": frames,
            "distance": distances,
            "present": present,
            "file": path.name,
        }

        report_lines.append(
            f"OK {path.name}: n={len(distances)}, "
            f"occupancy={100.0 * present.mean():.2f}%, "
            f"min_distance={distances.min():.3f} A, "
            f"max_distance={distances.max():.3f} A, "
            f"skipped_lines={skipped}"
        )

    if not pair_data:
        (output_dir / "parse_report.txt").write_text(
            "\n".join(report_lines) + "\n", encoding="utf-8"
        )
        sys.exit("ERROR: No valid saltbr-*.dat files were parsed.")

    # Summary for every residue pair.
    summary_rows = []
    for pair, data in pair_data.items():
        dist = data["distance"]
        present = data["present"]
        summary_rows.append({
            "residue_pair": pair,
            "file": data["file"],
            "n_frames": len(dist),
            "cutoff_A": args.cutoff,
            "occupancy_percent": 100.0 * float(present.mean()),
            "frames_present": int(present.sum()),
            "mean_distance_A": float(dist.mean()),
            "median_distance_A": float(np.median(dist)),
            "min_distance_A": float(dist.min()),
            "max_distance_A": float(dist.max()),
            "longest_continuous_frames": longest_true_run(present),
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        "occupancy_percent", ascending=False
    )
    summary.to_csv(output_dir / "saltbridge_pair_summary.csv", index=False)

    # Occupancy bar plot.
    shown = summary[summary["occupancy_percent"] >= args.min_occupancy].head(10)
    if not shown.empty:
        plot_data = shown.sort_values("occupancy_percent", ascending=True)
        height = max(4.5, 0.28 * len(plot_data))
        fig, ax = plt.subplots(figsize=(6, height))
        ax.barh(plot_data["residue_pair"], plot_data["occupancy_percent"])
        ax.set_xlabel(f"Occupancy (%) [distance ≤ {args.cutoff:.1f} Å]")
        ax.set_ylabel("Residue pair")
        ax.set_xlim(0, 100)
        ax.set_title("Salt-bridge occupancy")
        fig.tight_layout()
        fig.savefig(output_dir / "saltbridge_occupancy.png", dpi=300)
        plt.close(fig)

    # Distance traces for the top 25 pairs by occupancy.
    top_pairs = summary.head(min(25, len(summary)))["residue_pair"].tolist()
    fig, ax = plt.subplots(figsize=(12, 6))
    for pair in top_pairs:
        data = pair_data[pair]
        ax.plot(data["frames"], data["distance"], linewidth=0.7, label=pair)
    ax.axhline(args.cutoff, linestyle="--", linewidth=1.2,
               label=f"Cutoff {args.cutoff:.1f} Å")
    ax.set_xlabel("Frame index (first column of VMD file)")
    ax.set_ylabel("Distance (Å)")
    ax.set_title("Salt-bridge distances (top pairs by occupancy)")
    if len(top_pairs) <= 12:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "saltbridge_distance_traces.png", dpi=300)
    plt.close(fig)

    # Count salt bridges per frame only when every file has matching frame indices.
    lengths_equal = len({len(d["frames"]) for d in pair_data.values()}) == 1
    frames_equal = False
    if lengths_equal:
        reference_frames = next(iter(pair_data.values()))["frames"]
        frames_equal = all(
            np.array_equal(d["frames"], reference_frames)
            for d in pair_data.values()
        )

    if lengths_equal and frames_equal:
        total_count = np.zeros(len(reference_frames), dtype=int)
        for data in pair_data.values():
            total_count += data["present"].astype(int)

        count_df = pd.DataFrame({
            "frame": reference_frames,
            "saltbridge_count": total_count,
        })
        if args.time_step_ps is not None:
            count_df["time_ps"] = reference_frames * args.time_step_ps
        count_df.to_csv(output_dir / "saltbridge_count_per_frame.csv", index=False)

        x_label = "Time (ps)" if args.time_step_ps is not None else "Frame index"
        x_values = (
            reference_frames * args.time_step_ps
            if args.time_step_ps is not None
            else reference_frames
        )
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.plot(x_values, total_count, linewidth=0.8)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Number of salt bridges")
        ax.set_title(f"Salt bridges per frame (cutoff {args.cutoff:.1f} Å)")
        fig.tight_layout()
        fig.savefig(output_dir / "saltbridge_count_timeseries.png", dpi=300)
        plt.close(fig)
    else:
        report_lines.append(
            "WARNING: Total salt bridges per frame were not calculated because "
            "the files do not have identical frame-index columns and row counts."
        )

    # Flag unusually short distances for manual inspection.
    short_pairs = summary[summary["min_distance_A"] < 1.5]
    if not short_pairs.empty:
        names = [
            f"{r.residue_pair} ({r.min_distance_A:.3f} A)"
            for r in short_pairs.itertuples()
        ]
        report_lines.append(
            "WARNING: Minimum distance < 1.5 A found for: " + ", ".join(names)
            + ". Check VMD atom selections and distance calculation."
        )

    with (output_dir / "parse_report.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Input directory: {input_dir}\n")
        handle.write(f"Output directory: {output_dir}\n")
        handle.write(f"Cutoff: {args.cutoff:.2f} A\n")
        handle.write(f"Files found: {len(files)}\n")
        handle.write(f"Files parsed: {len(pair_data)}\n\n")
        handle.write("\n".join(report_lines))
        handle.write("\n")

    print(f"Files found: {len(files)}")
    print(f"Files parsed: {len(pair_data)}")
    print(f"Distance cutoff: {args.cutoff:.2f} Å")
    print(f"Output directory: {output_dir}")
    print("\nGenerated files:")
    print("  saltbridge_pair_summary.csv")
    print("  saltbridge_occupancy.png")
    print("  saltbridge_distance_traces.png")
    if (output_dir / "saltbridge_count_per_frame.csv").exists():
        print("  saltbridge_count_per_frame.csv")
        print("  saltbridge_count_timeseries.png")
    print("  parse_report.txt")
    print("\nTop 10 pairs by occupancy:")
    print(summary[[
        "residue_pair", "occupancy_percent", "mean_distance_A", "min_distance_A"
    ]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

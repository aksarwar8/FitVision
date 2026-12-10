"""Draw angle trajectories from saved features without opening a window."""

from pathlib import Path

import numpy as np

from .feature_io import read_angle_rows


def plot_angles(source: Path, output: Path, joints: list[str]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if output.suffix.lower() != ".png":
        raise ValueError("Angle plots require a .png output filename.")

    series = [
        f"{side}_{joint}_{key}_deg"
        for joint in joints
        for side in ("left", "right")
        for key in ("raw", "smoothed")
    ]
    try:
        rows = [
            [float(row["timestamp_ms"]) / 1000]
            + [float(row[key]) if row[key] not in ("", None) else np.nan for key in series]
            for row in read_angle_rows(source)
        ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Input does not contain the requested FitVision angle columns.") from exc
    if not rows:
        raise ValueError("The feature export contains no frame records.")
    time_s, *angles = np.asarray(rows, dtype=float).T
    if not np.isfinite(time_s).all() or time_s[0] < 0 or np.any(np.diff(time_s) <= 0):
        raise ValueError("Plot timestamps must be finite, nonnegative and strictly increasing.")

    figure = Figure(figsize=(10, 2.3 * len(joints) + 0.9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(joints), 1, sharex=True, squeeze=False)[:, 0]
    figure.suptitle("Joint angle trajectories")
    for i, (joint, axis) in enumerate(zip(joints, axes, strict=True)):
        for offset, (side, color) in enumerate((("Left", "#0072B2"), ("Right", "#B44C00"))):
            raw, smooth = angles[i * 4 + offset * 2:i * 4 + offset * 2 + 2]
            axis.plot(time_s, raw, color=color, alpha=0.6, linestyle="--", label=f"{side} raw")
            axis.plot(time_s, smooth, color=color, linewidth=1.6, label=f"{side} smoothed")
        axis.set_ylabel(f"{joint.capitalize()} (°)")
        axis.set_ylim(-2, 182)
        axis.grid(alpha=0.24)
        if not any(np.isfinite(values).any() for values in angles[i * 4:i * 4 + 4]):
            axis.text(0.5, 0.5, "No valid measurements", transform=axis.transAxes, ha="center")
    axes[0].legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    axes[-1].set_xlabel("Video time (s)")
    with output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=140)

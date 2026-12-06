"""Headless matplotlib figures for the T1 dual-arm library and joint paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_WRIST_COLOR = {"left_wrist": "#1f77b4", "right_wrist": "#d62728"}
_HOME_COLOR = "#1a1a1a"


def _pyplot():
  import matplotlib

  matplotlib.use("Agg", force=False)
  import matplotlib.pyplot as plt

  return plt


def _line(axis, points, columns, **style):
  points = np.asarray(points, dtype=np.float64)
  if len(columns) == 3:
    axis.plot(points[:, 0], points[:, 1], points[:, 2], **style)
  else:
    axis.plot(points[:, columns[0]], points[:, columns[1]], **style)


def _scatter(axis, points, columns, **style):
  points = np.asarray(points, dtype=np.float64)
  if len(columns) == 3:
    axis.scatter(points[:, 0], points[:, 1], points[:, 2], **style)
  else:
    axis.scatter(points[:, columns[0]], points[:, columns[1]], **style)


def _draw_skeleton(
  axis, chains, columns, *, color, lw, alpha, label, zorder, outline=False
):
  first = True
  for points in chains.values():
    if outline:
      _line(
        axis,
        points,
        columns,
        color="white",
        lw=lw + 2.6,
        alpha=1.0,
        zorder=zorder,
        solid_capstyle="round",
      )
    _line(
      axis,
      points,
      columns,
      color=color,
      lw=lw,
      alpha=alpha,
      label=label if first else None,
      zorder=zorder,
      solid_capstyle="round",
    )
    first = False


def _short_label(label: str) -> str:
  if "#" in label:
    return "#" + label.rsplit("#", 1)[1]
  return label


def _figure_legend(figure, axis, *, y, ncol, loc="upper center"):
  seen = set()
  handles, labels = [], []
  for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
    if not label or label in seen:
      continue
    seen.add(label)
    handles.append(handle)
    labels.append(label)
  if not handles:
    return
  figure.legend(
    handles,
    labels,
    loc=loc,
    ncol=min(ncol, len(handles)),
    fontsize=8,
    frameon=False,
    bbox_to_anchor=(0.5, y),
  )


def _limits(points):
  points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
  low = points.min(axis=0)
  high = points.max(axis=0)
  center = (low + high) / 2
  span = max(float(np.max(high - low)) * 1.2, 0.2)
  return center, span / 2


def _apply_limits(axis, columns, center, half):
  if len(columns) == 3:
    axis.set_xlim(center[0] - half, center[0] + half)
    axis.set_ylim(center[1] - half, center[1] + half)
    axis.set_zlim(center[2] - half, center[2] + half)
    axis.set_box_aspect((1, 1, 1))
    return
  axis.set_xlim(center[columns[0]] - half, center[columns[0]] + half)
  axis.set_ylim(center[columns[1]] - half, center[columns[1]] + half)
  axis.set_aspect("equal", adjustable="box")


def _view_specs(figure, grid):
  return (
    (
      figure.add_subplot(grid[0, 0], projection="3d"),
      (0, 1, 2),
      "x (m)",
      "y (m)",
      "z (m)",
    ),
    (figure.add_subplot(grid[0, 1]), (0, 1), "x (m)", "y (m)", None),
    (figure.add_subplot(grid[0, 2]), (0, 2), "x (m)", "z (m)", None),
    (figure.add_subplot(grid[0, 3]), (1, 2), "y (m)", "z (m)", None),
  )


def _label_axes(axis, xlabel, ylabel, zlabel):
  axis.set_xlabel(xlabel)
  axis.set_ylabel(ylabel)
  if zlabel is not None:
    axis.set_zlabel(zlabel)


def _save(figure, output: Path) -> Path:
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(output, dpi=140, bbox_inches="tight")
  _pyplot().close(figure)
  return output


def plot_wrist_cloud(
  sample, output: Path, *, home=None, title: str | None = None
) -> Path:
  """Save 3D and planar views of wrist positions, with the home skeleton when given."""
  plt = _pyplot()
  if title is None:
    title = (
      f"Wrists around the home pose, chassis motion removed ({sample.shown}/{sample.kept})"
      if home is not None
      else f"T1 dual-arm library wrists ({sample.shown}/{sample.kept})"
    )
  figure = plt.figure(figsize=(12.8, 4.4))
  grid = figure.add_gridspec(1, 4, wspace=0.28)
  chunks = [
    np.asarray(points).reshape(-1, 3) for points in sample.wrist_positions.values()
  ]
  if home is not None:
    chunks.extend(np.asarray(points).reshape(-1, 3) for points in home.chains.values())
  center, half = _limits(np.concatenate(chunks, axis=0))
  for axis, columns, xlabel, ylabel, zlabel in _view_specs(figure, grid):
    if home is not None:
      _draw_skeleton(
        axis,
        home.chains,
        columns,
        color=_HOME_COLOR,
        lw=3.0,
        alpha=1.0,
        label="home pose",
        zorder=5,
        outline=True,
      )
      for name, point in home.wrist_positions.items():
        _scatter(
          axis,
          np.asarray(point)[None, :],
          columns,
          s=160,
          marker="*",
          c=_WRIST_COLOR.get(name, "#333333"),
          edgecolors="black",
          linewidths=0.6,
          zorder=6,
          label=f"home {name.removesuffix('_wrist')}",
        )
    for name, points in sample.wrist_positions.items():
      _scatter(
        axis,
        points,
        columns,
        s=6,
        alpha=0.35,
        c=_WRIST_COLOR.get(name, "#333333"),
        linewidths=0,
        zorder=2,
        label=name,
      )
    _label_axes(axis, xlabel, ylabel, zlabel)
    _apply_limits(axis, columns, center, half)
  _figure_legend(figure, figure.axes[-1], y=0.0, ncol=5, loc="lower center")
  figure.suptitle(title)
  figure.subplots_adjust(left=0.04, right=0.98, bottom=0.16, top=0.88, wspace=0.32)
  return _save(figure, output)


def _home_mark(axis, home, index, *, vertical: bool):
  if home is None:
    return None
  if len(home) <= index:
    raise ValueError("Home joint values do not match the plotted joints")
  value = float(home[index])
  style = {"color": _HOME_COLOR, "ls": "--", "lw": 1.0, "zorder": 3}
  if vertical:
    axis.axvline(value, label="home" if index == 0 else None, **style)
  else:
    axis.axhline(value, label="home" if index == 0 else None, **style)
  return value


def plot_joint_histograms(
  names, values, output: Path, *, title: str, home=None
) -> Path:
  """One histogram per joint. ``values`` is ``[N, J]`` in radians or metres."""
  plt = _pyplot()
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  count = len(names)
  columns = 7 if count > 7 else max(count, 1)
  rows = int(np.ceil(count / columns))
  figure, axes = plt.subplots(
    rows, columns, figsize=(2.1 * columns, 2.15 * rows), squeeze=False
  )
  flat = axes.ravel()
  for index, name in enumerate(names):
    axis = flat[index]
    column = values[:, index]
    axis.hist(column, bins=40, color="#4c78a8", linewidth=0)
    mark = _home_mark(axis, home, index, vertical=True)
    axis.set_title(name.removeprefix("astribot_"), fontsize=8)
    axis.tick_params(labelsize=7)
    low, high = float(np.min(column)), float(np.max(column))
    if mark is not None:
      low, high = min(low, mark), max(high, mark)
    if high <= low:
      high = low + 1.0
    axis.set_xlim(low, high)
  for axis in flat[count:]:
    axis.axis("off")
  if home is not None and count:
    flat[0].legend(fontsize=7)
  figure.suptitle(title)
  figure.tight_layout()
  figure.savefig(output, dpi=140)
  plt.close(figure)
  return output


def plot_joint_paths(paths, output: Path, *, title: str, home=None) -> Path:
  """Overlay actual joint trajectories. Every path must share the same joint order."""
  plt = _pyplot()
  if not paths:
    raise ValueError("No trajectories to plot")
  names = paths[0].joint_names
  for path in paths[1:]:
    if path.joint_names != names:
      raise ValueError(f"{path.label} joints differ from {paths[0].label}")
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  count = len(names)
  columns = 7 if count > 7 else max(count, 1)
  rows = int(np.ceil(count / columns))
  figure, axes = plt.subplots(
    rows, columns, figsize=(2.4 * columns, 2.2 * rows), sharex=True, squeeze=False
  )
  colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
  flat = axes.ravel()
  for index, name in enumerate(names):
    axis = flat[index]
    series_values = []
    for series_index, series in enumerate(paths):
      axis.plot(
        series.time_s,
        series.joint_pos[:, index],
        color=colors[series_index % len(colors)],
        linewidth=1.4,
        label=series.label if index == 0 else None,
      )
      series_values.append(series.joint_pos[:, index])
    mark = _home_mark(axis, home, index, vertical=False)
    low = min(float(np.min(column)) for column in series_values)
    high = max(float(np.max(column)) for column in series_values)
    if mark is not None:
      low, high = min(low, mark), max(high, mark)
    pad = 0.08 * max(high - low, 1e-3)
    axis.set_ylim(low - pad, high + pad)
    axis.set_title(name.removeprefix("astribot_"), fontsize=8)
    axis.tick_params(labelsize=7)
    axis.grid(True, linewidth=0.3, alpha=0.5)
  for axis in flat[count:]:
    axis.axis("off")
  flat[0].legend(fontsize=7, loc="best")
  figure.suptitle(title)
  figure.tight_layout()
  figure.savefig(output, dpi=140)
  plt.close(figure)
  return output


def _sample_frames(count: int, limit: int = 12) -> list[int]:
  if count <= limit:
    return list(range(count))
  picked = np.round(np.linspace(0, count - 1, limit)).astype(int)
  return [int(index) for index in dict.fromkeys(picked.tolist())]


def _arrow(axis, start, end, columns, color):
  if len(columns) == 3:
    delta = end - start
    if float(np.linalg.norm(delta)) < 1e-4:
      return
    axis.quiver(
      start[0],
      start[1],
      start[2],
      delta[0],
      delta[1],
      delta[2],
      color=color,
      arrow_length_ratio=0.25,
      linewidth=1.0,
    )
    return
  start_xy = (float(start[columns[0]]), float(start[columns[1]]))
  end_xy = (float(end[columns[0]]), float(end[columns[1]]))
  if float(np.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])) < 1e-4:
    return
  axis.annotate(
    "",
    xy=end_xy,
    xytext=start_xy,
    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0},
    zorder=4,
  )


def _draw_motion(axis, motion, columns, *, color, annotate: bool):
  for frame in range(len(motion.time_s)):
    alpha = 0.2 + 0.75 * (frame / max(len(motion.time_s) - 1, 1))
    _draw_skeleton(
      axis,
      {name: np.asarray(points)[frame] for name, points in motion.chains.items()},
      columns,
      color=color,
      lw=1.15,
      alpha=alpha,
      label=None,
      zorder=2,
    )
  for side, points in motion.wrists.items():
    points = np.asarray(points, dtype=np.float64)
    _line(
      axis,
      points,
      columns,
      color=color,
      lw=1.6,
      ls="-" if side == "left_wrist" else "--",
      label=f"{_short_label(motion.label)} {side.removesuffix('_wrist')}",
      zorder=4,
    )
    if len(points) == 1:
      continue
    for frame in range(len(points) - 1):
      _arrow(axis, points[frame], points[frame + 1], columns, color)
    if annotate and side == "left_wrist" and len(points) <= 12:
      for frame, point in enumerate(points):
        if len(columns) == 3:
          axis.text(point[0], point[1], point[2], str(frame), fontsize=6, color=color)
        else:
          axis.annotate(
            str(frame),
            xy=(float(point[columns[0]]), float(point[columns[1]])),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=6,
            color=color,
          )


def plot_trajectory_motion(motions, output: Path, *, home, title: str) -> Path:
  """Draw how each trajectory moves, frame by frame, on the home-pose skeleton."""
  plt = _pyplot()
  if not motions:
    raise ValueError("No trajectories to plot")
  shown = _sample_frames(max(len(motion.time_s) for motion in motions))
  figure = plt.figure(figsize=(2.2 * max(len(shown), 4), 8.1))
  outer = figure.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.32)
  top = outer[0, 0].subgridspec(1, 4, wspace=0.28)
  bottom = outer[1, 0].subgridspec(1, len(shown), wspace=0.18)
  chunks = [np.asarray(points).reshape(-1, 3) for points in home.chains.values()]
  for motion in motions:
    chunks.extend(
      np.asarray(points).reshape(-1, 3) for points in motion.chains.values()
    )
  center, half = _limits(np.concatenate(chunks, axis=0))
  colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
  overview = _view_specs(figure, top)
  for axis, columns, xlabel, ylabel, zlabel in overview:
    _draw_skeleton(
      axis,
      home.chains,
      columns,
      color=_HOME_COLOR,
      lw=2.2,
      alpha=0.9,
      label="home pose",
      zorder=1,
    )
    for index, motion in enumerate(motions):
      _draw_motion(
        axis,
        motion,
        columns,
        color=colors[index % len(colors)],
        annotate=zlabel is None,
      )
    _label_axes(axis, xlabel, ylabel, zlabel)
    _apply_limits(axis, columns, center, half)
  _figure_legend(figure, overview[1][0], y=0.955, ncol=5)
  front = (1, 2)
  for panel, frame in enumerate(shown):
    axis = figure.add_subplot(bottom[0, panel])
    _draw_skeleton(
      axis,
      home.chains,
      front,
      color=_HOME_COLOR,
      lw=1.3,
      alpha=0.9,
      label=None,
      zorder=1,
    )
    for index, motion in enumerate(motions):
      if frame >= len(motion.time_s):
        continue
      _draw_skeleton(
        axis,
        {name: np.asarray(points)[frame] for name, points in motion.chains.items()},
        front,
        color=colors[index % len(colors)],
        lw=1.6,
        alpha=1.0,
        label=None,
        zorder=2,
      )
    if frame < len(motions[0].time_s):
      axis.set_title(f"{frame}  t={float(motions[0].time_s[frame]):.2f}s", fontsize=8)
    else:
      axis.set_title(str(frame), fontsize=8)
    axis.set_xlabel("y (m)", fontsize=7)
    axis.set_ylabel("z (m)" if panel == 0 else "", fontsize=7)
    axis.tick_params(labelsize=6)
    _apply_limits(axis, front, center, half)
  figure.suptitle(title, y=0.995)
  figure.subplots_adjust(left=0.04, right=0.99, bottom=0.05, top=0.88)
  return _save(figure, output)


def _media_tag(relative: Path) -> str:
  name = relative.as_posix()
  if relative.suffix.lower() in {".mp4", ".webm", ".ogg"}:
    return (
      f"<video src='{name}' controls loop autoplay muted "
      "style='max-width:100%'></video>"
    )
  return f"<img src='{name}' style='max-width:100%'>"


def write_index(directory: Path, images: list[Path], heading: str) -> Path:
  directory = Path(directory)
  directory.mkdir(parents=True, exist_ok=True)
  lines = [
    "<!DOCTYPE html>",
    "<meta charset='utf-8'>",
    f"<title>{heading}</title>",
    f"<h1>{heading}</h1>",
  ]
  for image in images:
    relative = Path(image).resolve().relative_to(directory.resolve())
    lines.append(f"<h2>{relative.stem}</h2>")
    lines.append(_media_tag(relative))
  target = directory / "index.html"
  target.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return target

"""
03_batch_yolo_detection.py
-----------------------------
Automated microparticle detection and coordinate extraction from high-speed
brightfield microscopy image sequences across experimental runs (pressure, hematocrit).

Key Features:
- Frame-by-frame particle detection using fine-tuned YOLO11.
- In-plane sub-pixel centroid determination (X, Y).
- Automatic metadata parsing from folder names (mbar, fps, hematocrit, frame skip).
- Generates clean, Lagrangian-ready coordinate tables for Trackpy linking.

Author: Mehdi Abbasi
Project: Margination of Rigid Particles in Biomimetic Microvascular Networks
"""

"""Code 1 adapted for device_ht60_bif architecture — 2D XY Detection Only.
Original workflow kept: YOLO detections, fractional-pixel centers, frame indices + real time.
- Input root is device_ht60_bif/ (or . when you run inside it)
- Discovery looks for folders whose NAME contains mbar, fps, ht and skip.
  Folders containing 'bck' are always excluded from YOLO.
  'skip' without number is treated as skip=0.
- Output keeps same architecture:
  results_yolo/device60-1_10ht/art/5mbars/bif1/1/5mbars_..._skip15_.../particle_coordinates_HTA_...csv
  + frames_manifest.csv
  batch_status.csv at results_yolo/

Run from inside device_ht60_bif/:
  python code1_for_device_ht60_bif.py
"""
from __future__ import annotations
import csv
import os
import re
import time
import traceback
import warnings
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================
# Model – change if needed, or set env YOLO_MODEL
YOLO_MODEL_PATH = Path("~/path/best.pt").expanduser()

# DATA_ROOT: when you run inside device_ht60_bif/, this is "."
# If you run from outside, it is "device_ht60_bif"
_default_root = Path("path_input")
if _default_root.is_dir():
    DATA_ROOT = _default_root.expanduser().resolve()
else:
    DATA_ROOT = Path(".").expanduser().resolve()

RESULTS_ROOT = None  # None -> DATA_ROOT / "results_yolo"
DATA_FOLDER = None
OUTPUT_CSV = Path("results_yolo/particle_coordinates.csv")
OUTPUT_MANIFEST = Path("results_yolo/frames_manifest.csv")
OUTPUT_LABELED_DIR = Path("results_yolo/labeled_particles")

RUN_ID = None
HEMATOCRIT_PCT = None
PRESSURE_MBAR = None
FPS_RAW = None
SAVED_FRAME_INTERVAL_S = None
TIMESTAMPS_CSV = None
BATCH_TIMESTAMP_FILENAME = None
RAW_COUNTER_INCREMENT_PER_SAVED = None
YOLO_CONF = 0.2
INFERENCE_DEVICE = "cpu"
IMAGE_BATCH_SIZE = 1
ANNOTATE_EVERY_NTH_FRAME = 0  # 0 = disable labeled_particles to avoid large data
PALETTE_BGR = [(0, 0, 255), (0, 255, 0), (255, 255, 0),
               (255, 0, 255), (0, 165, 255), (255, 0, 0)]
IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Flexible patterns for names like 5mbars_2000fps_10ht_10micro_100-1-0_skip15_C001...
PRESSURE_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)mbars?")
FPS_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)fps")
HT_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)ht")
SKIP_RE = re.compile(r"(?i)skip(\d*)")  # empty -> 0

def parse_run_folder_metadata(folder):
    """Flexible parser for device_ht60_bif names.
    Allows extra tokens like 10micro_100-1-0 between ht and skip.
    skip without number -> 0.
    bck folders are rejected before calling this.
    """
    name = Path(folder).name
    if "bck" in name.lower():
        raise ValueError(f"bck folder should not be processed as movie: {name}")
    m_p = PRESSURE_RE.search(name)
    m_f = FPS_RE.search(name)
    m_h = HT_RE.search(name)
    m_s = SKIP_RE.search(name)
    if not (m_p and m_f and m_h and m_s):
        raise ValueError(f"Folder name lacks mbar/fps/ht/skip: {name!r}")
    pressure = float(m_p.group(1))
    fps = float(m_f.group(1))
    ht = float(m_h.group(1))
    skip_str = m_s.group(1)
    skip = int(skip_str) if skip_str != "" else 0
    if fps <= 0 or pressure < 0 or ht < 0 or skip < 0:
        raise ValueError(f"Invalid metadata in {name!r}")
    saved_interval = (skip + 1) / fps if fps else 0
    return {
        "pressure": pressure,
        "fps": fps,
        "ht": ht,
        "skip": skip,
        "saved_frame_interval_s": saved_interval,
    }

def _inference_options():
    return {"conf": YOLO_CONF, "verbose": False, "device": INFERENCE_DEVICE}

def _numeric_key(path):
    m = re.search(r"(\d+)(?=\.[^.]+$)", Path(path).name)
    return (int(m.group(1)) if m else -1, str(path))

def _center_from_box(gray, box):
    coords = np.asarray(box, dtype=float).reshape(-1)
    if coords.size != 4 or not np.isfinite(coords).all():
        return None
    x1, y1, x2, y2 = coords
    h, w = gray.shape[:2]
    x1, x2 = np.clip([x1, x2], 0, w - 1)
    y1, y2 = np.clip([y1, y2], 0, h - 1)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return float(cx), float(cy)

def stream_sorted_predictions(model, image_paths):
    for offset in range(0, len(image_paths), IMAGE_BATCH_SIZE):
        batch = image_paths[offset:offset + IMAGE_BATCH_SIZE]
        returned = 0
        for j, result in enumerate(model.predict(source=[str(p) for p in batch],
                                                 stream=True, **_inference_options())):
            if j >= len(batch):
                raise RuntimeError("YOLO returned too many frames for input batch")
            returned += 1
            yield offset + j, result
        if returned != len(batch):
            raise RuntimeError("YOLO did not return results for every saved frame")

def _check_output_destination(path, run_id, hematocrit_pct, pressure_mbar):
    for label, value, pattern in (
        ("Ht", hematocrit_pct, r"(\d+(?:\.\d+)?)ht"),
        ("pressure", pressure_mbar, r"(\d+(?:\.\d+)?)mbars?"),
    ):
        m = re.search(pattern, Path(path).name, re.I)
        if m and not np.isclose(float(m.group(1)), value):
            raise ValueError(f"{path} still says {m.group(1)} for {label}, "
                             f"but DATA_FOLDER says {value:g}.")
    if Path(path).is_file():
        with Path(path).open(newline="") as f:
            existing = next(csv.DictReader(f), None)
        if existing is not None and existing.get("run_id") != run_id:
            raise FileExistsError(f"{path} already contains another run "
                                  f"({existing.get('run_id')}); choose unique per-run path.")

def _read_timestamps(path, image_paths):
    if path is None:
        return None
    tbl = pd.read_csv(path)
    if not {"Image", "time_s"}.issubset(tbl):
        raise ValueError("TIMESTAMPS_CSV must have Image,time_s columns")
    names = tbl.Image.map(lambda x: Path(str(x)).name)
    if names.duplicated().any():
        raise ValueError("Duplicate image name in timestamps CSV")
    values = dict(zip(names, pd.to_numeric(tbl.time_s, errors="raise")))
    if any(p.name not in values for p in image_paths):
        raise ValueError("Every image, including empty-detection frames, needs time_s")
    times = np.array([values[p.name] for p in image_paths], float)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Camera timestamps must be finite and strictly increasing")
    return values

_SHARED_MODEL = None

def _process_current_run():
    global _SHARED_MODEL
    model_path = Path(YOLO_MODEL_PATH).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained YOLO model not present: {YOLO_MODEL_PATH}\n"
                                f"Set YOLO_MODEL_PATH or env var, or place best.pt nearby.")
    if not DATA_FOLDER.is_dir():
        raise FileNotFoundError(f"Movie image folder not present: {DATA_FOLDER}")
    metadata = parse_run_folder_metadata(DATA_FOLDER)
    run_id = RUN_ID if RUN_ID is not None else str(DATA_FOLDER.relative_to(DATA_ROOT)) if DATA_FOLDER.is_relative_to(DATA_ROOT) else DATA_FOLDER.name
    fps_raw = metadata["fps"]
    hematocrit_pct = metadata["ht"]
    pressure_mbar = metadata["pressure"]
    nominal_dt = metadata["saved_frame_interval_s"]
    if SAVED_FRAME_INTERVAL_S is not None and SAVED_FRAME_INTERVAL_S <= 0:
        raise ValueError("SAVED_FRAME_INTERVAL_S must be > 0")
    paths = sorted(DATA_FOLDER.glob("*.bmp"), key=_numeric_key)
    if not paths:
        paths = sorted([p for p in DATA_FOLDER.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS], key=_numeric_key)
    if not paths:
        raise RuntimeError(f"No BMP/PNG images in {DATA_FOLDER}")
    time_map = _read_timestamps(TIMESTAMPS_CSV, paths)
    saved_dt = (float(SAVED_FRAME_INTERVAL_S) if SAVED_FRAME_INTERVAL_S is not None else nominal_dt)
    timing_source = ("camera_timestamps_csv" if time_map is not None else "folder_skip_provisional")
    print(f"Run: {run_id} | Ht={hematocrit_pct:g}% pressure={pressure_mbar:g}mbar fps={fps_raw:g} skip={metadata['skip']} dt={nominal_dt:g}s src={timing_source} | {len(paths)} images")
    suffixes = np.array([_numeric_key(p)[0] for p in paths], dtype=np.int64)
    if RAW_COUNTER_INCREMENT_PER_SAVED is not None:
        step = RAW_COUNTER_INCREMENT_PER_SAVED
        logical_frames = ((suffixes - suffixes[0]) // step).tolist()
    else:
        logical_frames = list(range(len(paths)))
    _check_output_destination(OUTPUT_CSV, run_id, hematocrit_pct, pressure_mbar)
    _check_output_destination(OUTPUT_MANIFEST, run_id, hematocrit_pct, pressure_mbar)
    
    if _SHARED_MODEL is None:
        _SHARED_MODEL = YOLO(str(model_path))
        _SHARED_MODEL.to(INFERENCE_DEVICE)
        print(f"YOLO device: {INFERENCE_DEVICE}, batch {IMAGE_BATCH_SIZE}")
    model = _SHARED_MODEL

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if ANNOTATE_EVERY_NTH_FRAME:
        OUTPUT_LABELED_DIR.mkdir(parents=True, exist_ok=True)

    fields = ["run_id", "Ht_pct", "pressure_mbar", "Image", "frame_index",
              "raw_filename_counter", "time_s", "fps_raw_metadata",
              "skip_between_saved_metadata", "timebase_source",
              "X_px", "Y_px", "x1", "y1", "x2", "y2", "Yolo_conf"]
    manifests = ["Image", "frame_index", "raw_filename_counter", "time_s",
                 "n_yolo", "fps_raw_metadata",
                 "skip_between_saved_metadata", "timebase_source",
                 "nominal_saved_frame_interval_s", "run_id"]
    tstart = time.time()
    count = 0
    with OUTPUT_CSV.open("w", newline="") as output, OUTPUT_MANIFEST.open("w", newline="") as manifest:
        writer = csv.DictWriter(output, fieldnames=fields)
        frames = csv.DictWriter(manifest, fieldnames=manifests)
        writer.writeheader()
        frames.writeheader()
        for ordinal, result in stream_sorted_predictions(model, paths):
            frame_idx = logical_frames[ordinal]
            path = paths[ordinal]
            if Path(result.path).name != path.name:
                raise RuntimeError("YOLO image order changed")
            img = result.orig_img
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            boxes = result.boxes.xyxy.cpu().numpy()
            probs = result.boxes.conf.cpu().numpy()
            m = re.search(r"(\d+)(?=\.[^.]+$)", path.name)
            raw_counter = int(m.group(1)) if m else ""
            time_s = (time_map[path.name] if time_map is not None else frame_idx * saved_dt)
            
            frame_records = []
            for box, probability in zip(boxes, probs):
                center = _center_from_box(gray, box)
                if center is None:
                    continue
                record = {"run_id": run_id, "Ht_pct": hematocrit_pct,
                          "pressure_mbar": pressure_mbar, "Image": path.name,
                          "frame_index": frame_idx, "raw_filename_counter": raw_counter,
                          "time_s": time_s, "fps_raw_metadata": fps_raw,
                          "skip_between_saved_metadata": metadata["skip"],
                          "timebase_source": timing_source,
                          "X_px": center[0], "Y_px": center[1],
                          "x1": float(box[0]), "y1": float(box[1]),
                          "x2": float(box[2]), "y2": float(box[3]),
                          "Yolo_conf": float(probability)}
                writer.writerow(record)
                count += 1
                if ANNOTATE_EVERY_NTH_FRAME:
                    frame_records.append(record)

            frames.writerow({"Image": path.name, "frame_index": frame_idx,
                             "raw_filename_counter": raw_counter, "time_s": time_s,
                             "n_yolo": len(boxes),
                             "fps_raw_metadata": fps_raw,
                             "skip_between_saved_metadata": metadata["skip"],
                             "timebase_source": timing_source,
                             "nominal_saved_frame_interval_s": nominal_dt,
                             "run_id": run_id})
            
            if ANNOTATE_EVERY_NTH_FRAME and frame_idx % ANNOTATE_EVERY_NTH_FRAME == 0:
                vis = img.copy()
                for record in frame_records:
                    x1, y1, x2, y2 = (round(record[n]) for n in ["x1", "y1", "x2", "y2"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
                    cv2.circle(vis, (round(record["X_px"]), round(record["Y_px"])), 2, (0, 0, 255), -1)
                cv2.imwrite(str(OUTPUT_LABELED_DIR / path.name), vis)

            if (ordinal + 1) % 100 == 0 or ordinal + 1 == len(paths):
                print(f"Progress {ordinal+1}/{len(paths)} frames, {count} detections, {time.time()-tstart:.1f}s")
    print(f"Done {len(paths)} images, {count} detections -> {OUTPUT_CSV.resolve()}")

def discover_run_folders(data_root, results_root):
    """Find movie folders containing BMPs directly, skip any bck folder."""
    root = Path(data_root).expanduser().resolve()
    output = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Input root not found: {root}")
    candidates = []
    for current, dirnames, filenames in os.walk(root):
        current_path = Path(current).resolve()
        if "bck" in current_path.name.lower():
            dirnames[:] = []
            continue
        if current_path == output or output in current_path.parents:
            dirnames[:] = []
            continue
        kept = []
        for d in dirnames:
            if "bck" in d.lower():
                continue
            if d.lower() == "results_yolo":
                continue
            child = (current_path / d).resolve()
            if child == output or output in child.parents:
                continue
            kept.append(d)
        dirnames[:] = sorted(kept, key=str.casefold)
        has_bmp = any(Path(f).suffix.lower() == ".bmp" for f in filenames)
        if not has_bmp:
            continue
        name_low = current_path.name.lower()
        if "bck" in name_low:
            continue
        try:
            parse_run_folder_metadata(current_path)
            candidates.append(current_path)
            dirnames[:] = []
        except ValueError:
            continue
    return sorted(candidates, key=lambda p: p.relative_to(root).as_posix().casefold())

def main():
    global DATA_FOLDER, OUTPUT_CSV, OUTPUT_MANIFEST, OUTPUT_LABELED_DIR
    global RUN_ID, HEMATOCRIT_PCT, PRESSURE_MBAR, FPS_RAW, TIMESTAMPS_CSV
    global _SHARED_MODEL
    root = Path(DATA_ROOT).expanduser().resolve()
    results_root = (root / "results_yolo" if RESULTS_ROOT is None else Path(RESULTS_ROOT).expanduser().resolve())
    if results_root == root or results_root in root.parents:
        raise ValueError("RESULTS_ROOT must not be DATA_ROOT or parent")
    if not root.is_dir():
        raise FileNotFoundError(f"DATA_ROOT not found: {root}")
    run_folders = discover_run_folders(root, results_root)
    if not run_folders:
        raise RuntimeError(f"No run folders with mbar/fps/ht/skip + BMPs found under {root}\n"
                           f"Checked for patterns like 5mbars_2000fps_10ht_..._skip15_...")
    results_root.mkdir(parents=True, exist_ok=True)
    _SHARED_MODEL = None
    shared_timestamps_csv = TIMESTAMPS_CSV
    status_path = results_root / "batch_status.csv"
    status_columns = ["input_relative_path", "output_relative_path", "run_id", "status", "elapsed_s", "error"]
    status_rows = []
    pd.DataFrame(columns=status_columns).to_csv(status_path, index=False)
    print(f"Input root: {root}\nResults root: {results_root}\nFound {len(run_folders)} movie folders")
    for idx, folder in enumerate(run_folders, start=1):
        relative = folder.relative_to(root)
        run_output = results_root / relative
        run_id = relative.as_posix()
        print(f"\n===== [{idx}/{len(run_folders)}] {run_id} =====")
        start = time.time()
        error = ""
        try:
            metadata = parse_run_folder_metadata(folder)
            csv_name = (f"particle_3D_coordinates_HTA_{metadata['ht']:g}ht_"
                        f"{metadata['pressure']:g}mbar_{metadata['fps']:g}fps_"
                        f"skip{metadata['skip']}.csv")
            DATA_FOLDER = folder
            OUTPUT_CSV = run_output / csv_name
            OUTPUT_MANIFEST = run_output / "frames_manifest.csv"
            if ANNOTATE_EVERY_NTH_FRAME:
                OUTPUT_LABELED_DIR = run_output / "labeled_particles"
            RUN_ID = run_id
            HEMATOCRIT_PCT = metadata["ht"]
            PRESSURE_MBAR = metadata["pressure"]
            FPS_RAW = metadata["fps"]
            if BATCH_TIMESTAMP_FILENAME is not None:
                per = Path(BATCH_TIMESTAMP_FILENAME).expanduser()
                TIMESTAMPS_CSV = per if per.is_absolute() else folder / per
            else:
                TIMESTAMPS_CSV = shared_timestamps_csv
            _process_current_run()
            status = "completed"
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        elapsed = time.time() - start
        status_rows.append({"input_relative_path": relative.as_posix(),
                            "output_relative_path": run_output.relative_to(results_root).as_posix(),
                            "run_id": run_id, "status": status, "elapsed_s": elapsed, "error": error})
        pd.DataFrame(status_rows, columns=status_columns).to_csv(status_path, index=False)
        print(f"Run {status}: {run_id} ({elapsed:.1f}s)")
    print(f"Batch done: {sum(r['status']=='completed' for r in status_rows)} ok, "
          f"{sum(r['status']=='failed' for r in status_rows)} failed -> {status_path.resolve()}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AnonyPET — DICOM PET/CT folder → NIfTI database converter.

Input layout
------------
Any. Folder names and folder structure are not trusted: the header of every
file under the input folder (any depth) is read and
  * files are grouped into series by SeriesInstanceUID + Modality, so series
    may be mixed in one folder or split over several folders;
  * PET series (Modality PT) are grouped into exams by PatientID +
    StudyInstanceUID; each exam takes the attenuation-corrected PET series
    with the most files;
  * the CT (Modality CT) of an exam is taken from the same study, else from
    the same PatientID with the closest date; localizers are skipped, then the
    most files wins. Other series are ignored.
A series that is not alone in its folder is hard-linked (or copied) into a
temporary folder of its own before dcm2niix converts it.
Modality CT → *_CT.nii.gz, Modality PT → *_PET.nii.gz (+ *_SUV.nii.gz).

Output layout ("database")
--------------------------
    <output>/
        metadata.csv
        0001/                          integer patient ID (PID)
            25082485/                  int(PET acquisition date YYYYMMDD) + random 7-digit int
                0001_25082485_CT.nii.gz        e.g. 20261110 + 4821375 = 25082485 (a sum, so the
                0001_25082485_PET.nii.gz       folder name does not reveal the scan date)
                0001_25082485_SUV.nii.gz

The exam ID is "{PID}_{date + rand}", e.g. 0001_25082485.

metadata.csv has one row per exam. Key columns come first (ID, origin
folder, PET acquisition date/time, injected dose, patient weight, ...),
followed by every non-private, non-binary header element of the first CT and
first PET slice, prefixed with CT_ / PET_ (sequences are flattened).

Modes
-----
  batch  : input is a directory holding many exams (Origin column relative to it).
  single : input is one DICOM folder (Origin column = its name).
Both write into the chosen output folder: if it already has metadata.csv,
new exams are appended to it (a patient already present, matched on DICOM
PatientID, keeps the same PID); otherwise a new database is created.
An exam is identified by PID + PET scan date-time (PET_ScanDateTime in
metadata.csv): if that pair is already in the database the DICOM folder is
skipped, so no new exam sub-folder is created for it.

The input DICOM files are only read, never modified.

Usage
-----
  python dicom_folder_converter.py                       # GUI
  python dicom_folder_converter.py batch  IN_DIR OUT_DIR [--start-id 0001]
  python dicom_folder_converter.py single IN_DIR OUT_DIR [--start-id 0001]
"""

import argparse
import csv
import datetime
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

try:
    import pydicom
    PYDICOM_OK = True
except ImportError:
    PYDICOM_OK = False

try:
    import nibabel as nib
    NIBABEL_OK = True
except ImportError:
    NIBABEL_OK = False


METADATA_NAME = "metadata.csv"
RAND_DIGITS = 7

# Columns placed first in metadata.csv, in this order.
KEY_COLUMNS = [
    "ID",
    "PID",
    "ExamFolder",
    "Origin",
    "PatientName",
    "PET_ScanDateTime",
    "PET_AcquisitionDate",
    "PET_AcquisitionTime",
    "PET_InjectedDose_Bq",
    "PET_PatientWeight",
    "PET_PatientSize",
    "PET_InjectionDateTime",
    "PET_HalfLife_s",
    "PET_Radiopharmaceutical",
    "PET_Units",
    "PET_DecayCorrection",
    "PET_SeriesDate",
    "PET_SeriesTime",
    "SUV_Status",
    "SUV_ScanDateTimeUsed",
    "SUV_DecayTime_s",
    "SUV_Factor",
    "CT_File",
    "PET_File",
    "SUV_File",
    "CT_NumFiles",
    "PET_NumFiles",
    "ConvertedAt",
]

# Value representations we do not put into the CSV (binary blobs).
_BINARY_VRS = {"OB", "OW", "OF", "OD", "OL", "OV", "UN"}
_PIXEL_DATA_TAGS = {0x7FE00010, 0x7FE00008, 0x7FE00009}


# ---------------------------------------------------------------------------
# DICOM helpers (header only — pixel data is handled by dcm2niix)
# ---------------------------------------------------------------------------

def _read_header(path, tags=None):
    try:
        return pydicom.dcmread(
            path, stop_before_pixels=True, force=True, specific_tags=tags,
        )
    except Exception:
        return None


_MODALITY_ALIASES = {"CT": "CT", "PT": "PT", "PET": "PT"}

# Files that are certainly not DICOM (DICOM files often have no extension).
_NON_DICOM_EXT = (
    ".nii", ".nii.gz", ".gz", ".zip", ".rar", ".7z", ".csv", ".tsv", ".txt",
    ".json", ".xml", ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff",
    ".pdf", ".htm", ".html", ".exe", ".dll", ".ini", ".log", ".md", ".py",
    ".doc", ".docx", ".xls", ".xlsx",
)

_SCAN_TAGS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality",
    "ImageType", "CorrectedImage", "InstanceNumber",
    "AcquisitionDate", "AcquisitionTime", "SeriesDate", "SeriesTime",
]


def _walk_files(root):
    """Every candidate DICOM file under *root*, any depth, sorted."""
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            low = f.lower()
            if f.startswith(".") or f.upper() == "DICOMDIR" or low.endswith(_NON_DICOM_EXT):
                continue
            yield os.path.join(dirpath, f)


def scan_dicom(root, log_fn=print, progress_fn=None, cancel_event=None):
    """Read the header of every file under *root* and group the files into
    series by SeriesInstanceUID + Modality — folder layout is ignored, so
    series may be mixed in one folder or split over several folders.

    Returns (series, dir_counts):
      series     : list of dicts (modality, patient_id, study_uid, files sorted
                   by InstanceNumber, n_files, dirs, localizer, attn, earliest, when)
      dir_counts : folder → number of DICOM files in it (all series)
    """
    files = list(_walk_files(root))
    total = len(files)
    log_fn(f"Scanning {total} file(s) under {root} …")
    groups = {}
    dir_counts = {}
    for i, f in enumerate(files, 1):
        if cancel_event is not None and i % 200 == 0 and cancel_event.is_set():
            return None, None
        if progress_fn and (i % 200 == 0 or i == total):
            progress_fn(i / total)
        ds = _read_header(f, _SCAN_TAGS)
        if ds is None or "Modality" not in ds:
            continue
        mod = str(ds.Modality or "").strip().upper()
        if not mod:
            continue
        mod = _MODALITY_ALIASES.get(mod, mod)
        d = os.path.dirname(f)
        dir_counts[d] = dir_counts.get(d, 0) + 1
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "").strip()
        key = (uid or "dir:" + d, mod)
        s = groups.get(key)
        if s is None:
            s = groups[key] = {
                "modality": mod,
                "patient_id": str(getattr(ds, "PatientID", "") or "").strip(),
                "study_uid": str(getattr(ds, "StudyInstanceUID", "") or "").strip(),
                "entries": [], "dirs": set(), "localizer": False, "attn": False,
                "earliest": None,
                "series_dt": _parse_da_tm(getattr(ds, "SeriesDate", ""),
                                          getattr(ds, "SeriesTime", "")),
            }
        try:
            n = int(ds.InstanceNumber)
        except Exception:
            n = 10 ** 9
        s["entries"].append((n, f))
        s["dirs"].add(d)
        itype = [str(v).upper() for v in (getattr(ds, "ImageType", None) or [])]
        if "LOCALIZER" in itype:
            s["localizer"] = True
        corr = getattr(ds, "CorrectedImage", None) or []
        if isinstance(corr, str):
            corr = [corr]
        if any("ATTN" in str(v).upper() for v in corr):
            s["attn"] = True
        acq = _parse_da_tm(getattr(ds, "AcquisitionDate", ""), getattr(ds, "AcquisitionTime", ""))
        if acq is not None and (s["earliest"] is None or acq < s["earliest"]):
            s["earliest"] = acq

    series = []
    for s in groups.values():
        s["entries"].sort()
        s["files"] = [f for _, f in s.pop("entries")]
        s["n_files"] = len(s["files"])
        common = os.path.commonpath(sorted(s["dirs"]))
        s["rel"] = os.path.relpath(common, root).replace(os.sep, "/")
        when = s["earliest"]
        if when is None or when.year <= 1900:
            when = s["series_dt"] or when
        s["when"] = when
        series.append(s)
    series.sort(key=lambda s: (s["rel"], s["modality"], s["files"][0]))
    n_by_mod = {}
    for s in series:
        n_by_mod[s["modality"]] = n_by_mod.get(s["modality"], 0) + 1
    log_fn(f"  {sum(dir_counts.values())} DICOM file(s), {len(series)} series ("
           + ", ".join(f"{m}: {n}" for m, n in sorted(n_by_mod.items())) + ")")
    return series, dir_counts


def group_exams(series, root, mode, log_fn=print):
    """Pair PET and CT series into exams, from DICOM tags only.

    An exam = the PET series of one patient (PatientID) in one study
    (StudyInstanceUID). Several PET series in a study → attenuation-corrected
    (CorrectedImage contains ATTN) first, then the most files.
    CT: same study as the PET if there is one, else the same PatientID with
    the acquisition date closest to the PET; localizer/scout series are
    skipped, then the most files wins.
    Returns a list of dicts {pet, ct, origin}, ct may be None.
    """
    pets = [s for s in series if s["modality"] == "PT"]
    cts = [s for s in series if s["modality"] == "CT"]
    by_study = {}
    for p in pets:
        key = (p["patient_id"], p["study_uid"] or "dir:" + p["rel"])
        by_study.setdefault(key, []).append(p)

    base = root if mode == "batch" else os.path.dirname(root)
    exams = []
    used = set()
    for plist in by_study.values():
        pet = max(plist, key=lambda s: (s["attn"], s["n_files"]))
        same_study = [c for c in cts if pet["study_uid"] and c["study_uid"] == pet["study_uid"]]
        if same_study:
            ct = max(same_study, key=lambda s: (not s["localizer"], s["n_files"]))
        else:
            same_patient = [c for c in cts if c["patient_id"] == pet["patient_id"]]

            def gap(c):
                if c["when"] is None or pet["when"] is None:
                    return float("inf")
                return abs((c["when"].date() - pet["when"].date()).days)

            ct = (max(same_patient, key=lambda s: (not s["localizer"], -gap(s), s["n_files"]))
                  if same_patient else None)
        dirs = set(pet["dirs"]) | (ct["dirs"] if ct else set())
        rel = os.path.relpath(os.path.commonpath(sorted(dirs)), base)
        origin = os.path.basename(root) if rel == "." else rel.replace(os.sep, "/")
        exams.append({"pet": pet, "ct": ct, "origin": origin})
        used.update(id(s) for s in plist)
        if ct:
            used.add(id(ct))
    exams.sort(key=lambda e: (e["origin"], e["pet"]["when"] or datetime.datetime.min))

    unused = [s for s in series if id(s) not in used]
    if unused:
        log_fn(f"  {len(unused)} series not used in any PET/CT exam:")
        for s in unused[:30]:
            log_fn(f"    {s['rel']} ({s['modality']}, {s['n_files']} files)")
        if len(unused) > 30:
            log_fn(f"    … and {len(unused) - 30} more")
    log_fn(f"  {len(exams)} PET exam(s) found")
    return exams


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def series_source_dir(s, dir_counts, tmp_root):
    """Folder to hand to dcm2niix for series *s*.

    If the series is exactly the DICOM content of one folder, that folder is
    used as is. Otherwise (files mixed with other series, or spread over
    several folders) the series' files are hard-linked — or copied when that
    is not possible — into a new folder under *tmp_root*.
    Returns (folder, regrouped).
    """
    if len(s["dirs"]) == 1:
        d = next(iter(s["dirs"]))
        if dir_counts.get(d) == s["n_files"]:
            return d, False
    dst = tempfile.mkdtemp(prefix="series_", dir=tmp_root)
    for i, f in enumerate(s["files"]):
        _link_or_copy(f, os.path.join(dst, f"{i:06d}_{os.path.basename(f)}"))
    return dst, True


def _value_to_str(value):
    if isinstance(value, (bytes, bytearray)):
        return None
    if isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue":
        parts = []
        for v in value:
            s = _value_to_str(v)
            if s is None:
                return None
            parts.append(s)
        return "\\".join(parts)
    s = str(value)
    return s.replace("\x00", "").replace("\r", " ").replace("\n", " ").strip()


def flatten_header(ds, prefix, out=None):
    """Flatten a pydicom Dataset to {prefix_Keyword: str}. Sequences recurse;
    item k>1 of a sequence gets a _k suffix. Private and binary tags skipped."""
    if out is None:
        out = {}
    for elem in ds:
        tag = int(elem.tag)
        if elem.tag.is_private or tag in _PIXEL_DATA_TAGS or elem.VR in _BINARY_VRS:
            continue
        name = elem.keyword or f"{elem.tag.group:04X}{elem.tag.element:04X}"
        key = f"{prefix}_{name}"
        if elem.VR == "SQ":
            for i, item in enumerate(elem.value or []):
                flatten_header(item, key if i == 0 else f"{key}_{i + 1}", out)
            continue
        try:
            s = _value_to_str(elem.value)
        except Exception:
            s = None
        if s is not None:
            out[key] = s
    return out


# ---------------------------------------------------------------------------
# Date / time + SUV
# ---------------------------------------------------------------------------

def _parse_da_tm(da, tm):
    """DICOM DA ('YYYYMMDD') + TM ('HHMMSS.ffffff') → datetime or None.
    A missing date is allowed and gives 1900-01-01."""
    tm = str(tm or "").strip().replace(":", "")
    if not tm:
        return None
    main, _, frac = tm.partition(".")
    if not main.isdigit() or len(main) < 2:
        return None
    main = main.ljust(6, "0")[:6]
    frac = (frac + "000000")[:6] if frac.isdigit() else "000000"
    da = str(da or "").strip().replace("-", "").replace(".", "")
    try:
        base = datetime.datetime.strptime(da[:8], "%Y%m%d") if len(da) >= 8 else datetime.datetime(1900, 1, 1)
        return base.replace(
            hour=int(main[0:2]), minute=int(main[2:4]), second=int(main[4:6]),
            microsecond=int(frac),
        )
    except ValueError:
        return None


def _parse_dt(dt):
    """DICOM DT ('YYYYMMDDHHMMSS.ffffff&ZZXX') → datetime or None."""
    dt = str(dt or "").strip()
    if len(dt) < 10:
        return None
    for sep in ("+", "-"):
        if sep in dt[8:]:
            dt = dt[:8] + dt[8:].split(sep)[0]
    return _parse_da_tm(dt[:8], dt[8:])


def _fmt_dt(d):
    return d.strftime("%Y%m%d %H%M%S") if d else ""


def compute_suv_params(pet_ds, earliest_acq):
    """Return dict with SUV factor (body-weight SUV) and details.

    SUV = activity[Bq/ml] * weight[g] / (dose[Bq] * 2^(-dt/T½)).
    The scan reference time is SeriesDate/Time (decay correction START),
    or the earliest AcquisitionTime if that is earlier (QIBA rule).
    Without the required tags the factor is None — no SUV guessed.
    """
    info = {
        "PET_InjectedDose_Bq": "", "PET_InjectionDateTime": "", "PET_HalfLife_s": "",
        "PET_Radiopharmaceutical": "", "SUV_Status": "", "SUV_ScanDateTimeUsed": "",
        "SUV_DecayTime_s": "", "SUV_Factor": "",
    }
    factor = None
    units = str(getattr(pet_ds, "Units", "")).strip().upper()
    decay_corr = str(getattr(pet_ds, "DecayCorrection", "")).strip().upper()

    rp = None
    seq = getattr(pet_ds, "RadiopharmaceuticalInformationSequence", None)
    if seq:
        rp = seq[0]

    dose = half_life = None
    inj_dt = None
    if rp is not None:
        info["PET_Radiopharmaceutical"] = str(getattr(rp, "Radiopharmaceutical", "")).strip()
        try:
            dose = float(rp.RadionuclideTotalDose)
            info["PET_InjectedDose_Bq"] = f"{dose:g}"
        except Exception:
            pass
        try:
            half_life = float(rp.RadionuclideHalfLife)
            info["PET_HalfLife_s"] = f"{half_life:g}"
        except Exception:
            pass
        inj_dt = _parse_dt(getattr(rp, "RadiopharmaceuticalStartDateTime", ""))
        if inj_dt is None:
            ref_date = (getattr(pet_ds, "SeriesDate", "") or getattr(pet_ds, "AcquisitionDate", "")
                        or getattr(pet_ds, "StudyDate", ""))
            inj_dt = _parse_da_tm(ref_date, getattr(rp, "RadiopharmaceuticalStartTime", ""))
            inj_time_only = True
        else:
            inj_time_only = False
        info["PET_InjectionDateTime"] = _fmt_dt(inj_dt)

    try:
        weight_kg = float(pet_ds.PatientWeight)
        if weight_kg <= 0:
            weight_kg = None
    except Exception:
        weight_kg = None

    series_dt = _parse_da_tm(getattr(pet_ds, "SeriesDate", ""), getattr(pet_ds, "SeriesTime", ""))
    scan_dt = series_dt
    if earliest_acq is not None and (scan_dt is None or earliest_acq < scan_dt):
        scan_dt = earliest_acq

    missing = []
    if units == "GML":
        factor = 1.0
        info["SUV_Status"] = "ok (PET already in g/ml)"
    elif units not in ("BQML", ""):
        info["SUV_Status"] = f"skipped: unsupported Units={units}"
    else:
        if weight_kg is None:
            missing.append("PatientWeight")
        if dose is None or dose <= 0:
            missing.append("RadionuclideTotalDose")
        if decay_corr != "ADMIN":
            if half_life is None or half_life <= 0:
                missing.append("RadionuclideHalfLife")
            if inj_dt is None:
                missing.append("RadiopharmaceuticalStartTime")
            if scan_dt is None:
                missing.append("SeriesTime/AcquisitionTime")
        if missing:
            info["SUV_Status"] = "skipped: missing " + ", ".join(missing)
        else:
            if decay_corr == "ADMIN":
                decay = 1.0
                dt_s = 0.0
            else:
                if inj_time_only and inj_dt > scan_dt:
                    inj_dt -= datetime.timedelta(days=1)  # injected before midnight
                    info["PET_InjectionDateTime"] = _fmt_dt(inj_dt)
                dt_s = (scan_dt - inj_dt).total_seconds()
                decay = math.exp(-math.log(2) * dt_s / half_life)
            factor = (weight_kg * 1000.0) / (dose * decay)
            info["SUV_Status"] = "ok"
            info["SUV_DecayTime_s"] = f"{dt_s:.0f}"
            if decay_corr != "ADMIN" and not (0 <= dt_s <= 6 * 3600):
                info["SUV_Status"] = f"ok (check: injection→scan = {dt_s / 60:.0f} min)"

    info["SUV_ScanDateTimeUsed"] = _fmt_dt(scan_dt)
    if factor is not None:
        info["SUV_Factor"] = f"{factor:.8g}"
    return factor, info


# ---------------------------------------------------------------------------
# dcm2niix
# ---------------------------------------------------------------------------

def find_dcm2niix():
    exe = "dcm2niix.exe" if sys.platform == "win32" else "dcm2niix"
    cands = []
    if hasattr(sys, "_MEIPASS"):
        cands.append(os.path.join(sys._MEIPASS, exe))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), exe))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), exe))
    for c in cands:
        if os.path.isfile(c):
            if sys.platform != "win32" and not os.access(c, os.X_OK):
                try:
                    os.chmod(c, 0o755)
                except OSError:
                    pass
            return c
    return shutil.which("dcm2niix")


def run_dcm2niix(series_dir, out_nii, log_fn=print):
    """Convert one series folder to *out_nii*. Returns True on success."""
    binary = find_dcm2niix()
    if not binary:
        log_fn("  [ERROR] dcm2niix not found")
        return False
    with tempfile.TemporaryDirectory(prefix="d2n_") as tmp:
        cmd = [binary, "-z", "y", "-b", "n", "-d", "0", "-f", "series", "-o", tmp, series_dir]
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", **kwargs)
        niis = [os.path.join(tmp, f) for f in os.listdir(tmp) if f.endswith(".nii.gz")]
        if not niis:
            tail = (res.stdout + res.stderr).strip().splitlines()[-5:]
            log_fn("  [ERROR] dcm2niix produced no output: " + " | ".join(tail))
            return False
        niis.sort(key=os.path.getsize, reverse=True)
        if len(niis) > 1:
            log_fn(f"  [INFO] dcm2niix produced {len(niis)} volumes; keeping the largest")
        shutil.move(niis[0], out_nii)
    return True


def write_suv_nifti(pet_nii, suv_nii, factor):
    img = nib.load(pet_nii)
    data = np.asarray(img.dataobj, dtype=np.float32) * np.float32(factor)
    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    out = nib.Nifti1Image(data, img.affine, hdr)
    out.set_sform(img.get_sform(), int(img.header["sform_code"]))
    out.set_qform(img.get_qform(), int(img.header["qform_code"]))
    out.header.set_slope_inter(1.0, 0.0)
    nib.save(out, suv_nii)


# ---------------------------------------------------------------------------
# metadata.csv database
# ---------------------------------------------------------------------------

def load_metadata(out_dir):
    path = os.path.join(out_dir, METADATA_NAME)
    if not os.path.isfile(path):
        return [], []
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    return rows, header


def save_metadata(out_dir, rows, prev_header):
    """Write all rows. Column order: KEY_COLUMNS, then previous header order,
    then any new columns in first-seen order. Written atomically."""
    cols = list(KEY_COLUMNS)
    seen = set(cols)
    for c in prev_header:
        if c not in seen:
            cols.append(c)
            seen.add(c)
    for r in rows:
        for c in r:
            if c not in seen:
                cols.append(c)
                seen.add(c)
    path = os.path.join(out_dir, METADATA_NAME)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return cols


def _patient_key(row):
    pid = (row.get("PET_PatientID") or row.get("CT_PatientID") or "").strip()
    if pid:
        return "id:" + pid
    name = (row.get("PET_PatientName") or row.get("CT_PatientName") or "").strip()
    bd = (row.get("PET_PatientBirthDate") or row.get("CT_PatientBirthDate") or "").strip()
    if name:
        return f"name:{name}|{bd}"
    return None


def _exam_key(pid, row):
    """Identity of an exam in the database: same patient (PID) + same PET scan
    date-time (PET_ScanDateTime). Falls back to the PET SeriesInstanceUID only
    when the scan date-time is unknown."""
    sdt = (row.get("PET_ScanDateTime") or "").strip()
    if sdt:
        return ("dt", pid, sdt) if pid else None
    uid = (row.get("PET_SeriesInstanceUID") or "").strip()
    return ("uid", uid) if uid else None


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

_SCAN_SHARE = 20.0   # % of the progress bar used by the file scan


def convert(input_dir, mode, out_dir, start_id="0001", log_fn=print, progress_fn=None,
            cancel_event=None):
    """Convert all PET/CT exams found under *input_dir* into the database at
    *out_dir* (created or appended). Exams are found from DICOM tags, whatever
    the folder layout; *mode* only sets how the Origin column is written
    (batch: relative to *input_dir*; single: relative to its parent)."""
    input_dir = os.path.abspath(input_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    rows, header = load_metadata(out_dir)
    if rows:
        log_fn(f"Appending to existing database ({len(rows)} exam(s)) → {out_dir}")
    else:
        log_fn(f"Creating new database → {out_dir}")

    # Existing patients / exams
    patients = {}      # patient key -> PID
    known_exams = {}   # exam key (PID + PET scan date-time) -> exam ID
    used_ids = set()
    max_pid = 0
    width = len(str(start_id).strip()) or 4
    for r in rows:
        pid = (r.get("PID") or "").strip()
        exam_id = (r.get("ID") or "").strip()
        used_ids.add(exam_id)
        if pid.isdigit():
            max_pid = max(max_pid, int(pid))
            width = max(width, len(pid))
        k = _patient_key(r)
        if k and pid and k not in patients:
            patients[k] = pid
        ek = _exam_key(pid, r)
        if ek and ek not in known_exams:
            known_exams[ek] = exam_id
    if rows:
        next_pid = max_pid + 1
    else:
        try:
            next_pid = int(str(start_id).strip())
        except ValueError:
            next_pid = 1

    rng = random.SystemRandom()
    stats = {"ok": 0, "skipped": 0, "failed": 0}

    scan_progress = (lambda f: progress_fn(f * _SCAN_SHARE)) if progress_fn else None
    series, dir_counts = scan_dicom(input_dir, log_fn, scan_progress, cancel_event)
    if series is None:
        log_fn("\nCancelled.")
        return stats
    exams = group_exams(series, input_dir, mode, log_fn)
    total = len(exams)
    if not exams:
        log_fn("  [SKIP] no PET series (Modality PT) found")
        if progress_fn:
            progress_fn(100)

    for idx, exam in enumerate(exams, 1):
        if cancel_event is not None and cancel_event.is_set():
            log_fn("\nCancelled.")
            break
        origin = exam["origin"]
        pet_s, ct_s = exam["pet"], exam["ct"]
        log_fn(f"\n[{idx}/{total}] {origin}")
        staging = None
        src_tmp = None
        try:
            log_fn(f"  PET series: {pet_s['rel']} ({pet_s['n_files']} files)")
            if ct_s is None:
                log_fn("  [SKIP] no CT series of the same patient")
                stats["skipped"] += 1
                continue
            log_fn(f"  CT series:  {ct_s['rel']} ({ct_s['n_files']} files)")

            ct_first, ct_n = ct_s["files"][0], ct_s["n_files"]
            pet_first, pet_n, pet_earliest = pet_s["files"][0], pet_s["n_files"], pet_s["earliest"]

            ct_ds = _read_header(ct_first)
            pet_ds = _read_header(pet_first)
            row = {}
            flatten_header(ct_ds, "CT", row)
            flatten_header(pet_ds, "PET", row)

            # Scan datetime: earliest PET slice acquisition, else PET series datetime
            scan_dt = pet_earliest
            if scan_dt is None or scan_dt.year <= 1900:
                scan_dt = _parse_da_tm(row.get("PET_SeriesDate", ""), row.get("PET_SeriesTime", "")) or scan_dt
            row["PET_ScanDateTime"] = scan_dt.strftime("%Y-%m-%d %H:%M:%S") if scan_dt else ""

            # Same patient + same PET scan date-time already in metadata.csv
            # → same exam: skip, so no new exam sub-folder is created.
            pkey = _patient_key(row)
            pid = patients.get(pkey) if pkey else None
            ek = _exam_key(pid, row)
            if ek and ek in known_exams:
                why = ("same patient and PET scan date-time" if ek[0] == "dt"
                       else "same PET SeriesInstanceUID")
                log_fn(f"  [SKIP] already in database as {known_exams[ek]} ({why})")
                stats["skipped"] += 1
                continue

            factor, suv_info = compute_suv_params(pet_ds, pet_earliest)
            row.update(suv_info)

            # Patient name (DICOM "^" separators → spaces), PET first, CT fallback
            pname = row.get("PET_PatientName") or row.get("CT_PatientName") or ""
            row["PatientName"] = " ".join(pname.replace("^", " ").split())

            # ---- IDs ----
            if pid:
                log_fn(f"  patient already in database → PID {pid}")
            else:
                pid = str(next_pid).zfill(width)
                next_pid += 1
                if pkey:
                    patients[pkey] = pid

            date = ""
            for k in ("PET_AcquisitionDate", "PET_SeriesDate", "PET_StudyDate"):
                v = (row.get(k) or "").strip()
                if len(v) >= 8 and v[:8].isdigit():
                    date = v[:8]
                    break
            if pet_earliest is not None and pet_earliest.year > 1900:
                date = pet_earliest.strftime("%Y%m%d")
            date = date or "00000000"

            pid_dir = os.path.join(out_dir, pid)
            while True:
                # Arithmetic sum, not concatenation: int(YYYYMMDD) + random 7-digit int.
                offset = rng.randrange(10 ** (RAND_DIGITS - 1), 10 ** RAND_DIGITS)
                exam_folder = str(int(date) + offset).zfill(8)
                exam_id = f"{pid}_{exam_folder}"
                if exam_id not in used_ids and not os.path.exists(os.path.join(pid_dir, exam_folder)):
                    break

            # ---- Convert into a staging folder, then move into place ----
            staging = tempfile.mkdtemp(prefix=".staging_", dir=out_dir)
            src_tmp = tempfile.mkdtemp(prefix=".series_", dir=out_dir)
            ct_dir, ct_regroup = series_source_dir(ct_s, dir_counts, src_tmp)
            pet_dir, pet_regroup = series_source_dir(pet_s, dir_counts, src_tmp)
            for label, flag in (("CT", ct_regroup), ("PET", pet_regroup)):
                if flag:
                    log_fn(f"  {label} files are mixed with other series / spread over folders "
                           f"→ regrouped by SeriesInstanceUID")
            ct_name = f"{exam_id}_CT.nii.gz"
            pet_name = f"{exam_id}_PET.nii.gz"
            suv_name = f"{exam_id}_SUV.nii.gz"

            log_fn(f"  CT  ({ct_n} files) → {ct_name}")
            if not run_dcm2niix(ct_dir, os.path.join(staging, ct_name), log_fn):
                raise RuntimeError("CT conversion failed")
            log_fn(f"  PET ({pet_n} files) → {pet_name}")
            if not run_dcm2niix(pet_dir, os.path.join(staging, pet_name), log_fn):
                raise RuntimeError("PET conversion failed")

            rel = lambda n: "/".join((pid, exam_folder, n))
            if factor is not None:
                write_suv_nifti(os.path.join(staging, pet_name), os.path.join(staging, suv_name), factor)
                log_fn(f"  SUV → {suv_name}  [{suv_info['SUV_Status']}]")
                row["SUV_File"] = rel(suv_name)
            else:
                log_fn(f"  [WARN] SUV not written: {suv_info['SUV_Status']}")

            final_dir = os.path.join(pid_dir, exam_folder)
            os.makedirs(pid_dir, exist_ok=True)
            os.replace(staging, final_dir)
            staging = None

            row.update({
                "ID": exam_id,
                "PID": pid,
                "ExamFolder": exam_folder,
                "Origin": origin,
                "CT_File": rel(ct_name),
                "PET_File": rel(pet_name),
                "CT_NumFiles": str(ct_n),
                "PET_NumFiles": str(pet_n),
                "ConvertedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            rows.append(row)
            used_ids.add(exam_id)
            ek = _exam_key(pid, row)
            if ek:
                known_exams[ek] = exam_id
            header = save_metadata(out_dir, rows, header)
            log_fn(f"  ✓ {exam_id}")
            stats["ok"] += 1
        except Exception as e:
            stats["failed"] += 1
            log_fn(f"  [ERROR] {e}")
            log_fn(traceback.format_exc(limit=3))
        finally:
            for d in (staging, src_tmp):
                if d and os.path.isdir(d):
                    shutil.rmtree(d, ignore_errors=True)
            if progress_fn:
                progress_fn(_SCAN_SHARE + idx / total * (100 - _SCAN_SHARE))

    log_fn(
        f"\nDone: {stats['ok']} converted, {stats['skipped']} skipped, "
        f"{stats['failed']} failed. Database: {out_dir}"
    )
    return stats


def missing_dependencies():
    missing = []
    if not NUMPY_OK:
        missing.append("numpy")
    if not PYDICOM_OK:
        missing.append("pydicom")
    if not NIBABEL_OK:
        missing.append("nibabel")
    if not find_dcm2niix():
        missing.append("dcm2niix")
    return missing


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def _native_browse_dir(title, initial=None):
    """zenity/kdialog folder picker on Linux (Tk's own picker is awkward)."""
    if not sys.platform.startswith("linux"):
        return None
    initial = initial or os.path.expanduser("~")
    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", "--directory",
               "--title", title, "--filename", initial.rstrip("/") + "/"]
    elif shutil.which("kdialog"):
        cmd = ["kdialog", "--getexistingdirectory", initial, "--title", title]
    else:
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else ""


def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, scrolledtext, messagebox
    from tkinter import font as tkfont

    if sys.platform == "win32":
        try:
            from ctypes import windll
            try:
                windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    class App(tk.Tk):
        def __init__(self):
            # className → WM_CLASS: the name shown in the dock / taskbar / Alt-Tab
            super().__init__(className="AnonyPET")
            self.title("AnonyPET — DICOM PET/CT → NIfTI Database")
            self._scale = self._detect_scale()
            self._apply_scale()
            self.minsize(int(620 * self._scale), int(560 * self._scale))
            self._cancel_event = threading.Event()
            self._running = False
            self._build()
            self._on_mode()
            miss = missing_dependencies()
            if miss:
                self.lbl_deps.config(text="Missing: " + ", ".join(miss))
                self._log(f"[WARN] Missing dependencies: {', '.join(miss)}")

        # ---- DPI ----
        def _detect_scale(self):
            for var in ("DICOM_TOOL_SCALE", "TK_SCALE", "GDK_SCALE"):
                v = os.environ.get(var)
                if v:
                    try:
                        return max(0.5, float(v))
                    except ValueError:
                        pass
            raw = 1.0
            if sys.platform.startswith("linux") and shutil.which("xrdb"):
                try:
                    out = subprocess.check_output(["xrdb", "-query"], text=True, timeout=2)
                    for line in out.splitlines():
                        if line.startswith("Xft.dpi:"):
                            raw = max(raw, float(line.split(":", 1)[1]) / 96.0)
                except Exception:
                    pass
            if raw <= 1.0:
                try:
                    dpi = self.winfo_fpixels("1i")
                    if dpi > 110:
                        raw = dpi / 96.0
                except Exception:
                    pass
            return min(1.4, max(1.0, raw))

        def _apply_scale(self):
            s = self._scale
            self.tk.call("tk", "scaling", (96.0 / 72.0) * s)
            for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont",
                         "TkCaptionFont", "TkSmallCaptionFont", "TkIconFont",
                         "TkTooltipFont", "TkFixedFont"):
                try:
                    f = tkfont.nametofont(name)
                    f.configure(size=int(round((abs(f.cget("size")) or 10) * s)))
                except tk.TclError:
                    pass

        # ---- layout ----
        def _build(self):
            pad = {"padx": 8, "pady": 4}
            hdr = ttk.Frame(self)
            hdr.pack(fill="x", padx=10, pady=(8, 2))
            base = tkfont.nametofont("TkDefaultFont").actual()
            ttk.Label(hdr, text="AnonyPET",
                      font=(base["family"], int(abs(base["size"]) * 1.7), "bold")).pack(side="left")
            ttk.Label(hdr, text="DICOM PET/CT → anonymized NIfTI database",
                      foreground="gray").pack(side="left", padx=(10, 0), pady=(4, 0))

            frm_mode = ttk.LabelFrame(self, text="Input")
            frm_mode.pack(fill="x", **pad)
            self.var_mode = tk.StringVar(value="batch")
            ttk.Radiobutton(
                frm_mode, variable=self.var_mode, value="batch", command=self._on_mode,
                text="Directory of DICOM data (many exams, any folder layout)",
            ).pack(anchor="w", padx=10, pady=(6, 2))
            ttk.Radiobutton(
                frm_mode, variable=self.var_mode, value="single", command=self._on_mode,
                text="Single DICOM folder (one exam, any folder layout)",
            ).pack(anchor="w", padx=10, pady=(2, 4))

            row = ttk.Frame(frm_mode)
            row.pack(fill="x", padx=6, pady=(2, 6))
            self.lbl_in = ttk.Label(row, text="Input:", width=8)
            self.lbl_in.pack(side="left")
            self.var_input = tk.StringVar()
            ttk.Entry(row, textvariable=self.var_input).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse…", command=self._browse_input).pack(side="left", padx=4)

            frm_out = ttk.LabelFrame(self, text="Output database")
            frm_out.pack(fill="x", **pad)
            row = ttk.Frame(frm_out)
            row.pack(fill="x", padx=6, pady=(6, 2))
            ttk.Label(row, text="Output:", width=8).pack(side="left")
            self.var_output = tk.StringVar()
            self.var_output.trace_add("write", lambda *a: self._update_db_info())
            ttk.Entry(row, textvariable=self.var_output).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse…", command=self._browse_output).pack(side="left", padx=4)

            row = ttk.Frame(frm_out)
            row.pack(fill="x", padx=6, pady=(2, 2))
            ttk.Label(row, text="Start ID:", width=8).pack(side="left")
            self.var_start = tk.StringVar(value="0001")
            self.ent_start = ttk.Entry(row, textvariable=self.var_start, width=10)
            self.ent_start.pack(side="left")
            ttk.Label(row, text="(used only for a new database)", foreground="gray").pack(side="left", padx=6)

            self.lbl_db = ttk.Label(frm_out, text="", foreground="#2060a0", justify="left")
            self.lbl_db.pack(anchor="w", padx=10, pady=(2, 2))
            ttk.Label(
                frm_out, foreground="gray", justify="left",
                text="Every file is read: series are grouped by SeriesInstanceUID + Modality (CT / PT)\n"
                     "and exams by PatientID + StudyInstanceUID — folder names / layout are ignored.\n"
                     "Output: {PID}/{N}/{PID}_{N}_CT|PET|SUV.nii.gz + metadata.csv\n"
                     "    N = YYYYMMDD + random 7-digit number (sum, hides the scan date)\n"
                     "Same patient + same PET scan date-time already in metadata.csv → skipped.",
            ).pack(anchor="w", padx=10, pady=(0, 6))

            frm_btn = ttk.Frame(self)
            frm_btn.pack(fill="x", **pad)
            self.btn_run = ttk.Button(frm_btn, text="▶ Convert", command=self._run, width=14)
            self.btn_run.pack(side="left")
            self.btn_cancel = ttk.Button(frm_btn, text="■ Cancel", command=self._cancel,
                                         width=12, state="disabled")
            self.btn_cancel.pack(side="left", padx=4)
            ttk.Button(frm_btn, text="Clear log", command=self._clear_log).pack(side="left")
            self.lbl_deps = ttk.Label(frm_btn, text="", foreground="red")
            self.lbl_deps.pack(side="right")

            self.progress = ttk.Progressbar(self, mode="determinate")
            self.progress.pack(fill="x", padx=8, pady=(2, 0))
            self.lbl_status = ttk.Label(self, text="Ready", anchor="w")
            self.lbl_status.pack(fill="x", padx=10)

            frm_log = ttk.LabelFrame(self, text="Log")
            frm_log.pack(fill="both", expand=True, padx=8, pady=(2, 8))
            self.log_text = scrolledtext.ScrolledText(
                frm_log, height=10, state="disabled", font="TkFixedFont",
                background="#1e1e1e", foreground="#d4d4d4",
            )
            self.log_text.pack(fill="both", expand=True, padx=4, pady=4)

        # ---- events ----
        def _on_mode(self):
            if self.var_mode.get() == "batch":
                self.lbl_in.config(text="Input dir:")
            else:
                self.lbl_in.config(text="DICOM:")
            self._update_db_info()

        def _update_db_info(self):
            out = self.var_output.get().strip()
            if not out:
                self.lbl_db.config(text="")
                self.ent_start.config(state="normal")
                return
            if os.path.isfile(os.path.join(out, METADATA_NAME)):
                try:
                    n = len(load_metadata(out)[0])
                except Exception:
                    n = "?"
                self.lbl_db.config(text=f"metadata.csv found ({n} exams) → new exams will be APPENDED")
                self.ent_start.config(state="disabled")
            else:
                self.lbl_db.config(text="No metadata.csv → a NEW database will be created")
                self.ent_start.config(state="normal")

        def _ask_dir(self, title, initial):
            d = _native_browse_dir(title, initial)
            if d is None:
                d = filedialog.askdirectory(title=title, initialdir=initial or "")
            return d or ""

        def _browse_input(self):
            title = ("Select directory containing DICOM data" if self.var_mode.get() == "batch"
                     else "Select one DICOM folder (with CT and PET series)")
            d = self._ask_dir(title, self.var_input.get().strip())
            if d:
                self.var_input.set(d)
                if self.var_mode.get() == "batch" and not self.var_output.get().strip():
                    a = os.path.abspath(d)
                    self.var_output.set(os.path.join(os.path.dirname(a), os.path.basename(a) + "_nii"))

        def _browse_output(self):
            d = self._ask_dir("Select output database folder", self.var_output.get().strip())
            if d:
                self.var_output.set(d)

        def _run(self):
            if self._running:
                return
            inp = self.var_input.get().strip()
            out = self.var_output.get().strip()
            mode = self.var_mode.get()
            if not inp or not os.path.isdir(inp):
                messagebox.showerror("Error", "Please select a valid input folder.")
                return
            if not out:
                messagebox.showerror("Error", "Please select an output folder.")
                return
            if os.path.abspath(out).startswith(os.path.abspath(inp) + os.sep) or \
                    os.path.abspath(out) == os.path.abspath(inp):
                messagebox.showerror("Error", "The output folder must not be inside the input folder.")
                return
            miss = missing_dependencies()
            if miss:
                messagebox.showerror("Missing dependencies", "Cannot start. Missing: " + ", ".join(miss))
                return
            has_db = os.path.isfile(os.path.join(out, METADATA_NAME))
            if mode == "batch" and has_db:
                if not messagebox.askyesno(
                        "Existing database",
                        "The output folder already contains metadata.csv.\n\n"
                        "Append the exams found to that database?"):
                    return
            elif not has_db and os.path.isdir(out) and os.listdir(out):
                if not messagebox.askyesno(
                        "Folder not empty",
                        "The output folder is not empty and has no metadata.csv.\n\n"
                        "Create a new database inside it anyway?"):
                    return
            start = self.var_start.get().strip() or "0001"
            if not start.isdigit():
                messagebox.showerror("Error", "Start ID must be an integer, e.g. 0001.")
                return

            self._cancel_event.clear()
            self._running = True
            self.btn_run.config(state="disabled")
            self.btn_cancel.config(state="normal")
            self.progress["value"] = 0
            self.lbl_status.config(text="Running…")

            def worker():
                try:
                    convert(inp, mode, out, start_id=start,
                            log_fn=lambda m: self.after(0, self._log, m),
                            progress_fn=lambda v: self.after(0, self._set_progress, v),
                            cancel_event=self._cancel_event)
                except Exception as e:
                    msg = f"[FATAL] {e}\n{traceback.format_exc()}"
                    self.after(0, self._log, msg)
                finally:
                    self.after(0, self._done)

            threading.Thread(target=worker, daemon=True).start()

        def _done(self):
            self._running = False
            self.btn_run.config(state="normal")
            self.btn_cancel.config(state="disabled")
            self.lbl_status.config(text="Done")
            self._update_db_info()

        def _cancel(self):
            self._cancel_event.set()
            self.lbl_status.config(text="Cancelling after the current exam…")

        def _set_progress(self, v):
            self.progress["value"] = v

        def _log(self, msg):
            self.log_text.config(state="normal")
            self.log_text.insert("end", msg + "\n")
            self.log_text.see("end")
            self.log_text.config(state="disabled")

        def _clear_log(self):
            self.log_text.config(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.config(state="disabled")

    App().mainloop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        run_gui()
        return 0
    if argv == ["--check-deps"]:
        miss = missing_dependencies()
        print("dcm2niix:", find_dcm2niix())
        print("missing:", ", ".join(miss) if miss else "none")
        return 1 if miss else 0
    ap = argparse.ArgumentParser(description="AnonyPET — DICOM PET/CT folder → NIfTI database")
    ap.add_argument("mode", choices=["batch", "single"],
                    help="batch: input holds many exams; single: input is one exam "
                         "(any folder layout in both cases)")
    ap.add_argument("input")
    ap.add_argument("output", help="database folder (appended to if it has metadata.csv)")
    ap.add_argument("--start-id", default="0001", help="first PID for a new database")
    args = ap.parse_args(argv)
    miss = missing_dependencies()
    if miss:
        print("Missing dependencies: " + ", ".join(miss), file=sys.stderr)
        return 2
    stats = convert(args.input, args.mode, args.output, start_id=args.start_id)
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

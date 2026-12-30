"""Stage 0.5: Environment, RAM budget, and raw UCSC Xena TCGA-BRCA preflight inspection."""

from __future__ import annotations

import argparse
import gzip
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest_sha256.json"
PREFLIGHT_JSON = REPO_ROOT / "results" / "audits" / "stage0_5_preflight.json"

RAM_LIMIT_GB = 10.0
REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "lifelines",
    "scikit-survival",
    "mofapy2",
    "h5py",
    "matplotlib",
    "seaborn",
    "psutil",
    "pytest",
    "requests",
]

SURVIVAL_FILE = "Survival_SupplementalTable_S1_20171025_xena_sp"
SUBTYPE_FILE = "TCGASubtype.20170308.tsv.gz"
CLINICAL_FILE = "BRCA_clinicalMatrix.tsv"
OMICS_FILES = [
    ("mrna_hiseqv2", "HiSeqV2.gz"),
    ("rppa_rbn", "RPPA_RBN.gz"),
    ("gistic2_cna", "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"),
]


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / (1024**3)


def collect_environment() -> dict:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "MISSING"
            missing.append(pkg)

    vm = psutil.virtual_memory()
    return {
        "python_version": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_gb": round(vm.available / (1024**3), 2),
        "ram_budget_limit_gb": RAM_LIMIT_GB,
        "package_versions": versions,
        "missing_packages": missing,
    }


def _sample_type_suffix_counts(sample_ids: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sid in sample_ids:
        parts = sid.split("-")
        code = parts[3][:2] if len(parts) >= 4 else "OTHER"
        counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


def _inspect_gz_matrix(path: Path, sample_rows: int = 500) -> tuple[dict, set[str]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        sample_cols = [c.strip() for c in header[1:] if c.strip().startswith("TCGA-")]
        n_rows = 0
        for _ in fh:
            n_rows += 1

    df_sample = pd.read_csv(path, sep="\t", compression="gzip", nrows=sample_rows, low_memory=False)
    num_cols = [c for c in sample_cols if c in df_sample.columns]
    vals = df_sample[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    n_total = vals.size
    n_nan = int(np.isnan(vals).sum()) if n_total else 0
    finite = vals[np.isfinite(vals)]
    info = {
        "file": path.name,
        "present": True,
        "bytes": int(path.stat().st_size),
        "id_col": header[0],
        "n_features": int(n_rows),
        "n_samples": int(len(sample_cols)),
        "sample_suffix_counts": _sample_type_suffix_counts(set(sample_cols)),
        "sampled_rows": int(min(sample_rows, n_rows)),
        "sample_nan_fraction": round(float(n_nan / n_total), 6) if n_total else None,
        "sample_min": round(float(np.min(finite)), 4) if finite.size else None,
        "sample_median": round(float(np.median(finite)), 4) if finite.size else None,
        "sample_max": round(float(np.max(finite)), 4) if finite.size else None,
        "has_negative_values": bool(np.any(finite < 0)) if finite.size else False,
    }
    return info, set(sample_cols)


def _to_patient(sample_ids: set[str]) -> set[str]:
    return {"-".join(s.split("-")[:3]) for s in sample_ids}


def _primary_only(sample_ids: set[str]) -> set[str]:
    return {s for s in sample_ids if len(s.split("-")) >= 4 and s.split("-")[3].startswith("01")}


def inspect_raw_data() -> dict:
    peak_rss = rss_gb()
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    out: dict = {
        "status": "INSPECTED",
        "raw_dir": str(RAW_DIR),
        "manifest_locked_files": len(manifest.get("files", {})),
    }

    # 1. Survival supplemental table (Liu et al. 2018 TCGA-CDR)
    surv_path = RAW_DIR / SURVIVAL_FILE
    surv_samples: set[str] = set()
    surv_brca_patients: set[str] = set()
    if surv_path.exists():
        surv = pd.read_csv(surv_path, sep="\t", low_memory=False)
        peak_rss = max(peak_rss, rss_gb())
        brca_col = "cancer type abbreviation" if "cancer type abbreviation" in surv.columns else None
        brca_surv = surv[surv[brca_col] == "BRCA"].copy() if brca_col else surv.copy()
        surv_samples = set(brca_surv["sample"].dropna().astype(str).str.strip()) if "sample" in brca_surv.columns else set()
        surv_brca_patients = set(brca_surv["_PATIENT"].dropna().astype(str).str.strip()) if "_PATIENT" in brca_surv.columns else _to_patient(surv_samples)

        s_info: dict = {
            "file": SURVIVAL_FILE,
            "bytes": int(surv_path.stat().st_size),
            "all_columns": list(surv.columns),
            "total_pancan_rows": int(surv.shape[0]),
            "brca_rows": int(brca_surv.shape[0]),
            "brca_unique_samples": len(surv_samples),
            "brca_unique_patients": len(surv_brca_patients),
            "brca_sample_suffix_counts": _sample_type_suffix_counts(surv_samples),
        }
        for ep, tcol in [("OS", "OS.time"), ("PFI", "PFI.time"), ("DSS", "DSS.time"), ("DFI", "DFI.time")]:
            if ep in brca_surv.columns:
                ev = pd.to_numeric(brca_surv[ep], errors="coerce")
                tm = pd.to_numeric(brca_surv[tcol], errors="coerce") if tcol in brca_surv.columns else pd.Series(dtype=float)
                s_info[ep] = {
                    "n_non_missing": int(ev.notna().sum()),
                    "n_events": int((ev == 1).sum()),
                    "n_censored": int((ev == 0).sum()),
                    "event_rate": round(float((ev == 1).sum() / ev.notna().sum()), 4) if ev.notna().any() else None,
                    "time_n_missing": int(tm.isna().sum()) if len(tm) else None,
                    "time_n_zero": int((tm == 0).sum()) if len(tm) else None,
                    "time_n_negative": int((tm < 0).sum()) if len(tm) else None,
                    "time_median_days": round(float(tm.median()), 1) if tm.notna().any() else None,
                    "time_max_days": round(float(tm.max()), 1) if tm.notna().any() else None,
                }
        for col in ["Redaction", "gender", "ajcc_pathologic_tumor_stage"]:
            if col in brca_surv.columns:
                s_info[f"{col}_counts"] = brca_surv[col].fillna("MISSING").astype(str).value_counts().to_dict()
        if "age_at_initial_pathologic_diagnosis" in brca_surv.columns:
            age = pd.to_numeric(brca_surv["age_at_initial_pathologic_diagnosis"], errors="coerce")
            s_info["age_summary"] = {
                "n_missing": int(age.isna().sum()),
                "min": float(age.min()) if age.notna().any() else None,
                "median": float(age.median()) if age.notna().any() else None,
                "max": float(age.max()) if age.notna().any() else None,
            }
        out["survival_cdr"] = s_info
    else:
        out["survival_cdr"] = {"file": SURVIVAL_FILE, "present": False}

    # 2. PanCanAtlas Subtypes
    sub_path = RAW_DIR / SUBTYPE_FILE
    sub_samples: set[str] = set()
    if sub_path.exists():
        sub = pd.read_csv(sub_path, sep="\t", compression="gzip", low_memory=False)
        peak_rss = max(peak_rss, rss_gb())
        brca_sub = sub[sub["cancer.type"] == "BRCA"].copy() if "cancer.type" in sub.columns else sub.copy()
        id_col = "pan.samplesID" if "pan.samplesID" in brca_sub.columns else brca_sub.columns[0]
        raw_ids = brca_sub[id_col].dropna().astype(str).str.strip()
        sub_samples_15 = {"-".join(x.split("-")[:4])[:15] for x in raw_ids}
        sub_samples = sub_samples_15
        sub_info: dict = {
            "file": SUBTYPE_FILE,
            "bytes": int(sub_path.stat().st_size),
            "columns": list(sub.columns),
            "brca_rows": int(brca_sub.shape[0]),
            "brca_unique_sample15": len(sub_samples_15),
        }
        for col in ["Subtype_mRNA", "Subtype_Selected", "Subtype_DNAmeth", "Subtype_CNA", "Subtype_Protein"]:
            if col in brca_sub.columns:
                sub_info[f"{col}_counts"] = brca_sub[col].fillna("MISSING").astype(str).value_counts().to_dict()
        out["subtypes"] = sub_info
    else:
        out["subtypes"] = {"file": SUBTYPE_FILE, "present": False}

    # 3. BRCA Clinical Matrix
    clin_path = RAW_DIR / CLINICAL_FILE
    clin_samples: set[str] = set()
    clin_patients: set[str] = set()
    if clin_path.exists():
        clin = pd.read_csv(clin_path, sep="\t", low_memory=False)
        peak_rss = max(peak_rss, rss_gb())
        id_col = "sampleID" if "sampleID" in clin.columns else clin.columns[0]
        clin_samples = set(clin[id_col].dropna().astype(str).str.strip())
        clin_patients = set(clin["_PATIENT"].dropna().astype(str).str.strip()) if "_PATIENT" in clin.columns else _to_patient(clin_samples)
        key_cols = [
            c for c in clin.columns
            if any(k in c.lower() for k in ["er_status", "pr_status", "her2", "pam50", "sample_type", "stage", "gender", "age_at_initial", "tss", "batch"])
        ]
        c_info: dict = {
            "file": CLINICAL_FILE,
            "bytes": int(clin_path.stat().st_size),
            "n_rows": int(clin.shape[0]),
            "n_cols": int(clin.shape[1]),
            "n_unique_samples": len(clin_samples),
            "n_unique_patients": len(clin_patients),
            "key_matched_columns": key_cols[:40],
        }
        for col in [
            "sample_type",
            "breast_carcinoma_estrogen_receptor_status",
            "breast_carcinoma_progesterone_receptor_status",
            "lab_proc_her2_neu_immunohistochemistry_receptor_status",
            "PAM50Call_RNAseq",
            "pathologic_stage",
            "gender",
        ]:
            if col in clin.columns:
                c_info[f"{col}_counts"] = clin[col].fillna("MISSING").astype(str).value_counts().to_dict()
        out["clinical_matrix"] = c_info
    else:
        out["clinical_matrix"] = {"file": CLINICAL_FILE, "present": False}

    # 4. Three Omics Matrices
    omics_info: dict[str, dict] = {}
    omics_samples: dict[str, set[str]] = {}
    for key, fname in OMICS_FILES:
        p = RAW_DIR / fname
        if not p.exists():
            omics_info[key] = {"file": fname, "present": False}
            continue
        info, s_set = _inspect_gz_matrix(p)
        omics_info[key] = info
        omics_samples[key] = s_set
        peak_rss = max(peak_rss, rss_gb())
    out["omics_matrices"] = omics_info

    # 5. Exact Sample & Patient Overlaps (Primary Tumor -01 vs All)
    if surv_samples and clin_samples and len(omics_samples) == len(OMICS_FILES):
        s_mrna = omics_samples["mrna_hiseqv2"]
        s_rppa = omics_samples["rppa_rbn"]
        s_cna = omics_samples["gistic2_cna"]

        all_common = surv_samples & clin_samples & s_mrna & s_rppa & s_cna
        prim_common = _primary_only(all_common)
        mrna_cna_prim = _primary_only(surv_samples & clin_samples & s_mrna & s_cna)
        with_sub_prim = prim_common & sub_samples if sub_samples else set()

        out["modality_overlap"] = {
            "survival_brca_samples": len(surv_samples),
            "clinical_samples": len(clin_samples),
            "mrna_hiseqv2_samples": len(s_mrna),
            "rppa_rbn_samples": len(s_rppa),
            "gistic2_cna_samples": len(s_cna),
            "subtypes_brca_sample15": len(sub_samples),
            "common_all_samples_surv_clin_3omics": len(all_common),
            "common_primary_01_surv_clin_3omics": len(prim_common),
            "common_primary_01_patients_3omics": len(_to_patient(prim_common)),
            "common_primary_01_surv_clin_mrna_cna": len(mrna_cna_prim),
            "common_primary_01_all_plus_subtypes": len(with_sub_prim),
        }

    out["peak_rss_gb"] = round(float(peak_rss), 4)
    out["within_ram_budget"] = bool(peak_rss <= RAM_LIMIT_GB)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0.5 environment & preflight check.")
    parser.add_argument("--env-only", action="store_true", help="Only check Python environment and RAM budget.")
    args = parser.parse_args()

    payload = {
        "schema_version": "3.0",
        "stage": "0.5_preflight",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment(),
        "raw_data": {"status": "SKIPPED_ENV_ONLY"} if args.env_only else inspect_raw_data(),
    }

    PREFLIGHT_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    env = payload["environment"]
    print(f"Python: {env['python_version']} | Platform: {env['platform']}")
    print(f"RAM: {env['available_ram_gb']} / {env['total_ram_gb']} GiB available (limit <= {RAM_LIMIT_GB} GiB)")
    print(f"Missing packages: {env['missing_packages']}")

    raw = payload["raw_data"]
    if raw.get("status") == "INSPECTED":
        print(f"Manifest locked files: {raw.get('manifest_locked_files')}")
        print(f"Modality overlap: {raw.get('modality_overlap')}")
        print(f"Peak RSS: {raw.get('peak_rss_gb')} GiB (within budget: {raw.get('within_ram_budget')})")

    print(f"Preflight JSON written to: {PREFLIGHT_JSON}")
    return 1 if env["missing_packages"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Query the ENCODE REST API and download peak BED files for A549.

Downloads:
  - H3K27ac ChIP-seq peaks  (marks active enhancers)
  - ATAC-seq peaks           (marks open chromatin / accessible regions)

All data is publicly available — no auth needed.
Files are saved as narrowPeak BED (gzipped) under data/raw/encode/.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import download_file

ENCODE_BASE = "https://www.encodeproject.org"
HEADERS = {"Accept": "application/json"}

NARROWPEAK_COLS = [
    "Chromosome", "Start", "End", "Name", "Score",
    "Strand", "signalValue", "pValue", "qValue", "peak",
]


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def query_encode_experiments(
    cell_line: str,
    target_label: str | None,
    assay_title: str,
    status: str = "released",
) -> list[dict]:
    import requests
    # ENCODE quirk: mixing assay_title + target.label can return 404.
    # If target_label is given (e.g. H3K27ac), filter by target only.
    # If target_label is absent (e.g. ATAC-seq), filter by assay_title only.
    params: dict = {
        "type": "Experiment",
        "biosample_ontology.term_name": cell_line,
        "format": "json",
        "limit": "all",
    }
    if target_label:
        params["target.label"] = target_label
    else:
        params["assay_title"] = assay_title
    url = f"{ENCODE_BASE}/search/"
    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    hits = resp.json().get("@graph", [])
    print(f"Found {len(hits)} experiments: cell_line={cell_line}, target={target_label}, assay={assay_title}")
    return hits


def _score_file(f: dict) -> int:
    desc = (f.get("output_type") or "").lower()
    if "optimal idr" in desc:
        return 3
    if "replicated" in desc:
        return 2
    if "pseudoreplicated" in desc:
        return 1
    return 0


def get_best_bed_url(experiment_accession: str) -> str | None:
    import requests
    url = f"{ENCODE_BASE}/experiments/{experiment_accession}/?format=json&frame=object"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    if resp.status_code != 200:
        return None
    exp = resp.json()

    candidates = []
    for f_ref in exp.get("files", []):
        file_url = (
            f"{ENCODE_BASE}{f_ref}?format=json&frame=object"
            if isinstance(f_ref, str)
            else None
        )
        if file_url:
            fr = requests.get(file_url, headers=HEADERS, timeout=30)
            if fr.status_code != 200:
                continue
            f = fr.json()
        else:
            f = f_ref

        if f.get("file_type") == "bed narrowPeak" and f.get("status") == "released":
            candidates.append(f)

    if not candidates:
        return None
    best = sorted(candidates, key=_score_file, reverse=True)[0]
    href = best.get("href") or best.get("cloud_metadata", {}).get("url")
    if href and href.startswith("/"):
        return f"{ENCODE_BASE}{href}"
    return href


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_encode_peaks(
    cell_line: str,
    target_label: str,
    assay_title: str,
    output_dir: str | Path,
    filename_prefix: str = "",
) -> Path | None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = query_encode_experiments(cell_line, target_label, assay_title)
    if not experiments:
        print(f"WARNING: No experiments found for {cell_line}/{target_label}/{assay_title}")
        return None

    for exp in experiments:
        accession = exp.get("accession") or exp.get("@id", "").strip("/").split("/")[-1]
        bed_url = get_best_bed_url(accession)
        if bed_url:
            suffix = ".bed.gz" if bed_url.endswith(".gz") else ".bed"
            tag = (target_label or assay_title).replace(" ", "_")
            fname = f"{filename_prefix}_{tag}{suffix}" if filename_prefix else f"{accession}_{tag}{suffix}"
            out_path = output_dir / fname
            return download_file(bed_url, out_path)

    print(f"WARNING: Could not find a downloadable BED file for {cell_line}/{target_label}")
    return None


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_peaks(path: str | Path) -> pd.DataFrame:
    """Read a narrowPeak BED file (plain or gzipped) into a DataFrame."""
    path = Path(path)
    compression = "gzip" if str(path).endswith(".gz") else None
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=NARROWPEAK_COLS,
        compression=compression,
    )
    if not df["Chromosome"].astype(str).str.startswith("chr").all():
        df["Chromosome"] = "chr" + df["Chromosome"].astype(str)
    df["Start"] = df["Start"].astype(int)
    df["End"] = df["End"].astype(int)
    return df


def summarise_peaks(df: pd.DataFrame, label: str = "") -> None:
    print(
        f"{label} peaks: {len(df):,} total | "
        f"{df['Chromosome'].nunique()} chromosomes | "
        f"signalValue: mean={df['signalValue'].mean():.2f}, max={df['signalValue'].max():.2f}"
    )

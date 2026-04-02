"""Run Day 1: download ENCODE peaks + Gencode GTF, then check PSI."""
import sys
sys.path.insert(0, ".")

from pathlib import Path
from src.utils.io import load_config
from src.data.encode_loader import download_encode_peaks, load_peaks, summarise_peaks
from src.data.genome_loader import download_gencode_gtf, load_exon_annotations, extract_tss

cfg = load_config("config.yaml")
encode_dir  = Path(cfg["paths"]["encode_dir"])
gencode_dir = Path(cfg["paths"]["gencode_dir"])
cell        = cfg["encode"]["cell_line"]
prefix      = cfg["encode"]["output_prefix"]

# --- H3K27ac ---
print("\n=== H3K27ac peaks ===")
h3k_path = download_encode_peaks(
    cell_line=cell,
    target_label=cfg["encode"]["h3k27ac"]["target"],
    assay_title=cfg["encode"]["h3k27ac"]["assay"],
    output_dir=encode_dir,
    filename_prefix=prefix,
)
if h3k_path:
    h3k = load_peaks(h3k_path)
    summarise_peaks(h3k, "H3K27ac")

# --- ATAC-seq ---
print("\n=== ATAC-seq peaks ===")
atac_path = download_encode_peaks(
    cell_line=cell,
    target_label=cfg["encode"]["atac"]["target"],
    assay_title=cfg["encode"]["atac"]["assay"],
    output_dir=encode_dir,
    filename_prefix=prefix,
)
if atac_path:
    atac = load_peaks(atac_path)
    summarise_peaks(atac, "ATAC-seq")

# --- Gencode GTF ---
print("\n=== Gencode GTF ===")
gtf_gz = download_gencode_gtf(gencode_dir, cfg["gencode"]["gtf_url"])
print(f"GTF saved: {gtf_gz}  ({gtf_gz.stat().st_size / 1e6:.0f} MB)")

# --- PSI check ---
print("\n=== TCGA PSI check ===")
psi_path = Path(cfg["paths"]["tcga_dir"]) / cfg["tcga"]["psi_filename"]
alts = list(Path(cfg["paths"]["tcga_dir"]).glob("*.txt")) + list(Path(cfg["paths"]["tcga_dir"]).glob("PSI_download_LUAD.txt"))
if psi_path.exists() and psi_path.stat().st_size > 0:
    print(f"PSI file found: {psi_path}  ({psi_path.stat().st_size / 1e6:.2f} MB)")
else:
    print(f"PSI file not found or empty at: {psi_path}")
    print("All files in tcga dir:", [f.name for f in Path(cfg['paths']['tcga_dir']).iterdir()])

print("\nDay 1 done.")

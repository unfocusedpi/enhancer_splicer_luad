"""Download and parse Gencode GTF annotations and hg38 reference sequences.

Uses pandas + bioframe for interval operations (no pyranges / C extensions needed).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import decompress_gz, download_file


# ---------------------------------------------------------------------------
# GTF download and parsing
# ---------------------------------------------------------------------------

def download_gencode_gtf(output_dir: str | Path, gtf_url: str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = gtf_url.split("/")[-1]
    return download_file(gtf_url, output_dir / fname)


def _parse_attribute(attr_str: str, key: str) -> str:
    """Extract one key from a GTF attribute string."""
    for part in attr_str.split(";"):
        part = part.strip()
        if part.startswith(key + " "):
            return part.split(" ", 1)[1].strip('"')
    return ""


def load_gtf_as_df(gtf_path: str | Path) -> pd.DataFrame:
    """Parse a GTF file (plain or gzipped) into a DataFrame."""
    gtf_path = Path(gtf_path)
    compression = "gzip" if str(gtf_path).endswith(".gz") else None
    rows = []
    open_fn = __import__("gzip").open if compression else open
    mode = "rt"
    with open_fn(str(gtf_path), mode) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, source, feature, start, end, score, strand, frame, attrs = parts
            if not chrom.startswith("chr"):
                chrom = "chr" + chrom
            rows.append({
                "Chromosome": chrom,
                "Start": int(start) - 1,  # convert to 0-based
                "End": int(end),
                "Strand": strand,
                "Feature": feature,
                "Attributes": attrs,
            })
    df = pd.DataFrame(rows)
    print(f"GTF loaded: {len(df):,} records.")
    return df


def load_exon_annotations(gtf_path: str | Path, chromosomes: list[str] | None = None) -> pd.DataFrame:
    """Return a DataFrame of exon-level annotations from the GTF."""
    df = load_gtf_as_df(gtf_path)
    exons = df[df["Feature"] == "exon"].copy()

    # Extract key attributes
    exons["gene_id"]       = exons["Attributes"].apply(lambda a: _parse_attribute(a, "gene_id"))
    exons["gene_name"]     = exons["Attributes"].apply(lambda a: _parse_attribute(a, "gene_name"))
    exons["transcript_id"] = exons["Attributes"].apply(lambda a: _parse_attribute(a, "transcript_id"))
    exons["exon_id"]       = exons["Attributes"].apply(lambda a: _parse_attribute(a, "exon_id"))

    # Build exon_id if not present
    mask = exons["exon_id"] == ""
    exons.loc[mask, "exon_id"] = (
        exons.loc[mask, "gene_id"] + "_"
        + exons.loc[mask, "Chromosome"] + ":"
        + exons.loc[mask, "Start"].astype(str) + "-"
        + exons.loc[mask, "End"].astype(str)
    )

    exons = exons.drop(columns=["Attributes", "Feature"])

    if chromosomes is not None:
        exons = exons[exons["Chromosome"].isin(chromosomes)]

    exons = exons.drop_duplicates(subset=["exon_id"]).reset_index(drop=True)
    print(f"Exon annotations: {len(exons):,} unique exons.")
    return exons


def extract_tss(gtf_path: str | Path, chromosomes: list[str] | None = None) -> pd.DataFrame:
    """Return one TSS row per gene (0-based coordinate)."""
    df = load_gtf_as_df(gtf_path)
    genes = df[df["Feature"] == "gene"].copy()

    genes["gene_id"]   = genes["Attributes"].apply(lambda a: _parse_attribute(a, "gene_id"))
    genes["gene_name"] = genes["Attributes"].apply(lambda a: _parse_attribute(a, "gene_name"))

    if chromosomes is not None:
        genes = genes[genes["Chromosome"].isin(chromosomes)]

    genes["TSS"] = genes.apply(
        lambda r: r["Start"] if r["Strand"] == "+" else r["End"], axis=1
    )

    tss = genes[["gene_id", "gene_name", "Chromosome", "Strand", "TSS"]].drop_duplicates("gene_id").reset_index(drop=True)
    print(f"TSS extracted for {len(tss):,} genes.")
    return tss


# ---------------------------------------------------------------------------
# FASTA
# ---------------------------------------------------------------------------

def download_fasta(output_dir: str | Path, fasta_url: str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = fasta_url.split("/")[-1]
    return download_file(fasta_url, output_dir / fname)


def prepare_fasta(gz_path: str | Path) -> Path:
    fa_path = decompress_gz(gz_path)
    _index_fasta(fa_path)
    return fa_path


def _index_fasta(fa_path: Path) -> None:
    fai = Path(str(fa_path) + ".fai")
    if fai.exists():
        return
    print(f"Indexing {fa_path.name} ...")
    from pyfaidx import Fasta
    Fasta(str(fa_path))
    print("Indexing complete.")


_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def get_sequence(fasta_path: str | Path, chrom: str, start: int, end: int, strand: str = "+") -> str:
    """Fetch a genomic subsequence (0-based half-open). Handles reverse complement."""
    from pyfaidx import Fasta
    fa = Fasta(str(fasta_path), as_raw=True, sequence_always_upper=True)
    try:
        seq = str(fa[chrom][start:end]).upper()
    except KeyError:
        alt = chrom.replace("chr", "") if chrom.startswith("chr") else f"chr{chrom}"
        seq = str(fa[alt][start:end]).upper()
    if strand == "-":
        seq = seq.translate(_COMPLEMENT)[::-1]
    return seq

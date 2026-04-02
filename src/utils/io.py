"""Shared I/O utilities: downloading files with progress bars, loading config."""

import gzip
import shutil
import yaml
from pathlib import Path

import requests
from tqdm import tqdm


def load_config(config_path: str | Path = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def download_file(url: str, output_path: str | Path, chunk_size: int = 1 << 20) -> Path:
    """Download a file from url to output_path, showing a progress bar.

    Skips download if the file already exists.
    Returns the output path.
    """
    output_path = Path(output_path)
    if output_path.exists():
        print(f"[skip] Already exists: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(output_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=output_path.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                bar.update(len(chunk))

    return output_path


def decompress_gz(gz_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Decompress a .gz file. Returns the path to the decompressed file.

    If out_path is None, strips the .gz suffix.
    Skips if the decompressed file already exists.
    """
    gz_path = Path(gz_path)
    if out_path is None:
        out_path = gz_path.with_suffix("")
    out_path = Path(out_path)

    if out_path.exists():
        print(f"[skip] Already decompressed: {out_path}")
        return out_path

    print(f"Decompressing {gz_path.name} ...")
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    return out_path


def save_parquet(df, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=True)
    print(f"Saved {path}  ({len(df):,} rows)")


def load_parquet(path: str | Path):
    import pandas as pd
    return pd.read_parquet(path)

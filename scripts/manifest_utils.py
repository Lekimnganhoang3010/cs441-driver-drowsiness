"""Read/write frames/manifest.csv. Each source script replaces only its own rows."""
import pandas as pd

from config import MANIFEST, MANIFEST_COLS


def load_manifest() -> pd.DataFrame:
    if MANIFEST.exists():
        df = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
        for c in MANIFEST_COLS:           # older manifests may lack newer columns (e.g. video)
            if c not in df.columns:
                df[c] = ""
        return df[MANIFEST_COLS]
    return pd.DataFrame(columns=MANIFEST_COLS)


def replace_prefix_rows(rows: list[dict], path_prefix: str) -> pd.DataFrame:
    """Replace rows whose frame_path starts with `path_prefix` (one video's frames) with `rows`."""
    old = load_manifest()
    new = pd.DataFrame(rows, columns=MANIFEST_COLS).astype(str)
    df = pd.concat([old[~old["frame_path"].str.startswith(path_prefix)], new], ignore_index=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df


def write_source_rows(rows: list[dict], source: str, person_ids: set[str] | None = None) -> pd.DataFrame:
    """Replace rows of `source` (optionally only for `person_ids`) with `rows`."""
    old = load_manifest()
    drop = old["source"] == source
    if person_ids is not None:
        drop &= old["person_id"].isin(person_ids)
    new = pd.DataFrame(rows, columns=MANIFEST_COLS).astype(str)
    df = pd.concat([old[~drop], new], ignore_index=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df

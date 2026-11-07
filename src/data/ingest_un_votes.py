"""Ingest UN Digital Library GA roll-call votes → dyadic VoteSimilarity by year and topic."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import ensure_dir, load_config, logger, resolve_path, write_json


def _year_bounds(config: dict[str, Any]) -> tuple[int, int]:
    years = config["years"]
    y0 = int(years["analysis_start"])
    y1 = int(years["analysis_end"])
    if config.get("unga", {}).get("include_2025", False):
        y1 = max(y1, 2025)
    return y0, y1


def _rollcall_settings(config: dict[str, Any]) -> dict[str, Any]:
    rc = config.get("unga_rollcalls") or {}
    return {
        "vote_yes": str(rc.get("vote_yes", "Y")).strip().upper(),
        "vote_no": str(rc.get("vote_no", "N")).strip().upper(),
        "exclude": [str(x).strip().upper() for x in rc.get("exclude", ["A", "X"])],
        "min_mutual_votes": int(rc.get("min_mutual_votes", 5)),
        "chunk_size": int(rc.get("chunk_size", 500_000)),
    }


def topic_l1_from_subjects(subjects: str | float) -> list[str]:
    """First segment before '--' for each pipe-separated subject heading."""
    if subjects is None or (isinstance(subjects, float) and np.isnan(subjects)):
        return []
    parts = [p.strip() for p in str(subjects).split("|") if p.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        head = part.split("--")[0].strip()
        if head and head not in seen:
            seen.add(head)
            out.append(head)
    return out


def _vote_sign(code: str, *, yes: str, no: str) -> int | None:
    c = code.strip().upper()
    if c == yes:
        return 1
    if c == no:
        return -1
    return None


def _sorted_dyad(iso_i: str, iso_j: str) -> tuple[str, str]:
    if iso_i <= iso_j:
        return iso_i, iso_j
    return iso_j, iso_i


def accumulate_rollcall_pairs(
    iso3: list[str],
    signs: list[int],
    agree: dict[tuple[str, str], int],
    disagree: dict[tuple[str, str], int],
) -> None:
    n = len(iso3)
    for i in range(n):
        si = signs[i]
        for j in range(i + 1, n):
            sj = signs[j]
            a, b = _sorted_dyad(iso3[i], iso3[j])
            if si == sj:
                agree[(a, b)] += 1
            else:
                disagree[(a, b)] += 1


def dyad_counts_to_frame(
    agree: dict[tuple[str, str], int],
    disagree: dict[tuple[str, str], int],
    *,
    calendar_year: int,
    topic_l1: str | None,
    min_mutual: int,
) -> pd.DataFrame:
    keys = set(agree.keys()) | set(disagree.keys())
    rows: list[dict[str, Any]] = []
    for a, b in keys:
        na = agree.get((a, b), 0)
        nd = disagree.get((a, b), 0)
        mutual = na + nd
        if mutual < min_mutual:
            continue
        sim = (na - nd) / mutual
        row: dict[str, Any] = {
            "iso3_a": a,
            "iso3_b": b,
            "calendar_year": calendar_year,
            "n_agree": na,
            "n_disagree": nd,
            "n_mutual": mutual,
            "vote_similarity": float(sim),
            "vote_similarity_align": float((sim + 1.0) / 2.0),
        }
        if topic_l1 is not None:
            row["topic_l1"] = topic_l1
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_year_rollcalls(
    sub: pd.DataFrame,
    *,
    yes: str,
    no: str,
    exclude: list[str],
    min_mutual: int,
    calendar_year: int,
    topic_l1: str | None = None,
) -> pd.DataFrame:
    ex = set(exclude)
    agree: dict[tuple[str, str], int] = defaultdict(int)
    disagree: dict[tuple[str, str], int] = defaultdict(int)
    for _, grp in sub.groupby("undl_id", sort=False):
        iso_list: list[str] = []
        sign_list: list[int] = []
        for _, r in grp.iterrows():
            code = str(r["ms_vote"]).strip().upper()
            if code in ex:
                continue
            sign = _vote_sign(code, yes=yes, no=no)
            if sign is None:
                continue
            iso_list.append(str(r["iso3"]).upper())
            sign_list.append(sign)
        if len(iso_list) >= 2:
            accumulate_rollcall_pairs(iso_list, sign_list, agree, disagree)
    return dyad_counts_to_frame(
        agree,
        disagree,
        calendar_year=calendar_year,
        topic_l1=topic_l1,
        min_mutual=min_mutual,
    )


def _load_raw(config: dict[str, Any]) -> pd.DataFrame:
    rc = config["unga_rollcalls"]
    raw_dir = resolve_path(config, rc.get("path_key", "raw_un_votes"))
    path = raw_dir / rc["source_file"]
    settings = _rollcall_settings(config)
    chunks: list[pd.DataFrame] = []
    y0, y1 = _year_bounds(config)
    usecols = [
        "undl_id",
        "ms_code",
        "ms_vote",
        "date",
        "session",
        "resolution",
        "subjects",
        "title",
        "agenda_title",
    ]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=settings["chunk_size"], low_memory=False):
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk["calendar_year"] = chunk["date"].dt.year
        chunk = chunk[chunk["calendar_year"].between(y0, y1)]
        if chunk.empty:
            continue
        chunk["iso3"] = chunk["ms_code"].astype(str).str.strip().str.upper()
        chunk["ms_vote"] = chunk["ms_vote"].astype(str).str.strip().str.upper()
        chunk["session"] = chunk["session"].astype(str).str.strip()
        chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def _build_records(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = df.drop_duplicates(subset=["undl_id", "iso3", "ms_vote", "calendar_year"]).copy()
    records = base[
        [
            "undl_id",
            "iso3",
            "ms_vote",
            "date",
            "calendar_year",
            "session",
            "resolution",
            "subjects",
        ]
    ].copy()
    records["date"] = records["date"].dt.strftime("%Y-%m-%d")

    catalog = (
        df.groupby("undl_id", as_index=False)
        .agg(
            session=("session", "first"),
            date=("date", "min"),
            calendar_year=("calendar_year", "first"),
            resolution=("resolution", "first"),
            subjects=("subjects", "first"),
            title=("title", "first"),
            agenda_title=("agenda_title", "first"),
            n_voters=("iso3", "count"),
        )
    )
    catalog["date"] = catalog["date"].dt.strftime("%Y-%m-%d")
    catalog["topic_l1_tags"] = catalog["subjects"].map(lambda s: "|".join(topic_l1_from_subjects(s)))
    return records, catalog


def _session_catalog(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("session", as_index=False).agg(
        min_date=("date", "min"),
        max_date=("date", "max"),
        n_rows=("undl_id", "count"),
        n_rollcalls=("undl_id", "nunique"),
    )
    g["min_date"] = g["min_date"].dt.strftime("%Y-%m-%d")
    g["max_date"] = g["max_date"].dt.strftime("%Y-%m-%d")
    years = (
        df.groupby("session")["calendar_year"]
        .apply(lambda s: sorted(int(x) for x in s.dropna().unique()))
        .reset_index(name="calendar_years")
    )
    return g.merge(years, on="session", how="left")


def _build_dyad_year_all(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    settings = _rollcall_settings(config)
    frames: list[pd.DataFrame] = []
    for year, sub in df.groupby("calendar_year", sort=True):
        part = _aggregate_year_rollcalls(
            sub,
            yes=settings["vote_yes"],
            no=settings["vote_no"],
            exclude=settings["exclude"],
            min_mutual=settings["min_mutual_votes"],
            calendar_year=int(year),
            topic_l1=None,
        )
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"calendar_year": "year"})


def _build_dyad_year_topic(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    settings = _rollcall_settings(config)
    topic_rows: list[dict[str, Any]] = []
    for _, r in df.drop_duplicates(subset=["undl_id", "iso3", "ms_vote"]).iterrows():
        for topic in topic_l1_from_subjects(r.get("subjects")):
            topic_rows.append(
                {
                    "undl_id": r["undl_id"],
                    "iso3": r["iso3"],
                    "ms_vote": r["ms_vote"],
                    "calendar_year": r["calendar_year"],
                    "session": r["session"],
                    "topic_l1": topic,
                }
            )
    if not topic_rows:
        return pd.DataFrame()
    exploded = pd.DataFrame(topic_rows)
    frames: list[pd.DataFrame] = []
    for (year, topic), sub in exploded.groupby(["calendar_year", "topic_l1"], sort=True):
        part = _aggregate_year_rollcalls(
            sub,
            yes=settings["vote_yes"],
            no=settings["vote_no"],
            exclude=settings["exclude"],
            min_mutual=settings["min_mutual_votes"],
            calendar_year=int(year),
            topic_l1=str(topic),
        )
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"calendar_year": "year"})


def run(config: dict[str, Any]) -> dict[str, Any]:
    if not config.get("unga_rollcalls", {}).get("enabled", True):
        logger.info("unga_rollcalls disabled; skipping ingest_un_votes")
        return {"skipped": True}

    interim = ensure_dir(resolve_path(config, "interim"))
    raw = _load_raw(config)
    if raw.empty:
        logger.warning("No roll-call rows in configured year window")
        return {"n_rows": 0}

    settings = _rollcall_settings(config)
    records, catalog = _build_records(raw)
    sessions = _session_catalog(raw)
    dyad_year = _build_dyad_year_all(raw, config)
    dyad_topic = _build_dyad_year_topic(raw, config)

    records_path = interim / "un_vote_records.parquet"
    catalog_path = interim / "un_vote_catalog.parquet"
    session_path = interim / "unga_session_catalog.parquet"
    dyad_path = interim / "vote_similarity_dyad_year.parquet"
    dyad_topic_path = interim / "vote_similarity_dyad_year_topic_l1.parquet"

    records.to_parquet(records_path, index=False)
    catalog.to_parquet(catalog_path, index=False)
    sessions.to_parquet(session_path, index=False)
    dyad_year.to_parquet(dyad_path, index=False)
    dyad_topic.to_parquet(dyad_topic_path, index=False)

    meta = {
        "source_file": config["unga_rollcalls"]["source_file"],
        "year_bounds": list(_year_bounds(config)),
        "n_raw_rows": int(len(raw)),
        "n_records": int(len(records)),
        "n_rollcalls": int(catalog["undl_id"].nunique()),
        "n_sessions": int(sessions["session"].nunique()),
        "n_dyad_year": int(len(dyad_year)),
        "n_dyad_year_topic": int(len(dyad_topic)),
        "n_topic_l1": int(dyad_topic["topic_l1"].nunique()) if len(dyad_topic) else 0,
        "settings": settings,
        "outputs": {
            "un_vote_records": records_path.name,
            "un_vote_catalog": catalog_path.name,
            "unga_session_catalog": session_path.name,
            "vote_similarity_dyad_year": dyad_path.name,
            "vote_similarity_dyad_year_topic_l1": dyad_topic_path.name,
        },
    }
    write_json(interim / "metadata_un_votes.json", meta)
    logger.info(
        "Wrote UN roll-call interim (%d dyad-year, %d dyad-year-topic rows)",
        len(dyad_year),
        len(dyad_topic),
    )
    return meta


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run(load_config("config/analysis.yaml"))

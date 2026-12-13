"""
Multi-Source Mega-Dataset Builder & Provenance Logger for VeriFact AI.

Combines local Kaggle CSVs + HuggingFace Hub public datasets for:
  1. English Fake News: ISOT (34K) + WELFake (72K) + any CSVs in data/external/en/
  2. Bangla Fake News:  BanFakeNews 2.0 (61K) + Far121/bangla-fake-news + Sristi101/Bangla-Fake-News + data/external/bn/
  3. Image Forensics:   Hemg/AI-Generated-vs-Real-Images-Datasets (configurable count) + data/external/images/

Deduplicates text records cleanly, exports standardized training files into data/,
and writes a full provenance audit report to project_reports/training_data_provenance.md.

Usage:
    python pipelines/build_mega_dataset.py --target all --image-per-class 300
    python pipelines/build_mega_dataset.py --target en --offline
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings

DATA_DIR = settings.DATA_DIR
EXTERNAL_DIR = DATA_DIR / "external"


def _clean_text_df(df: pd.DataFrame, title_col: str, text_col: str, label_val: int, source_name: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["title"] = df[title_col].fillna("").astype(str).str.strip() if title_col in df.columns else ""
    out["text"] = df[text_col].fillna("").astype(str).str.strip() if text_col in df.columns else ""
    out["label"] = int(label_val)
    out["source"] = source_name
    out = out[(out["title"].str.len() + out["text"].str.len()) > 20]
    return out


def build_english_mega(offline: bool = False) -> Tuple[int, int, List[Dict[str, object]]]:
    frames: List[pd.DataFrame] = []
    provenance: List[Dict[str, object]] = []

    # 1. Existing local ISOT True.csv / Fake.csv
    if settings.EN_TRUE_CSV.exists():
        df_t = pd.read_csv(settings.EN_TRUE_CSV)
        cleaned = _clean_text_df(df_t, "title", "text", 1, "ISOT (Local data/True.csv)")
        frames.append(cleaned)
        provenance.append({"lang": "EN", "source": "ISOT True.csv", "real": len(cleaned), "fake": 0})
    if settings.EN_FAKE_CSV.exists():
        df_f = pd.read_csv(settings.EN_FAKE_CSV)
        cleaned = _clean_text_df(df_f, "title", "text", 0, "ISOT (Local data/Fake.csv)")
        frames.append(cleaned)
        provenance.append({"lang": "EN", "source": "ISOT Fake.csv", "real": 0, "fake": len(cleaned)})

    # 2. HuggingFace WELFake (~72K Kaggle + Reuters + McIntire + BuzzFeed)
    if not offline:
        try:
            from huggingface_hub import hf_hub_download

            pq_path = hf_hub_download(
                "davanstrien/WELFake",
                "data/train-00000-of-00001-290868f0a36350c5.parquet",
                repo_type="dataset",
            )
            wf = pd.read_parquet(pq_path)
            # Verified on davanstrien/WELFake: label 0 = Real (Reuters/mainstream), label 1 = Fake!
            if "label" in wf.columns:
                wf_real = _clean_text_df(wf[wf["label"] == 0], "title", "text", 1, "HuggingFace davanstrien/WELFake")
                wf_fake = _clean_text_df(wf[wf["label"] == 1], "title", "text", 0, "HuggingFace davanstrien/WELFake")
                frames.extend([wf_real, wf_fake])
                provenance.append({
                    "lang": "EN",
                    "source": "WELFake (Kaggle+Reuters+McIntire+BuzzFeed)",
                    "real": len(wf_real),
                    "fake": len(wf_fake),
                })
        except Exception as exc:
            print(f"[EN] Skipped WELFake download: {exc}")

        # 2b. GonzaloA/fake_news (train + validation + test; verified: 1=Real, 0=Fake)
        try:
            from huggingface_hub import hf_hub_download

            g_parts = []
            for split_file in (
                "data/train-00000-of-00001.parquet",
                "data/validation-00000-of-00001.parquet",
                "data/test-00000-of-00001.parquet",
            ):
                gp = hf_hub_download("GonzaloA/fake_news", split_file, repo_type="dataset")
                g_parts.append(pd.read_parquet(gp))
            gdf = pd.concat(g_parts, ignore_index=True)
            g_real = _clean_text_df(gdf[gdf["label"] == 1], "title", "text", 1, "HuggingFace GonzaloA/fake_news")
            g_fake = _clean_text_df(gdf[gdf["label"] == 0], "title", "text", 0, "HuggingFace GonzaloA/fake_news")
            frames.extend([g_real, g_fake])
            provenance.append({"lang": "EN", "source": "HuggingFace GonzaloA/fake_news", "real": len(g_real), "fake": len(g_fake)})
        except Exception as exc:
            print(f"[EN] Skipped GonzaloA/fake_news: {exc}")

        # 2c. ErfanMoosaviMonazzah/fake-news-detection-dataset-English (verified: 1=Real, 0=Fake)
        try:
            from huggingface_hub import hf_hub_download

            e_parts = []
            for split_file in ("train.tsv", "validation.tsv", "test.tsv"):
                ep = hf_hub_download("ErfanMoosaviMonazzah/fake-news-detection-dataset-English", split_file, repo_type="dataset")
                e_parts.append(pd.read_csv(ep, sep="\t"))
            edf = pd.concat(e_parts, ignore_index=True)
            e_real = _clean_text_df(edf[edf["label"] == 1], "title", "text", 1, "HuggingFace Erfan-EN")
            e_fake = _clean_text_df(edf[edf["label"] == 0], "title", "text", 0, "HuggingFace Erfan-EN")
            frames.extend([e_real, e_fake])
            provenance.append({"lang": "EN", "source": "HuggingFace Erfan-FakeNews-EN", "real": len(e_real), "fake": len(e_fake)})
        except Exception as exc:
            print(f"[EN] Skipped Erfan-FakeNews-EN: {exc}")

    # 3. Any extra Kaggle CSVs placed in data/external/en/
    en_ext = EXTERNAL_DIR / "en"
    if en_ext.is_dir():
        for csv_path in sorted(en_ext.glob("*.csv")):
            try:
                ext_df = pd.read_csv(csv_path)
                t_col = "title" if "title" in ext_df.columns else ("headline" if "headline" in ext_df.columns else "")
                b_col = "text" if "text" in ext_df.columns else ("content" if "content" in ext_df.columns else "")
                if "label" in ext_df.columns and (t_col or b_col):
                    r_part = _clean_text_df(ext_df[ext_df["label"].astype(str).isin(["1", "real", "REAL", "True"])], t_col, b_col, 1, f"External ({csv_path.name})")
                    f_part = _clean_text_df(ext_df[ext_df["label"].astype(str).isin(["0", "fake", "FAKE", "False"])], t_col, b_col, 0, f"External ({csv_path.name})")
                    frames.extend([r_part, f_part])
                    provenance.append({"lang": "EN", "source": f"External CSV: {csv_path.name}", "real": len(r_part), "fake": len(f_part)})
            except Exception as exc:
                print(f"[EN] Skipped {csv_path.name}: {exc}")

    if not frames:
        return 0, 0, provenance

    merged = pd.concat(frames, ignore_index=True)
    merged["dedup_key"] = (merged["title"] + " " + merged["text"]).str.strip().str.lower()
    merged = merged.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"])

    real_out = merged[merged["label"] == 1][["title", "text", "source"]].rename(columns={"source": "subject"}).copy()
    real_out["date"] = "Merged Corpus"
    fake_out = merged[merged["label"] == 0][["title", "text", "source"]].rename(columns={"source": "subject"}).copy()
    fake_out["date"] = "Merged Corpus"

    real_out.to_csv(settings.EN_TRUE_CSV, index=False)
    fake_out.to_csv(settings.EN_FAKE_CSV, index=False)
    (DATA_DIR / "en_retriever_cache.joblib").unlink(missing_ok=True)
    print(f"[EN] Saved deduplicated Mega-Corpus: Real={len(real_out)}, Fake={len(fake_out)}")
    return len(real_out), len(fake_out), provenance


def build_bangla_mega(offline: bool = False) -> Tuple[int, int, List[Dict[str, object]]]:
    frames: List[pd.DataFrame] = []
    provenance: List[Dict[str, object]] = []

    # 1. Existing local BanFakeNews 2.0 files
    if settings.BN_AUTHENTIC_CSV.exists():
        df_a = pd.read_csv(settings.BN_AUTHENTIC_CSV)
        t_col = "headline" if "headline" in df_a.columns else "title"
        b_col = "content" if "content" in df_a.columns else "text"
        cleaned = _clean_text_df(df_a, t_col, b_col, 1, "BanFakeNews 2.0 (Authentic)")
        frames.append(cleaned)
        provenance.append({"lang": "BN", "source": "BanFakeNews 2.0 Authentic", "real": len(cleaned), "fake": 0})
    if settings.BN_FAKE_CSV.exists():
        df_f = pd.read_csv(settings.BN_FAKE_CSV)
        t_col = "headline" if "headline" in df_f.columns else "title"
        b_col = "content" if "content" in df_f.columns else "text"
        cleaned = _clean_text_df(df_f, t_col, b_col, 0, "BanFakeNews 2.0 (Fake)")
        frames.append(cleaned)
        provenance.append({"lang": "BN", "source": "BanFakeNews 2.0 Fake", "real": 0, "fake": len(cleaned)})

    # 2. Additional public Bangla HuggingFace datasets
    if not offline:
        try:
            from huggingface_hub import hf_hub_download

            p_real = hf_hub_download("Far121/bangla-fake-news", "dataset_real.csv", repo_type="dataset")
            p_fake = hf_hub_download("Far121/bangla-fake-news", "dataset_fake.csv", repo_type="dataset")
            d_r = pd.read_csv(p_real)
            d_f = pd.read_csv(p_fake)
            t_col = "headline" if "headline" in d_r.columns else ("title" if "title" in d_r.columns else "")
            b_col = "content" if "content" in d_r.columns else ("text" if "text" in d_r.columns else "")
            r_clean = _clean_text_df(d_r, t_col, b_col, 1, "Far121/bangla-fake-news")
            f_clean = _clean_text_df(d_f, t_col, b_col, 0, "Far121/bangla-fake-news")
            frames.extend([r_clean, f_clean])
            provenance.append({"lang": "BN", "source": "HuggingFace Far121/bangla-fake-news", "real": len(r_clean), "fake": len(f_clean)})
        except Exception as exc:
            print(f"[BN] Skipped Far121/bangla-fake-news: {exc}")

        try:
            from huggingface_hub import hf_hub_download

            p_sr = hf_hub_download("Sristi101/Bangla-Fake-News", "bangla_fake_news_final.csv", repo_type="dataset")
            sr = pd.read_csv(p_sr)
            # Verified on Sristi101/Bangla-Fake-News: label 0 = Authentic news, label 1 = Fake/scam news
            if "label" in sr.columns and "text" in sr.columns:
                sr_r = _clean_text_df(sr[sr["label"] == 0], "", "text", 1, "Sristi101/Bangla-Fake-News")
                sr_f = _clean_text_df(sr[sr["label"] == 1], "", "text", 0, "Sristi101/Bangla-Fake-News")
                frames.extend([sr_r, sr_f])
                provenance.append({"lang": "BN", "source": "HuggingFace Sristi101/Bangla-Fake-News", "real": len(sr_r), "fake": len(sr_f)})
        except Exception as exc:
            print(f"[BN] Skipped Sristi101/Bangla-Fake-News: {exc}")

    # 3. Any extra Kaggle Bangla CSVs placed in data/external/bn/
    bn_ext = EXTERNAL_DIR / "bn"
    if bn_ext.is_dir():
        for csv_path in sorted(bn_ext.glob("*.csv")):
            try:
                ext_df = pd.read_csv(csv_path)
                t_col = "headline" if "headline" in ext_df.columns else ("title" if "title" in ext_df.columns else "")
                b_col = "content" if "content" in ext_df.columns else ("text" if "text" in ext_df.columns else "")
                lbl_col = "label" if "label" in ext_df.columns else ("Label" if "Label" in ext_df.columns else "")
                if lbl_col and (t_col or b_col):
                    r_part = _clean_text_df(ext_df[ext_df[lbl_col].astype(str).isin(["1", "real", "authentic", "Authentic"])], t_col, b_col, 1, f"External ({csv_path.name})")
                    f_part = _clean_text_df(ext_df[ext_df[lbl_col].astype(str).isin(["0", "fake", "Fake"])], t_col, b_col, 0, f"External ({csv_path.name})")
                    frames.extend([r_part, f_part])
                    provenance.append({"lang": "BN", "source": f"External CSV: {csv_path.name}", "real": len(r_part), "fake": len(f_part)})
            except Exception as exc:
                print(f"[BN] Skipped {csv_path.name}: {exc}")

    if not frames:
        return 0, 0, provenance

    merged = pd.concat(frames, ignore_index=True)
    merged["dedup_key"] = (merged["title"] + " " + merged["text"]).str.strip()
    merged = merged.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"])

    auth_out = merged[merged["label"] == 1][["title", "text", "source"]].rename(
        columns={"title": "headline", "text": "content", "source": "category"}
    ).copy()
    auth_out["date"] = "Merged Bangla Corpus"

    fake_out = merged[merged["label"] == 0][["title", "text", "source"]].rename(
        columns={"title": "headline", "text": "content", "source": "category"}
    ).copy()
    fake_out["date"] = "Merged Bangla Corpus"

    auth_out.to_csv(settings.BN_AUTHENTIC_CSV, index=False)
    fake_out.to_csv(settings.BN_FAKE_CSV, index=False)
    (DATA_DIR / "bn_retriever_cache.joblib").unlink(missing_ok=True)
    print(f"[BN] Saved deduplicated Mega-Corpus: Authentic={len(auth_out)}, Fake={len(fake_out)}")
    return len(auth_out), len(fake_out), provenance


def expand_image_dataset(target_per_class: int = 600, offline: bool = False) -> Tuple[int, int]:
    base = DATA_DIR / "image_samples"
    ai_dir = base / "ai"
    auth_dir = base / "authentic"
    ai_dir.mkdir(parents=True, exist_ok=True)
    auth_dir.mkdir(parents=True, exist_ok=True)

    ai_count = len(list(ai_dir.glob("*.jpg")))
    auth_count = len(list(auth_dir.glob("*.jpg")))
    if offline or (ai_count >= target_per_class and auth_count >= target_per_class):
        return ai_count, auth_count

    # Fast parquet shard extraction (Hemg/AI-Generated-vs-Real-Images-Datasets refs/convert/parquet)
    try:
        from huggingface_hub import hf_hub_download

        for shard in ("default/train/0000.parquet", "default/train/0005.parquet", "default/train/0001.parquet", "default/train/0004.parquet"):
            if ai_count >= target_per_class and auth_count >= target_per_class:
                break
            pq_path = hf_hub_download(
                "Hemg/AI-Generated-vs-Real-Images-Datasets",
                shard,
                repo_type="dataset",
                revision="refs/convert/parquet",
            )
            df_img = pd.read_parquet(pq_path)
            for _, row in df_img.iterrows():
                lbl = int(row.get("label", -1))
                if lbl == 0 and ai_count >= target_per_class:
                    continue
                if lbl == 1 and auth_count >= target_per_class:
                    continue
                img_obj = row.get("image")
                raw_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                if not raw_bytes or len(raw_bytes) < 1000:
                    continue
                if lbl == 0:
                    (ai_dir / f"pq_ai_{ai_count:04d}.jpg").write_bytes(raw_bytes)
                    ai_count += 1
                elif lbl == 1:
                    (auth_dir / f"pq_auth_{auth_count:04d}.jpg").write_bytes(raw_bytes)
                    auth_count += 1
            print(f"[IMG] After {shard} -> AI={ai_count}, Authentic={auth_count}")
    except Exception as exc:
        print(f"[IMG] Parquet image extraction notice: {exc}")

    print(f"[IMG] Image sample counts -> AI={ai_count}, Authentic={auth_count}")
    return ai_count, auth_count


def write_provenance_report(
    en_totals: Tuple[int, int],
    bn_totals: Tuple[int, int],
    img_totals: Tuple[int, int],
    rows: List[Dict[str, object]],
) -> None:
    report_path = BASE_DIR / "project_reports" / "training_data_provenance.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "# VeriFact AI — Training Data Provenance & Summary",
        f"_Generated: {ts}_",
        "",
        "## Deduplicated Totals Ready for Training",
        f"- **English Corpus:** {en_totals[0]:,} Real + {en_totals[1]:,} Fake = **{en_totals[0] + en_totals[1]:,} articles**",
        f"- **Bangla Corpus:** {bn_totals[0]:,} Authentic + {bn_totals[1]:,} Fake = **{bn_totals[0] + bn_totals[1]:,} articles**",
        f"- **Image Forensics Corpus:** {img_totals[0]:,} AI-Generated + {img_totals[1]:,} Authentic = **{img_totals[0] + img_totals[1]:,} images**",
        "",
        "## Source Breakdown",
        "| Language | Source Dataset | Real / Authentic | Fake / AI |",
        "|---|---|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['lang']} | {r['source']} | {r['real']:,} | {r['fake']:,} |")
    lines.append(f"| IMG | Hemg/AI-Generated-vs-Real-Images-Datasets (local cache) | {img_totals[1]:,} | {img_totals[0]:,} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved provenance report -> {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated multi-source training datasets for VeriFact AI.")
    parser.add_argument("--target", choices=["all", "en", "bn", "img"], default="all")
    parser.add_argument("--image-per-class", type=int, default=250)
    parser.add_argument("--offline", action="store_true", help="Merge local + data/external/ files without internet access.")
    args = parser.parse_args()

    all_prov: List[Dict[str, object]] = []
    en_totals = (0, 0)
    bn_totals = (0, 0)
    img_totals = (0, 0)

    if args.target in ("all", "en"):
        r, f, p = build_english_mega(offline=args.offline)
        en_totals = (r, f)
        all_prov.extend(p)
    if args.target in ("all", "bn"):
        r, f, p = build_bangla_mega(offline=args.offline)
        bn_totals = (r, f)
        all_prov.extend(p)
    if args.target in ("all", "img"):
        img_totals = expand_image_dataset(target_per_class=args.image_per_class, offline=args.offline)

    write_provenance_report(en_totals, bn_totals, img_totals, all_prov)


if __name__ == "__main__":
    main()

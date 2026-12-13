# VeriFact AI — Training Data Provenance & Summary
_Generated: 2026-12-13 12:57 UTC_

## Deduplicated Totals Ready for Training
- **English Corpus:** 51,846 Real + 45,884 Fake = **97,730 articles**
- **Bangla Corpus:** 49,209 Authentic + 9,737 Fake = **58,946 articles**
- **Image Forensics Corpus:** 120 AI-Generated + 73 Authentic = **193 images**

## Source Breakdown
| Language | Source Dataset | Real / Authentic | Fake / AI |
|---|---|---:|---:|
| EN | ISOT True.csv | 17,056 | 0 |
| EN | ISOT Fake.csv | 0 | 17,044 |
| EN | WELFake (Kaggle+Reuters+McIntire+BuzzFeed) | 35,028 | 37,057 |
| BN | BanFakeNews 2.0 Authentic | 48,630 | 0 |
| BN | BanFakeNews 2.0 Fake | 0 | 9,616 |
| BN | HuggingFace Far121/bangla-fake-news | 596 | 125 |
| BN | HuggingFace Sristi101/Bangla-Fake-News | 0 | 0 |
| IMG | Hemg/AI-Generated-vs-Real-Images-Datasets (local cache) | 73 | 120 |

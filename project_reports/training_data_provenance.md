# VeriFact AI — Training Data Provenance & Summary
_Generated: 2026-12-13 13:26 UTC_

## Deduplicated Totals Ready for Training
- **English Corpus:** 73,771 Real + 47,092 Fake = **120,863 articles**
- **Bangla Corpus:** 49,209 Authentic + 9,737 Fake = **58,946 articles**
- **Image Forensics Corpus:** 600 AI-Generated + 600 Authentic = **1,200 images**

## Source Breakdown
| Language | Source Dataset | Real / Authentic | Fake / AI |
|---|---|---:|---:|
| EN | ISOT True.csv | 51,846 | 0 |
| EN | ISOT Fake.csv | 0 | 45,884 |
| EN | WELFake (Kaggle+Reuters+McIntire+BuzzFeed) | 35,028 | 37,057 |
| EN | HuggingFace GonzaloA/fake_news | 21,923 | 18,663 |
| EN | HuggingFace Erfan-FakeNews-EN | 21,416 | 22,851 |
| BN | BanFakeNews 2.0 Authentic | 49,209 | 0 |
| BN | BanFakeNews 2.0 Fake | 0 | 9,737 |
| BN | HuggingFace Far121/bangla-fake-news | 596 | 125 |
| BN | HuggingFace Sristi101/Bangla-Fake-News | 0 | 0 |
| IMG | Hemg/AI-Generated-vs-Real-Images-Datasets (local cache) | 600 | 600 |

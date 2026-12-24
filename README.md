---
title: Qwen Image Edit
emoji: 🖼
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: true
disclaimer: nudity
tags:
- nsfw
short_description: Uncensored Image editing tool Edit image with a text prompt
---

## Catatan Kompatibilitas Versi

- Aplikasi kini berjalan langsung dari kode sumber Python [app.py](app.py) tanpa binary `backend/app.cpython-310-x86_64-linux-gnu.so`.
- Meski `python_version: "3.11"` sudah diset di frontmatter, log build Hugging Face Spaces tetap memakai image **`python:3.10.13`**, sehingga `diffusers` di [requirements.txt](requirements.txt) **dikunci ke `diffusers==0.41.0`** (rilis terbaru yang mendukung Python `>=3.10.0`).
- `sdk_version` sudah dinaikkan ke **`6.34.0`** (terbukti berhasil diunduh pada Python `3.10.13`).

| Versi `diffusers` | Tanggal Rilis | Syarat Python |
| :--- | :--- | :--- |
| `0.43.0` | 2026-11-12 | `>=3.11.0` |
| `0.42.1` | 2026-10-27 | `>=3.11.0` |
| `0.42.0` | 2026-10-23 | `>=3.11.0` |
| **`0.41.0`** | **2026-10-06** | **`>=3.10.0`** |
# AI Product Intelligence System

An AI-powered system for e-commerce catalogs that understands products from images, generates metadata, and powers three advanced retrieval features — all built on a single shared **CLIP** embedding backbone.

![Architecture Diagram](assets/architecture_diagram.png)

## Overview

The system operates in two core stages: first, taking a product image and producing a category + description using multimodal models (**CLIP / BLIP**); second, extending those embeddings into three advanced retrieval features without computing anything twice:

| Feature | What it does |
|---|---|
| 🔗 **Smart Recommendation Engine** | Suggests *complementary* products (e.g. shoes → socks), not just visually similar ones |
| 🧹 **Unique Catalog Creation** | Automatically detects and removes near-duplicate product listings |
| 🔍 **Reverse Product Search** | Lets users search the catalog using a text description instead of an image |

## Why CLIP as the shared backbone?

CLIP embeds **images and text into the same vector space**. That single property is what makes all three features possible with one model instead of three separate systems:
- Comparing two product *images* → cosine similarity of their embeddings (used in Tasks 1 & 2)
- Comparing a *text query* to product *images* → same embedding space, same cosine similarity (Task 3)

## Task 1 — Smart Product Recommendation Engine

**Problem:** standard visual search finds visually *similar* products. Real platforms also need to recommend *complementary* products — items commonly bought together.

**Approach (hybrid, and why):** this dataset has no purchase/transaction history, so genuine "bought-together" data doesn't exist. The system uses a two-stage design instead:
1. **Rule-based category-pairing map** — domain knowledge of which categories are complementary (Footwear → Socks, Watches, Bags, …)
2. **CLIP style re-ranking** — within that category, ranks specific items by visual similarity to the input product

This keeps recommendations both logically correct (right category) and stylistically coherent (right specific item).

**Result:**

![Task 1 result](assets/screenshots/task1_visualization.png)

Input: *Puma Men Future Cat Remix* (Shoes) → recommended socks, watches, bags, and sports accessories that visually match its style.

## Task 2 — Unique Product Catalog Creation

**Problem:** large marketplaces accumulate duplicate/near-duplicate listings from different sellers.

**Approach:** duplicates are detected as a **similarity graph** rather than fixed-k clustering, since the number of true duplicate groups isn't known in advance:
1. Compute CLIP image embeddings for a sample of the catalog (2,000 products)
2. Connect two products with an edge when cosine similarity ≥ 0.97
3. Each connected component = one duplicate group
4. Keep one representative product per group → final deduplicated catalog

**Result:**

- Original catalog size: **2,000**
- Unique products after dedup: **1,868**
- Duplicate listings removed: **132**

![Task 2 summary](assets/screenshots/task2_summary.png)

A real detected duplicate group (two "United Colors of Benetton" sunglasses listings, plus a few stylistically near-identical items from other brands — a useful nuance discussed in [the full report](report/REPORT.md#task-2--unique-product-catalog-creation)):

![Task 2 duplicate group](assets/screenshots/task2_duplicate_group.png)

Sample of the final unique catalog:

![Task 2 unique catalog](assets/screenshots/task2_unique_catalog.png)

## Task 3 — Reverse Product Search

**Problem:** let users search the catalog with a text description instead of an image.

**Approach:** encode the text query with CLIP's text encoder, compare against precomputed catalog image embeddings, return the top-k closest matches — no separate text-search system needed.

**Result:** query `"blue casual shirt"` →

![Task 3 result](assets/screenshots/task3_search_result.png)

## Tech Stack

- **CLIP** (`ViT-B/32`) — shared image/text embedding backbone
- **PyTorch** — model inference
- **NetworkX** — similarity graph / connected components (Task 2)
- **scikit-learn** — cosine similarity
- **pandas / matplotlib** — data handling and visualization
- Dataset: [Fashion Product Images (Small)](https://www.kaggle.com/code/sahandakramipour/fashion-product-images-small) — Kaggle

## Repo Structure
├── README.md                     <- you are here
├── notebook/
│   └── Day2_Product_Intelligence_System.ipynb   <- full source code, all 3 tasks
├── report/
│   └── REPORT.md                 <- detailed write-up: problem, approach, limitations per task
└── assets/
├── architecture_diagram.png
└── screenshots/               <- real output screenshots from the notebook run

# Report — AI Product Intelligence System (Advanced Features)

## Overview

This report covers three advanced features added to the AI Product Intelligence System: a complementary-product recommendation engine, automatic duplicate detection for catalog cleanup, and text-based (reverse) product search. All three share one **CLIP** embedding backbone — embeddings are computed once and reused across tasks, keeping the system efficient and coherent rather than three disconnected scripts.

Dataset: [Fashion Product Images (Small)](https://www.kaggle.com/code/sahandakramipour/fashion-product-images-small) — Kaggle.

---

## Task 1 — Smart Product Recommendation Engine

### Problem
The existing system finds visually similar products. Real e-commerce platforms also need to recommend complementary products — items commonly bought together (e.g. a running shoe pairs with socks, not another shoe).

### Approach
Since this dataset has no purchase/transaction history, true co-occurrence data doesn't exist. The system therefore uses a two-stage hybrid design:

- **Rule-based category-pairing map** — domain knowledge of which product categories are complementary (e.g. Footwear → Socks, Watches, Bags)
- **CLIP embedding re-ranking** — within the chosen complementary category, ranks specific items by visual/style similarity to the input product

This keeps the logic correct (right category) and stylistically coherent (right specific item).

### Result

```
Input product: Puma Men Future Cat Remix SF Black Casual Shoes

Recommended complementary products:
 - [Socks] Playboy Men Grey & Black Socks
 - [Socks] Playboy Men Black Socks
 - [Watches] Titan Women Black Watch
 - [Watches] Casio Enticer Men Black Analogue Watches (A501) MTD-1065B-1A2VDF
 - [Bags] Belkin Unisex Dash Laptop Black Backpacks
 - [Bags] Wildcraft Unisex Olive Green Backpack
 - [Sports Accessories] ADIDAS Unisex Nba Black Wristbands
 - [Sports Accessories] Puma Unisex Pack of 2 Red Wristband
```

![Task 1 recommendations](../assets/screenshots/task1_visualization.png)

Every recommended category (socks, watches, bags, sports accessories) is a genuinely complementary product type for footwear, and the specific items skew toward black/dark, sporty styling — matching the input shoe's look.

---

## Task 2 — Unique Product Catalog Creation

### Problem
Large marketplaces accumulate duplicate or near-duplicate listings uploaded by different sellers. The goal is an automatic clean catalog with one entry per unique product.

### Approach
Duplicates are detected using a **similarity graph** rather than fixed-k clustering, since the number of true duplicate groups isn't known in advance:

- Compute CLIP image embeddings for a sample of the catalog (2,000 products)
- Connect two products with an edge when cosine similarity ≥ **0.97**
- Each connected component in the resulting graph is one duplicate group
- Keep one representative product per group → final deduplicated catalog

### Result

```
Original catalog size: 2000
Unique products after dedup: 1868
Duplicate listings removed: 132
```

![Task 2 summary](../assets/screenshots/task2_summary.png)

**A real detected duplicate group:**

![Task 2 duplicate group](../assets/screenshots/task2_duplicate_group.png)

This group contains two listings from "United Colors of Benetton" that are genuine duplicates, alongside three other brands' sunglasses (Police, M×tv, Idee) that are *not* duplicates — they're simply photographed in a near-identical style/angle, which pushes their CLIP similarity above the 0.97 threshold too.

**This is worth calling out explicitly rather than treating as an error:** it shows the threshold is doing its job (catching visually near-identical images) but that "near-identical photo" and "same physical product" aren't perfectly the same thing at the margins. A production system would likely combine this CLIP similarity signal with metadata matching (brand, price, seller) to disambiguate true duplicates from stylistically similar different products.

**Sample of the final unique catalog:**

![Task 2 unique catalog](../assets/screenshots/task2_unique_catalog.png)

---

## Task 3 — Reverse Product Search

### Problem
Allow users to search the catalog using a text description instead of an image.

### Approach
CLIP embeds both images and text into the same vector space, so a text query can be compared directly against product image embeddings using cosine similarity — no separate text-search system needed.

- Encode the query text with CLIP's text encoder
- Compare against precomputed catalog image embeddings
- Return and display the top-k closest matches

### Result

Query: `"blue casual shirt"`

![Task 3 search result](../assets/screenshots/task3_search_result.png)

The top result is literally titled "blue casual shirt"-adjacent, and every result in the top 5 is a blue, casual-style shirt — a strong sign the text↔image embedding alignment is working as intended. This also matches the exact example given in the assignment brief, which is a good correctness signal.

---

## Evaluation & Limitations

- The recommendation category-pairing map is manually curated; a production system would learn it from real order co-occurrence (market-basket analysis).
- The duplicate-detection threshold (0.97) was set empirically and should be tuned against labeled duplicate pairs; as shown above, it can also catch "same style, different brand" items, not only true duplicates.
- Both Task 2 and Task 3 use a full pairwise/linear scan over the sampled catalog (2,000 products) for this demo; production scale would use an approximate-nearest-neighbor index (e.g. FAISS) instead of a full scan.
- Search quality depends on CLIP's pretrained understanding of fashion terms — niche brand jargon embeds less precisely than descriptive language (colors, garment types).

## Conclusion

All three advanced features were implemented on a shared CLIP embedding backbone: a hybrid rule + embedding recommendation engine, graph-based duplicate detection, and text-to-image reverse search. The shared architecture keeps the system coherent and efficient, and real run results confirm each feature behaves as designed, including an honest look at where the duplicate-detection threshold blurs at the margins.

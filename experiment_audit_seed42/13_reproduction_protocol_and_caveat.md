# PatchCore and SPADE Reproduction Summary

Protocol:
- Fixed seed42 support-image sets.
- One run per dataset/shot setting.
- Identical support images were used across methods.
- MVTec AD: 15 categories, 1,725 test images.
- VisA: 12 categories, 2,162 test images.
- Shots: 1, 2, and 4 normal reference images per category.

Important caveat:
This is a fixed-seed single-run reproduction and fair comparison,
not an exact claim of reproducing the paper authors' complete protocol.
Differences may be influenced by support-image selection,
implementation details, preprocessing, and software versions.

# Spatial weights summary

- Coordinates are read from GeoPackage geometry in EPSG:32635 (metres).
- KNN is built from Euclidean projected coordinates for k=6, 8, and 10.
- For each k, the directed KNN neighbor links are symmetrized using the union of links before weights are row-standardized.
- Every observation has at least k neighbors before symmetrization; after symmetrization, degrees can exceed k. No islands remain, and every graph component is reported below.
- Row standardization gives every row sum 1. Because symmetrized node degrees can vary, numeric row-standardized weights need not be equal in both directions even though neighbor adjacency is symmetric. This is the conventional “symmetrize, then row-standardize” KNN specification; both properties are documented rather than conflated.
- Distances are computed in the projected CRS; no arbitrary distance cutoff is used.

| k | Directed KNN edges | Symmetrized undirected edges | Neighbours min / mean / max | Islands | Components | Row sums | Symmetric links |
|---:|---:|---:|---|---:|---:|---|---|
| 6 | 1776 | 1093 | 6 / 7.39 / 14 | 0 | 1 (296) | 1.000000–1.000000 | Yes, adjacency |
| 8 | 2368 | 1456 | 8 / 9.84 / 16 | 0 | 1 (296) | 1.000000–1.000000 | Yes, adjacency |
| 10 | 2960 | 1802 | 10 / 12.18 / 21 | 0 | 1 (296) | 1.000000–1.000000 | Yes, adjacency |

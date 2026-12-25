# Feature enrichment with a fixed MovieLens retrieval pipeline

Technical report · media-search-ranking-reliability-framework

The comparison asks whether extra item attributes improve the ordering of an unchanged candidate supply. A higher score from a different retrieval profile cannot answer that question because the relevant items available to the ranker may also have changed.

## Comparable runs

The canonical replay fixes the manifest, query groups and retrieval text. Compare the core ranker with Tag Genome, IMDb and combined feature variants under those constraints. Keep queries from the same group together. The historical compact profile scored higher in a different comparison and is excluded from promotion here.

NDCG@10 discounts a relevant result by its position and normalizes against the ideal top ten. Reciprocal rank concentrates on the first relevant result. Both can improve while some queries lose coverage.

## Frozen comparison

| Measure | Core replay | Combined features |
| --- | ---: | ---: |
| NDCG@10 | 0.312599 | 0.322034 |
| MRR@10 | 0.509456 | 0.546196 |
| Recall efficiency@10 | 0.267388 | 0.265705 |
| Similar-to NDCG | 0.096545 | 0.124186 |
| Personalized NDCG | 0.217080 | 0.216694 |
| Visual-query NDCG | 0.709141 | 0.706743 |
| Calibration error | 0.004906 | 0.005177 |

The absolute NDCG change of 0.009435 corresponds to 3.02% relative to the core replay. Similar-to queries gain 0.027641. Small declines on personalized and visual queries show why the aggregate gain cannot stand in for every intent. Recorded p95 latency fell from 330.87 to 198.04 ms under the measured setup.

## Decision

Check the eligible rows in the ablation CSV against the frozen manifest before ranking variants. The combined feature model won that comparison. The launch decision remained `ITERATE`. Configuration differences preclude an exact replay claim against legacy GPU profiles, and the offline benchmark does not measure user engagement.

## Source record

- [Project documentation at 3b601aae2](https://github.com/ReviveCoding/media-search-ranking-reliability-framework/blob/3b601aae2b0832418b4467eb1eb17a695f28bad2/README.md)
- [docs/FINAL_RESULTS.md](https://github.com/ReviveCoding/media-search-ranking-reliability-framework/blob/3b601aae2b0832418b4467eb1eb17a695f28bad2/docs/FINAL_RESULTS.md)
- [artifacts/frozen_quality_ablation/frozen_ablation_results.csv](https://github.com/ReviveCoding/media-search-ranking-reliability-framework/blob/3b601aae2b0832418b4467eb1eb17a695f28bad2/artifacts/frozen_quality_ablation/frozen_ablation_results.csv)
- [reports/17_evaluation_truth_report.md](https://github.com/ReviveCoding/media-search-ranking-reliability-framework/blob/3b601aae2b0832418b4467eb1eb17a695f28bad2/reports/17_evaluation_truth_report.md)

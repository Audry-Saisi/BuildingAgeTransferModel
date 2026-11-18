# Written justification

Building Age Classification: Madrid → Amsterdam transfer  ·  DSRH 2026 Hackathon  ·  Team: [Audry]

**Model design.** Building age is not visible in a single image, but in how a pixel's spectrum evolves over decades. We cleaned each 30 m pixel's 1984–2025 Landsat record (first cloud-free observation per year, haze removed, gaps interpolated) and summarised it into 178 temporal features: band and index statistics, decade means, trends, year-on-year change, and a change-point fit locating the largest spectral step. Construction after 1984 leaves such a step; older buildings do not, a physical signal we expect in any city. Because blocks are usually built together, each feature is also averaged over the eight neighbouring pixels (spectra only, never labels). A class-balanced XGBoost model trained on Madrid reaches macro-F1 0.695 ± 0.005 (5-fold CV; tutorial baseline 0.618), with errors mostly between adjacent classes.

**Transfer strategy.** Retraining from scratch discards what Madrid has learned, so we use residual boosting: Madrid's class scores are a fixed starting point, and a few shallow, regularised trees learn only Amsterdam's correction from n labelled pixels per class. Model capacity grows with n, preventing overfitting at five labels. Predictions are then smoothed over neighbours within about 60 m. A simulated 8-qubit quantum-kernel SVM matched a classical SVM (0.631 vs 0.643 at 25 labels/class) but not XGBoost.

**Interpretation.** Without Amsterdam labels the Madrid model already scores 0.632, showing the features transfer. With 5, 25, 50, 100 and 200 labels per class, macro-F1 rises to 0.639, 0.673, 0.700, 0.725 and 0.742, roughly linearly in log2(n), beating the baseline at every budget. Against a model trained on Amsterdam labels alone, transfer helps most when labels are scarce (+0.15 at five per class) and converges by 200. Remaining confusion lies between the two pre-1984 classes, which leave no construction signal. Unseen districts may score slightly lower than random cross-validation suggests.

*Word count: 292 (limit 300)*

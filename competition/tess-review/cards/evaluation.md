---
tags: [astronomy, tess, evaluation]
---
# TESS reviewer held-out evaluation

This frozen panel comprises 32 matched pairs of stars, one catalogued planet and one eclipsing binary per pair. Each anonymized PNG shows two TESS visits. Use the exact prompt in prompt.txt. The manifest binds image hashes and labels. Keep labels outside model inference. Compute ROC AUC over all 32 by 32 pairwise comparisons and give tied scores half credit. Seeds 43, 44 and 45 score the same adapter and the same panel. This sample measures ranking at a supplied orbit. It does not measure sky-wide discovery rates.

---
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags: [astronomy, tess, lora, halo]
---
# TESS transit reviewer

A Halo rank-16 LoRA adapter for Qwen3.5-4B trained to distinguish transiting planets from eclipsing binaries in two-visit TESS charts. Fit on 408 views of 102 stars for 102 optimizer steps, with 34 separate monitoring stars. Fit seed 42. Base revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Adapter SHA-256 `8d8119ab997345a0ddf927e0fe9db6d810b19bbdb1e2b8879a88d6d0befebf04`.

On 64 independent stars, mean ranking ROC AUC rose from 0.6440 to 0.9329 over three inference seeds. The numerical reviewer scored 0.9863. Use as an advisory classifier for candidates with an existing period. It can reject real planets. Discovery performance on previously unknown planets is unestablished. Use the supplied chart renderer, evaluation prompt and scoring command in the competition entry.

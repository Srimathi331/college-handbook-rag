# Experiment log

| Run | Change | Chunks | Model | Retrieval | Answer | Time | Notes |
|---|---|---|---|---|---|---|---|
| 1 | Baseline (re-scored with fixed metric) | 800/150 | qwen2.5:1.5b | 100% | 70% | 403s | Wrong numbers (Q1, Q3, Q8); list cut off (Q12, Q16) |
| 2 | Bigger chunks | 1200/200 | qwen2.5:1.5b | 100% | 70% | 593s | Fixed Q1, Q8; broke Q4, Q11; Q12, Q16 still fail; repetition loop on Q10 |
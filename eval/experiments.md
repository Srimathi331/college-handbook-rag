# Experiment log

Every change was tested on the same 20 tuning questions (`eval/questions.json`).
Some runs were also checked on a held-out set of unseen questions (`eval/heldout.json`) to avoid overfitting.

## Tuning set (20 questions)

| Run | Change | Chunks | Model | Retrieval | Answer | Time | Notes |
|---|---|---|---|---|---|---|---|
| 1 | Baseline (re-scored with fixed metric) | 800/150 | qwen2.5:1.5b | 100% | 70% | 403s | Wrong numbers (Q1, Q3, Q8); list cut off (Q12, Q16) |
| 2 | Bigger chunks | 1200/200 | qwen2.5:1.5b | 100% | 70% | 593s | Fixed Q1, Q8; broke Q4, Q11; Q12, Q16 still fail; repetition loop on Q10 |
| 3 | Bigger model | 800/150 | llama3.2:3b | 100% | 75% (80% strict; Q9 false pass) | 1009s | Fixed Q12 (full list), Q4, Q11. Still fails Q1, Q3 (reasoning), Q15, Q16 (retrieval). 2.5x slower |
| 4 | + Stemming (NLTK Porter) | 800/150 | llama3.2:3b | 100% | 75% (80% strict) | 725s | Better keyword matching; "punishments" briefly matched the wrong clause |
| 5 | + Query rewriting (qwen2.5:1.5b) | 800/150 | llama3.2:3b | 100% | 80% reviewed (85% strict) | 834s | Fixed Q15. No regressions |
| 6 | + Cross-encoder reranker + relevance gate (cut-off -2.0) | 800/150 | llama3.2:3b | 100% | 85% | 749s | Final local configuration. Fixed the "punishments" regression |
| 7 | Extra prompt rules (REVERTED) | 800/150 | llama3.2:3b | 100% | 75% | - | Worse on the tuning set; prompt rules did not help a 3B model, so Run 6 prompt was restored |

## Held-out set (unseen questions)

| Config | Questions | Answer (strict) | Notes |
|---|---|---|---|
| Run 4 (stemmed hybrid) | 10 | 80% | Q3 used the wrong clause (Distinction vs First Class); Q10 correct refusal in different wording |
| Run 5 (+ rewriting) | 10 | 80% | Q10 hallucinated instead of refusing |
| Run 6 (+ reranker + gate) | 13 | 85% (11/13) | 3 new questions added to the set |
| Run 7 (prompt rules, reverted) | 13 | 92% (12/13) | Combined with tuning set: 27/33 vs 28/33 for Run 6, so no net gain |

## Findings

### Question wording sensitivity
- "Who is a fresher according to the UGC regulations?" -> definition page NOT retrieved (wrong answer)
- "What does fresher mean in the UGC regulations?" -> page 4 retrieved, correct answer
- Cause: "fresher" appears on almost every page, so BM25 cannot single out the definition; "mean" stems to match "means" in the definition clause.
- Fix tried: query rewriting (Run 5), then reranking (Run 6).

### Remaining failures (model reasoning, not retrieval)
- Minimum attendance: answers 65% instead of 75% (confuses the rule with the medical exception)
- Maximum semesters: answers 8 instead of 14 (normal duration vs maximum)
- First Class CGPA: says 8.50 instead of 6.50
- Principal's name: gives a definition instead of "I don't know"
- Conclusion: a 3B model on a CPU-only laptop (7 GB RAM) has reached its limit. Next experiment: a hosted model (Groq) for comparison.

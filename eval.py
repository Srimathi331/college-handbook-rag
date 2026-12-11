import json
import re
import time

from query import hybrid_search, llm, PROMPT

with open("eval/questions.json", encoding="utf-8") as f:
    questions = json.load(f)

retrieval_ok = 0
answer_ok = 0
results = []
start_all = time.time()

for i, item in enumerate(questions, 1):
    q = item["question"]
    t0 = time.time()

    # 1. Retrieve
    hits = hybrid_search(q)
    context = "\n\n".join(
        f"[{m['source']} | page {m['page'] + 1}]\n{t}" for t, m in hits
    )

    # 2. Answer
    answer = llm.invoke(PROMPT.format(context=context, question=q)).content
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    answer_norm = answer.lower().replace("\u2019", "'")  # curly apostrophe -> straight

    # 3. Check retrieval: was the correct PDF retrieved?
    sources = sorted({m["source"] for _, m in hits})
    if item["expected_source"] is None:
        ret_pass = True
    else:
        ret_pass = item["expected_source"] in sources

    # 4. Check answer: are all keywords present?
    # "24|twenty four" means either form is accepted
    ans_pass = all(
        any(alt.strip().lower() in answer_norm for alt in k.split("|"))
        for k in item["keywords"]
    )

    retrieval_ok += ret_pass
    answer_ok += ans_pass
    results.append({
        "question": q,
        "expected_source": item["expected_source"],
        "keywords": item["keywords"],
        "answer": answer,
        "retrieved_sources": sources,
        "retrieval_pass": ret_pass,
        "answer_pass": ans_pass,
    })

    print(f"{i:2}. [{'OK  ' if ret_pass else 'MISS'} retrieval | "
          f"{'OK  ' if ans_pass else 'FAIL'} answer] ({time.time() - t0:.0f}s) {q}")

n = len(questions)
print("\n" + "=" * 60)
print(f"Retrieval accuracy: {retrieval_ok}/{n} = {retrieval_ok / n:.0%}")
print(f"Answer accuracy:    {answer_ok}/{n} = {answer_ok / n:.0%}")
print(f"Total time: {time.time() - start_all:.0f}s")
print("=" * 60)

with open("eval/results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("Full answers saved to eval/results.json")
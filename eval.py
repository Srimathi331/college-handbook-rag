# eval.py - Step 3 of the project: test the assistant on a list of questions and compute accuracy.
# Run on the tuning set:    python eval.py
# Run on the held-out set:  python eval.py eval/heldout.json

import json  # read and write JSON files
import re  # used to clean the answer text
import time  # measure how long each question takes
import sys  # lets us read the file name typed after "python eval.py"

from query import hybrid_search, llm, PROMPT  # reuse the same search, model and prompt as the real app

QUESTIONS_FILE = sys.argv[1] if len(sys.argv) > 1 else "eval/questions.json"  # file given by the user, or the default
RESULTS_FILE = QUESTIONS_FILE.replace(".json", "_results.json")  # where the full answers will be saved

with open(QUESTIONS_FILE, encoding="utf-8") as f:  # open the questions file
    questions = json.load(f)  # load the list of questions
print(f"Evaluating {len(questions)} questions from {QUESTIONS_FILE}\n")  # tell the user what we are testing

retrieval_ok = 0  # counts questions where the right PDF was found
answer_ok = 0  # counts questions where the answer had the right keywords
results = []  # full details of every question
start_all = time.time()  # start the total timer

for i, item in enumerate(questions, 1):  # go through each question (numbered from 1)
    q = item["question"]  # the question text
    t0 = time.time()  # start the timer for this question

    # 1. Retrieve
    hits = hybrid_search(q)  # find the best chunks
    context = "\n\n".join(  # join chunks into one text block
        f"[{m['source']} | page {m['page'] + 1}]\n{t}" for t, m in hits  # label each chunk with file and page
    ) or "(no relevant passages found)"  # message used when nothing relevant was found

    # 2. Answer
    answer = llm.invoke(PROMPT.format(context=context, question=q)).content  # ask the LLM
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()  # remove hidden thinking text
    answer_norm = answer.lower().replace("’", "'")  # lowercase and fix curly apostrophe -> straight

    # 3. Check retrieval: was the correct PDF retrieved?
    sources = sorted({m["source"] for _, m in hits})  # unique list of PDFs that were retrieved
    if item["expected_source"] is None:  # for questions that should NOT be answerable
        ret_pass = True  # nothing to check
    else:  # normal question
        ret_pass = item["expected_source"] in sources  # was the right PDF in the results?

    # 4. Check answer: are all keywords present?
    # "24|twenty four" means either form is accepted
    ans_pass = all(  # every keyword group must be found
        any(alt.strip().lower() in answer_norm for alt in k.split("|"))  # any one alternative is enough
        for k in item["keywords"]  # go through each keyword group
    )

    retrieval_ok += ret_pass  # add 1 if retrieval passed
    answer_ok += ans_pass  # add 1 if the answer passed
    results.append({  # save everything about this question
        "question": q,  # the question
        "expected_source": item["expected_source"],  # the PDF we expected
        "keywords": item["keywords"],  # the keywords we expected
        "answer": answer,  # the answer the model gave
        "retrieved_sources": sources,  # the PDFs actually retrieved
        "retrieval_pass": ret_pass,  # did retrieval pass?
        "answer_pass": ans_pass,  # did the answer pass?
    })

    print(f"{i:2}. [{'OK  ' if ret_pass else 'MISS'} retrieval | "  # print one line per question
          f"{'OK  ' if ans_pass else 'FAIL'} answer] ({time.time() - t0:.0f}s) {q}")

n = len(questions)  # total number of questions
print("\n" + "=" * 60)  # divider line
print(f"Retrieval accuracy: {retrieval_ok}/{n} = {retrieval_ok / n:.0%}")  # retrieval score
print(f"Answer accuracy:    {answer_ok}/{n} = {answer_ok / n:.0%}")  # answer score
print(f"Total time: {time.time() - start_all:.0f}s")  # total time taken
print("=" * 60)  # divider line

with open(RESULTS_FILE, "w", encoding="utf-8") as f:  # open the results file for writing
    json.dump(results, f, indent=2, ensure_ascii=False)  # save all answers in it
print(f"Full answers saved to {RESULTS_FILE}")  # tell the user where it is

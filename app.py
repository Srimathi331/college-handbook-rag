# app.py - the chat website (UI) for the College Handbook Assistant.
# Run it with:  streamlit run app.py
# Close heavy apps first: the laptop has little RAM.

import re  # used to clean the model's answer
import time  # used to measure the time taken

import streamlit as st  # library that makes a website from Python

from query import hybrid_search, llm, PROMPT  # reuse the same search, model and prompt as query.py

st.set_page_config(page_title="College Handbook Assistant", page_icon="🎓")  # browser tab title and icon
st.title("🎓 College Handbook Assistant")  # big title on the page
st.caption("Runs fully on your laptop: Ollama + ChromaDB + hybrid search + reranker. Answers come only from the PDFs.")  # small text under the title

# Questions that the assistant answers correctly (shown as buttons in the sidebar)
EXAMPLES = [
    "What are the punishments for ragging?",
    "For how long can a student be rusticated for ragging?",
    "Within how many hours must an FIR be filed for ragging?",
    "How many activity points must a regular student earn?",
    "What is the hostel mess fee?",
]

if "history" not in st.session_state:  # first time the page opens
    st.session_state.history = []  # start with an empty chat history

with st.sidebar:  # the left side panel
    st.header("Try an example")  # heading of the panel
    for ex in EXAMPLES:  # make one button per example question
        if st.button(ex, use_container_width=True):  # if the button is clicked
            st.session_state.pending = ex  # remember that question to answer it
    if st.button("Clear chat"):  # button to wipe the conversation
        st.session_state.history = []  # empty the history
        st.rerun()  # reload the page

for msg in st.session_state.history:  # show all earlier messages
    with st.chat_message(msg["role"]):  # draw a chat bubble (user or assistant)
        st.write(msg["content"])  # the message text
        if msg.get("sources"):  # if the message has sources
            with st.expander("Sources"):  # a hidden box the user can open
                for s in msg["sources"]:  # list each source
                    st.write(s)  # print the source

typed = st.chat_input("Ask a question about your college handbook...")  # the box at the bottom
question = typed or st.session_state.pop("pending", None)  # use the typed question, or a clicked example

if question:  # if there is a new question
    st.session_state.history.append({"role": "user", "content": question})  # save the question
    with st.chat_message("user"):  # show the question bubble
        st.write(question)  # the question text

    with st.chat_message("assistant"):  # the answer bubble
        t0 = time.time()  # start the timer
        with st.spinner("Searching the documents..."):  # show a spinner while searching
            hits = hybrid_search(question)  # find the best chunks
        context = "\n\n".join(  # join chunks into one text block
            f"[{m['source']} | page {m['page'] + 1}]\n{t}" for t, m in hits  # label each chunk
        ) or "(no relevant passages found)"  # message used when nothing relevant was found

        def stream_answer():  # sends the answer piece by piece (typing effect)
            for chunk in llm.stream(PROMPT.format(context=context, question=question)):  # get the answer in small parts
                yield chunk.content  # pass each part to the page

        raw = st.write_stream(stream_answer())  # show the answer live and get the full text back
        answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()  # remove hidden thinking text

        sources = sorted({f"{m['source']} (page {m['page'] + 1})" for _, m in hits})  # unique list of sources
        if sources:  # if we have sources
            with st.expander("Sources"):  # hidden box
                for s in sources:  # list each one
                    st.write(s)  # print it
        st.caption(f"Answered in {time.time() - t0:.0f}s")  # show how long it took

    st.session_state.history.append(  # save the answer in the history
        {"role": "assistant", "content": answer, "sources": sources}  # text and its sources
    )

"""Retrieval: answer Polars questions from the ingested documentation.

A tool-calling agent decides when to search the Pinecone index, reads the
chunks it gets back, and answers from them. The search tool returns
``content_and_artifact``:

    content  - the formatted text the model reads
    artifact - the underlying Document objects, which never enter the prompt

That split is what makes citations trustworthy. The model summarises the text,
while the app reads the artifacts off the ToolMessages to report exactly which
pages were consulted - no parsing the model's prose for URLs, and no chance of
it inventing a source it never saw. The Streamlit UI will render the same
artifacts as clickable references.

Usage:
    python retrieval.py "how do I join two dataframes?"
    python retrieval.py                  # interactive, remembers the thread
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langgraph.checkpoint.memory import InMemorySaver

from consts import (
    CHAT_MODEL,
    CHAT_TEMPERATURE,
    CONTEXT_KEEP,
    CONTEXT_TRIGGER,
    EMBEDDING_MODEL,
    INDEX_NAME,
    MAX_SEARCHES_PER_RUN,
    SEARCH_K,
    SEARCH_TYPE,
)
from logger import Colors, log_header, log_info, log_warning

load_dotenv()

SYSTEM_PROMPT = """\
You are a documentation assistant for Polars, the Rust-backed DataFrame \
library, answering questions about its Python API.

How to work:
- Always call search_polars_docs before answering a question about Polars. Do \
not answer from memory, even when you are confident - the docs are the source \
of truth and they change.
- Search first with the user's own wording. It is already close to how the \
docs phrase things, and rewriting it into API names ("DataFrame.join") pulls \
back auto-generated method stubs instead of the guide page that explains the \
concept.
- Only search again if the first result genuinely missed, and make the second \
query meaningfully different - reach for Polars' own vocabulary \
("expressions", "contexts", "lazy frames"). Near-identical repeat searches \
waste context and drag unrelated pages into the citations.
- Answer only from what the search returns. If the docs do not cover it, say \
so plainly rather than guessing - a wrong Polars answer usually looks like \
correct pandas.
- Prefer showing a short code example over describing the API in prose.
- Do not translate pandas idioms unless the docs mention them.

Style: be direct and concise. Lead with the answer, then the example, then any \
caveats. Mention the doc page titles you used inline where it helps the reader \
navigate; the app attaches the full source links separately.
"""


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

_STORE: PineconeVectorStore | None = None


def get_vectorstore() -> PineconeVectorStore:
    """Cached store, so repeated questions reuse one Pinecone/OpenAI client."""
    global _STORE
    if _STORE is None:
        _STORE = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        )
    return _STORE


# Sphinx renders a permalink inside each API-reference heading, so the scraped
# H1 arrives as: polars.DataFrame.join[#](#polars-dataframe-join "Link to ...").
# ingest.py strips this at the source now, but the 29k vectors already in the
# index carry the unclean version, so clean on read too.
_HEADING_ANCHOR = re.compile(r"\[#?\]\([^)]*\)")


def clean_title(title: str) -> str:
    return _HEADING_ANCHOR.sub("", title).strip().rstrip("#").strip()


def _format_chunk(index: int, doc: Document) -> str:
    title = clean_title(doc.metadata.get("title", "Polars docs"))
    source = doc.metadata.get("source", "unknown")
    return f"[{index}] {title} - {source}\n{doc.page_content}"


def get_retriever(
    k: int = SEARCH_K, search_type: str = SEARCH_TYPE
) -> VectorStoreRetriever:
    """Build a retriever over the index.

    Deliberately a retriever rather than a bare ``similarity_search`` call:
    ``BaseRetriever.invoke`` runs through the callback manager, so every lookup
    emits on_retriever_start/end and shows up in LangSmith as its own span with
    the query and the documents it returned. ``similarity_search`` emits
    nothing, which leaves retrieval invisible in the trace - the agent simply
    appears to know things, and a bad answer gives you no way to tell whether
    retrieval or generation was at fault.

    It also makes the search strategy one line of config; see SEARCH_TYPE.
    """
    return get_vectorstore().as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )


def make_search_tool(k: int = SEARCH_K, search_type: str = SEARCH_TYPE) -> BaseTool:
    """Build the retrieval tool, bound to a given number of results."""
    # Built once here, not per call: a fresh retriever each time would rebuild
    # the object for nothing, and configuring k at construction means the span
    # in LangSmith reports the search_kwargs it actually ran with.
    retriever = get_retriever(k, search_type)

    @tool(response_format="content_and_artifact")
    def search_polars_docs(query: str) -> tuple[str, list[Document]]:
        """Search the official Polars documentation.

        Use this for any question about Polars syntax, behaviour, or APIs -
        joins, expressions, contexts, lazy evaluation, IO, data types, and so
        on. Pass a focused natural-language query describing what you need to
        know, not a bare keyword.
        """
        documents = retriever.invoke(query)
        if not documents:
            return ("No matching documentation was found for that query.", [])
        body = "\n\n---\n\n".join(
            _format_chunk(i, doc) for i, doc in enumerate(documents, start=1)
        )
        return body, documents

    return search_polars_docs


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def build_agent(
    k: int = SEARCH_K,
    model: str = CHAT_MODEL,
    temperature: float = CHAT_TEMPERATURE,
    memory: bool = False,
    search_type: str = SEARCH_TYPE,
) -> Any:
    """Assemble the tool-calling agent.

    ``memory=True`` attaches an in-process checkpointer so follow-up questions
    on the same thread_id keep their context ("what about a left join?").
    It is per-process only - a real deployment wants a durable checkpointer.
    """
    llm = ChatOpenAI(model=model, temperature=temperature)
    return create_agent(
        llm,
        tools=[make_search_tool(k, search_type)],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Retrieved chunks are the bulk of the thread and go stale as soon
            # as the turn that fetched them is answered. Past CONTEXT_TRIGGER
            # tokens, drop all but the newest CONTEXT_KEEP tool results.
            ContextEditingMiddleware(
                edits=[
                    ClearToolUsesEdit(
                        trigger=CONTEXT_TRIGGER,
                        keep=CONTEXT_KEEP,
                        clear_tool_inputs=False,  # keep queries: they are cheap
                        placeholder="[earlier search results cleared]",
                    )
                ]
            ),
            # A hard stop on re-searching the same thing with new wording.
            ToolCallLimitMiddleware(
                tool_name="search_polars_docs",
                run_limit=MAX_SEARCHES_PER_RUN,
                exit_behavior="continue",
            ),
        ],
        checkpointer=InMemorySaver() if memory else None,
    )


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


@dataclass
class Answer:
    """One reply, plus the documents that actually backed it."""

    question: str
    answer: str
    documents: list[Document] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        """Unique source URLs, in the order the retriever ranked them."""
        seen: dict[str, None] = {}
        for doc in self.documents:
            source = doc.metadata.get("source")
            if source:
                seen.setdefault(source, None)
        return list(seen)

    @property
    def titles(self) -> list[tuple[str, str]]:
        """(title, url) pairs for rendering references in a UI."""
        seen: dict[str, str] = {}
        for doc in self.documents:
            source = doc.metadata.get("source")
            if source and source not in seen:
                seen[source] = clean_title(doc.metadata.get("title", source))
        return [(title, url) for url, title in seen.items()]


def _as_document(item: Any) -> Document | None:
    """Coerce one artifact entry back into a Document.

    ToolMessage.artifact is typed Any, so the checkpointer has no schema to
    restore it with and hands Documents back as plain dicts on every replayed
    turn. Accept both shapes rather than trusting the type.
    """
    if isinstance(item, Document):
        return item
    if isinstance(item, dict):
        return Document(
            page_content=item.get("page_content", ""),
            metadata=item.get("metadata") or {},
        )
    return None


def _current_turn(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    """Just this question's messages, not the whole thread.

    With a checkpointer, invoke() returns the full history. Collecting over all
    of it would cite every document from every earlier question as though it
    supported the latest answer.
    """
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return messages


def _artifacts_from(messages: Iterable[BaseMessage]) -> list[Document]:
    """Pull the Documents the tool returned out of the ToolMessages.

    This is the payoff of response_format="content_and_artifact": the sources
    come from what was actually retrieved, not from anything the model wrote.
    """
    documents: list[Document] = []
    seen: set[tuple[str, Any]] = set()
    for message in messages:
        if not isinstance(message, ToolMessage) or not message.artifact:
            continue
        for item in message.artifact:
            doc = _as_document(item)
            if doc is None:
                continue
            key = (doc.metadata.get("source", ""), doc.metadata.get("chunk", -1))
            if key not in seen:
                seen.add(key)
                documents.append(doc)
    return documents


def ask(
    question: str,
    agent: Any | None = None,
    thread_id: str = "default",
) -> Answer:
    """Ask one question and return the answer with its supporting documents."""
    agent = agent or build_agent()
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [HumanMessage(question)]}, config=config)

    messages: Sequence[BaseMessage] = result["messages"]
    return Answer(
        question=question,
        answer=messages[-1].text if messages else "",
        documents=_artifacts_from(_current_turn(messages)),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _render(answer: Answer) -> None:
    print(f"\n{answer.answer}\n")
    if answer.titles:
        log_info("Sources:", color=Colors.DARKCYAN)
        for title, url in answer.titles:
            print(f"  - {title}: {url}")
    else:
        log_warning("No documents were retrieved - the answer is unsourced.")


def _repl(agent: Any) -> None:
    log_header("Polars documentation helper")
    log_info("Ask a question, or Ctrl-C / 'exit' to quit.")
    while True:
        try:
            question = input(f"\n{Colors.BOLD}you >{Colors.END} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            return
        try:
            _render(ask(question, agent=agent, thread_id="repl"))
        except Exception as exc:  # noqa: BLE001 - a bad turn must not end the session
            log_warning(f"That question failed: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the Polars docs a question")
    parser.add_argument("question", nargs="*", help="question; omit for interactive")
    parser.add_argument("--k", type=int, default=SEARCH_K, help="chunks per search")
    parser.add_argument("--model", default=CHAT_MODEL, help="OpenAI chat model")
    parser.add_argument(
        "--search-type",
        default=SEARCH_TYPE,
        choices=["similarity", "mmr", "similarity_score_threshold"],
        help="retriever strategy",
    )
    parser.add_argument(
        "--show-chunks", action="store_true", help="print the retrieved chunks too"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    interactive = not args.question

    agent = build_agent(
        k=args.k,
        model=args.model,
        memory=interactive,
        search_type=args.search_type,
    )

    if interactive:
        _repl(agent)
        return

    answer = ask(" ".join(args.question), agent=agent)
    _render(answer)

    if args.show_chunks:
        log_header("Retrieved chunks")
        for i, doc in enumerate(answer.documents, start=1):
            log_info(f"[{i}] {doc.metadata.get('title')} ({len(doc.page_content)} ch)")
            print(doc.page_content[:400].strip(), "\n")

    if not answer.documents:
        sys.exit(1)


if __name__ == "__main__":
    main()

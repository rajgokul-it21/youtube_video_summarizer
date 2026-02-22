import os
from typing import TypedDict
from urllib.parse import parse_qs, urlparse

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from youtube_transcript_api import YouTubeTranscriptApi

load_dotenv()


# ── LangGraph State ─────────────────────────────────────────────────────────


class SummarizerState(TypedDict):
    youtube_url: str
    transcript: str
    language_code: str
    chunks: list[str]
    summary: str


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_deployment=os.getenv("LLM_DEPLOYMENT"),
        azure_endpoint=os.getenv("LLM_ENDPOINT"),
        api_key=os.getenv("LLM_SUBSCRIPTION_KEY"),
        api_version=os.getenv("LLM_API_VERSION"),
        model=os.getenv("LLM_MODEL_NAME"),
    )


def _extract_video_id(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname in ("www.youtube.com", "youtube.com", "m.youtube.com"):
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v")
            if vid:
                return vid[0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/shorts/")[1].split("/")[0]
    if parsed.hostname == "youtu.be":
        return parsed.path.lstrip("/").split("/")[0]
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]
    raise ValueError(f"Could not extract video ID from: {url}")


# ── LangGraph Nodes ─────────────────────────────────────────────────────────


def fetch_transcript(state: SummarizerState) -> dict:
    """Node 1: Fetch the YouTube transcript and detect the language."""
    video_id = _extract_video_id(state["youtube_url"])
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.list(video_id)

    selected = None
    for t in transcript_list:
        if not t.is_generated:
            selected = t
            break

    if selected is None:
        for t in transcript_list:
            if t.is_generated:
                selected = t
                break

    if selected is None:
        raise RuntimeError("No suitable transcript found for this video.")

    language_code = selected.language_code
    fetched = selected.fetch()
    full_text = " ".join(snippet.text for snippet in fetched)
    return {"transcript": full_text, "language_code": language_code}


def chunk_text(state: SummarizerState) -> dict:
    """Node 2: Split the transcript into manageable chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
    chunks = splitter.split_text(state["transcript"])
    return {"chunks": chunks}


def summarize(state: SummarizerState) -> dict:
    """Node 3: Summarize the chunked text via Azure OpenAI."""
    llm = _get_llm()
    text_to_summarize = " ".join(state["chunks"][:4])
    lang = state["language_code"]

    messages = [
        SystemMessage(
            content="I want you to act as a Life Coach that can create good summaries!"
        ),
        HumanMessage(
            content=(
                f"Summarize the following text in {lang}.\n"
                f"Text: {text_to_summarize}\n\n"
                f"Add a title to the summary in {lang}. "
                f"Include an INTRODUCTION, BULLET POINTS if possible, "
                f"and a CONCLUSION in {lang}."
            )
        ),
    ]

    response = llm.invoke(messages)
    return {"summary": response.content}


# ── Build the LangGraph Pipeline ────────────────────────────────────────────


def build_summarizer_graph():
    builder = StateGraph(SummarizerState)

    builder.add_node("fetch_transcript", fetch_transcript)
    builder.add_node("chunk_text", chunk_text)
    builder.add_node("summarize", summarize)

    builder.add_edge(START, "fetch_transcript")
    builder.add_edge("fetch_transcript", "chunk_text")
    builder.add_edge("chunk_text", "summarize")
    builder.add_edge("summarize", END)

    return builder.compile()


# ── Streamlit UI ─────────────────────────────────────────────────────────────


def main():
    st.set_page_config(page_title="YouTube Video Summarizer", page_icon="▶️")
    st.title("YouTube Video Summarizer")
    st.caption("Powered by LangGraph & Azure OpenAI")

    link = st.text_input(
        "Enter the link of the YouTube video you want to summarize:"
    )

    if st.button("Start"):
        if not link.strip():
            st.warning("Please enter a valid YouTube link.")
            return

        try:
            progress = st.progress(0)
            status_text = st.empty()

            status_text.text("Building LangGraph pipeline…")
            progress.progress(10)
            graph = build_summarizer_graph()

            status_text.text(
                "Running pipeline  (fetching transcript → chunking → summarizing)…"
            )
            progress.progress(25)

            result = graph.invoke({"youtube_url": link.strip()})

            progress.progress(100)
            status_text.text("Summary:")
            st.markdown(result["summary"])

        except Exception as e:
            st.error(f"Error: {e}")


if __name__ == "__main__":
    main()

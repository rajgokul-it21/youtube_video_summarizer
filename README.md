# YouTube Video Summarizer

A Python application that summarizes YouTube videos using **LangGraph** and **Azure OpenAI**. It fetches the transcript provided by YouTube, chunks it with LangChain text splitters, and generates a structured summary via a LangGraph state-graph pipeline — all in the detected language of the video.

## Architecture

The app runs a 3-node **LangGraph `StateGraph`** pipeline:

```
START → fetch_transcript → chunk_text → summarize → END
```

| Node | Description |
|---|---|
| `fetch_transcript` | Extracts the video ID, fetches the transcript via `youtube-transcript-api`, and detects the language |
| `chunk_text` | Splits the transcript into 2000-character chunks using `RecursiveCharacterTextSplitter` |
| `summarize` | Sends the first 4 chunks to Azure OpenAI and returns a structured summary |

## Features

- Fetches transcripts directly from YouTube (no API key needed for transcripts)
- Supports manual and auto-generated captions
- Chunks long transcripts with LangChain text splitters
- Summarizes using Azure OpenAI (GPT-4o-mini or any deployed model)
- Outputs summary with title, introduction, bullet points, and conclusion
- Handles multiple YouTube URL formats (`youtube.com/watch`, `youtu.be`, `/shorts/`)
- Built with Streamlit for an easy-to-use web interface

## Prerequisites

- Python 3.10 or above
- An Azure OpenAI resource with a chat model deployed

## Installation

1. Clone this repository:

```bash
git clone https://github.com/rajgokul-it21/youtube_video_summarizer.git
cd youtube_video_summarizer
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Azure OpenAI credentials:

```env
LLM_DEPLOYMENT=your-chat-deployment
LLM_MODEL_NAME=gpt-4o-mini
LLM_ENDPOINT=https://<your-chat-resource>.openai.azure.com/
LLM_SUBSCRIPTION_KEY=<your-chat-key>
LLM_API_VERSION=2023-05-15
```

## Usage

1. Run the app:

```bash
streamlit run app.py
```

2. Open the URL shown in the terminal (usually `http://localhost:8501`).

3. Paste a YouTube video link and click **Start**.

4. The pipeline will fetch the transcript, chunk it, summarize it via Azure OpenAI, and display the result.

## Tech Stack

| Library | Purpose |
|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Orchestrates the multi-step pipeline as a state graph |
| [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/azure_chat_openai/) | Azure OpenAI chat model integration |
| [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/) | Splits transcripts into chunks |
| [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) | Fetches YouTube transcripts without an API key |
| [Streamlit](https://streamlit.io/) | Web UI |

## Disclaimer

This application relies on Azure OpenAI models and YouTube's transcript availability. Generated summaries may not always be perfect and may require manual review for accuracy.

## License

Distributed under the MIT License. See `LICENSE` for more information.

# RAG Chatbot — Document Q&A

A lightweight Streamlit application for asking questions about a PDF, TXT or Markdown document. It extracts text locally, builds an in-memory lexical retrieval index, selects relevant excerpts and sends those excerpts with the conversation to the Anthropic Messages API.

## Features

- PDF, TXT and Markdown upload
- Local text extraction and chunking
- Lightweight TF-IDF-style lexical retrieval (no vector database required)
- Anthropic-powered answers grounded in retrieved excerpts
- Source excerpt display and short conversation history
- Configurable Anthropic model
- Upload limits: 10 MB, 200 PDF pages and 2 million extracted characters

## Requirements

- Python 3.10 or newer
- An Anthropic API key for generated answers
- Internet access for Anthropic API calls

## Run on Windows

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set your own key and model:

```dotenv
ANTHROPIC_API_KEY=your_anthropic_api_key
ANTHROPIC_MODEL=claude-sonnet-5
```

Then start the app:

```powershell
streamlit run rag.py
```

For Linux/macOS, activate the environment with `source .venv/bin/activate` and use the same install and run commands.

## Streamlit Community Cloud

Deploy this repository and add `ANTHROPIC_API_KEY` and optionally `ANTHROPIC_MODEL` in the app's Secrets settings. Do not commit API keys or `.streamlit/secrets.toml`.

## Data handling and limitations

- Uploaded files are processed in the running app process; the application does not provide persistent document storage or a vector database.
- Retrieved excerpts and chat messages are sent to Anthropic to generate answers. Review the provider's data policies before uploading confidential documents.
- Retrieval is lexical and may miss relevant passages that use different terminology. Answers can be incomplete or incorrect; verify important information against the source document.
- Document excerpts are treated as untrusted input, but prompt-injection resistance is not a guarantee.
- The app is a single-user prototype, not a multi-tenant service. Do not expose it publicly without authentication, request controls and deployment hardening.
- PDF extraction depends on extractable text; scanned image-only PDFs require OCR, which is not included.
- The upload limits reduce accidental resource exhaustion but are not a substitute for process-level memory/CPU limits.

## Security

Keep `.env`, Streamlit secrets and API keys out of Git. If a credential was ever committed, rotate it; deleting the file from the latest commit does not remove it from earlier Git history.

## License

Check the repository's license file before redistributing or selling modified copies.

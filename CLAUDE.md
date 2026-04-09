# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Run the Gradio web UI:**

```bash
python app.py
```

**Bulk ingest from local asset folders:**

```bash
python ingest.py
```

**Query from the command line:**

```bash
python query.py "your question here"
```

**Chunk a video file:**

```bash
python video_chunker.py path/to/video.mp4
```

**Apply the database schema** (run against Supabase SQL editor or `psql`):

```bash
# Use migration.sql or supabase/migrations/20250101000000_init.sql (identical)
```

## Architecture

This is a **multimodal RAG (Retrieval-Augmented Generation)** system using Gemini Embedding 2 for embeddings and Supabase with pgvector for vector storage.

### Data flow

**Ingest path:**

1. Files (`.md`/`.txt`, `.pdf`, `.png`/`.jpg`, `.mp4`) are processed by `ingest.py`
2. For PDF: text is extracted via `extract_pdf_text()`, then split into ~2000-char overlapping chunks via `chunk_text()`
3. For images/video: `describe_content()` calls Gemini LLM to generate a text description stored in the `content` column
4. Embeddings are generated via Gemini Embedding 2 (`gemini-embedding-2-preview`, 1536 dims) — natively multimodal (text, image, video bytes all supported)
5. Records are inserted into the Supabase `documents` table with `source_type` (`text`/`image`/`video`), `source_file`, optional `chunk_index`, and JSONB `metadata`

**Query path:**

1. Question is embedded with `task_type="RETRIEVAL_QUERY"`
2. Supabase RPC `match_documents` does cosine similarity search (HNSW index), with optional `filter_source_type`
3. Top-k matches are assembled into a context string and passed to the Gemini LLM (`gemini-3.1-flash-lite-preview`) for answer generation

**Text chunking (PDF):** Documents are split into ~2000-char chunks with 200-char overlap on paragraph boundaries. Requires `pymupdf` (`pip install pymupdf`).

**Video chunking:** Videos are split into 97-second segments with 15-second overlap (Gemini Embedding 2 has a 128s max per video). Chunks are saved to `assets/video/` as `chunk_NNN.mp4`. `ffprobe` and `ffmpeg` are required system dependencies; `opencv-python` is used for thumbnail extraction.

### Module responsibilities

| File | Role |
| ------ | ------ |
| `config.py` | Loads `.env`, exposes model names and credentials |
| `ingest.py` | Embedding helpers + Supabase insert + bulk ingest pipelines |
| `query.py` | Embed question → Supabase RPC → Gemini LLM answer |
| `video_chunker.py` | ffmpeg-based video splitter + cv2 thumbnail extractor |
| `app.py` | Gradio UI wiring Search and Upload/Ingest tabs |

### Database schema

Single table `documents` with pgvector `VECTOR(1536)` column, HNSW cosine index. The `match_documents` SQL function accepts optional `filter_source_type` for modality filtering. Both `migration.sql` and `supabase/migrations/20250101000000_init.sql` are identical.

### Environment variables (`.env`)

```
GEMINI_API_KEY=
SUPABASE_URL=
SUPABASE_KEY=
```

### Asset directories

- `assets/video/` — video chunks served back to the Gradio UI for preview
- `assets/images/` — images saved on ingest, served back for gallery preview
- `assets/docs/` — bulk text ingest source (used by `ingest.py` CLI only); supports `.md`, `.pdf`

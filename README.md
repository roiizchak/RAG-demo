# Multimodal RAG — Gemini Embedding 2 + Supabase

A multimodal Retrieval-Augmented Generation system that indexes and searches across text, images, video, and audio using native multimodal embeddings.

## Features

- **Native multimodal embeddings** via Gemini Embedding 2 — text, images, video, and audio are all embedded in the same vector space
- **Vector search** with Supabase pgvector (HNSW cosine similarity)
- **Automatic chunking** — PDFs split into ~2000-char text chunks, videos into ~97s segments, audio into ~60s segments
- **LLM-powered answers** — retrieved context is fed to Gemini Flash for answer generation
- **Gradio web UI** with Search and Upload/Ingest tabs, including media preview

## Setup

### 1. Environment variables

Copy the example and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Source |
|----------|--------|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `SUPABASE_URL` | Supabase project settings → API |
| `SUPABASE_KEY` | Supabase project settings → API (anon/public key) |

### 2. Database schema

Run `migration.sql` against your Supabase SQL editor (or via `psql`). This creates the `documents` table with pgvector and the `match_documents` RPC function.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

System dependencies: `ffmpeg` and `ffprobe` (required for video/audio chunking).

## Usage

**Web UI:**

```bash
python app.py
```

**Bulk ingest from local asset folders:**

```bash
python ingest.py
```

**CLI query:**

```bash
python query.py "your question here"
```

**Chunk a video file:**

```bash
python video_chunker.py path/to/video.mp4
```

## Architecture

```
Files → ingest.py → Gemini Embedding 2 → Supabase pgvector
                                              ↓
Question → query.py → embed query → cosine search → Gemini Flash → answer
```

| File | Role |
|------|------|
| `config.py` | Loads `.env`, exposes model names and credentials |
| `ingest.py` | Embedding helpers, Supabase insert, bulk ingest pipelines |
| `query.py` | Embed question → Supabase RPC → Gemini LLM answer |
| `video_chunker.py` | ffmpeg-based video splitter + cv2 thumbnail extractor |
| `audio_chunker.py` | ffmpeg-based audio splitter |
| `app.py` | Gradio UI wiring Search and Upload/Ingest tabs |
| `migration.sql` | Database schema (pgvector table + similarity function) |

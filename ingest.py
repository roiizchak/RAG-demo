"""Ingest text documents, images, and video chunks into Supabase via Gemini Embedding 2."""

import os
import glob
from google import genai
from google.genai import types
from supabase import create_client
import fitz as _fitz

from config import (
    GEMINI_API_KEY, SUPABASE_URL, SUPABASE_KEY,
    EMBEDDING_MODEL, EMBEDDING_DIM, LLM_MODEL,
)

gemini = genai.Client(api_key=GEMINI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


# --- Text chunking ---

def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks on paragraph boundaries."""
    if len(text) <= chunk_size:
        return [text]
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > chunk_size:
            chunks.append(current.strip())
            # start next chunk with overlap from the tail of the current chunk
            current = current[-overlap:] + "\n\n" + para
        else:
            current = (current + "\n\n" + para) if current else para
    if current.strip():
        chunks.append(current.strip())
    return chunks


# --- Document text extraction ---

def extract_pdf_text(file_path: str) -> tuple[str, int]:
    """Extract plain text and page count from a PDF file."""
    pdf = _fitz.open(file_path)
    pages_text = [page.get_text() for page in pdf]
    pdf.close()
    return "\n\n".join(pages_text), len(pages_text)


# --- Embedding helpers ---

def embed_text(text: str) -> list[float]:
    result = gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[text],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return result.embeddings[0].values


def embed_image(image_path: str) -> list[float]:
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = "image/png" if image_path.endswith(".png") else "image/jpeg"
    result = gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=types.Content(parts=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
        ]),
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )
    return result.embeddings[0].values


def embed_video(video_path: str) -> list[float]:
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    result = gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=types.Content(parts=[
            types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
        ]),
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )
    return result.embeddings[0].values


def _audio_mime(path: str) -> str:
    """Return the Gemini-supported MIME type for an audio file (.mp3 or .wav only)."""
    ext = os.path.splitext(path)[1].lower()
    return "audio/wav" if ext == ".wav" else "audio/mp3"


def embed_audio(audio_path: str) -> list[float]:
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    result = gemini.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=types.Content(parts=[
            types.Part.from_bytes(data=audio_bytes, mime_type=_audio_mime(audio_path)),
        ]),
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )
    return result.embeddings[0].values


# --- Description generation (for content column on non-text items) ---

def describe_content(file_path: str, mime_type: str) -> str:
    """Use Gemini to generate a text description of an image or video."""
    with open(file_path, "rb") as f:
        data = f.read()
    response = gemini.models.generate_content(
        model=LLM_MODEL,
        contents=types.Content(parts=[
            types.Part.from_bytes(data=data, mime_type=mime_type),
            types.Part.from_text(text=
                "Describe this content in detail for a knowledge base. "
                "Include all key concepts, processes, and relationships shown."
            ),
        ]),
    )
    return response.text


# --- Supabase insertion ---

def insert_document(
    content: str,
    embedding: list[float],
    source_type: str,
    source_file: str,
    chunk_index: int | None = None,
    metadata: dict | None = None,
):
    supabase.table("documents").insert({
        "content": content,
        "embedding": embedding,
        "source_type": source_type,
        "source_file": source_file,
        "chunk_index": chunk_index,
        "metadata": metadata or {},
    }).execute()


# --- Ingestion pipelines ---

def ingest_text_docs(docs_dir: str = "assets/docs"):
    md_files = glob.glob(os.path.join(docs_dir, "*.md"))
    for path in md_files:
        filename = os.path.basename(path)
        print(f"Ingesting text: {filename}")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        vector = embed_text(text)
        insert_document(
            content=text,
            embedding=vector,
            source_type="text",
            source_file=filename,
        )
        print(f"  Done ({len(vector)} dims)")


def ingest_images(images_dir: str = "assets/images"):
    image_files = glob.glob(os.path.join(images_dir, "*.png")) + \
                  glob.glob(os.path.join(images_dir, "*.jpg"))
    for path in image_files:
        filename = os.path.basename(path)
        print(f"Ingesting image: {filename}")
        mime = "image/png" if path.endswith(".png") else "image/jpeg"
        description = describe_content(path, mime)
        vector = embed_image(path)
        insert_document(
            content=description,
            embedding=vector,
            source_type="image",
            source_file=filename,
            metadata={"description": description},
        )
        print(f"  Done ({len(vector)} dims)")


def ingest_video_chunks(video_dir: str = "assets/video"):
    chunk_files = sorted(glob.glob(os.path.join(video_dir, "chunk_*.mp4")))
    for i, path in enumerate(chunk_files):
        filename = os.path.basename(path)
        print(f"Ingesting video chunk: {filename}")
        description = describe_content(path, "video/mp4")
        vector = embed_video(path)
        insert_document(
            content=description,
            embedding=vector,
            source_type="video",
            source_file=filename,
            chunk_index=i,
            metadata={"description": description, "chunk_index": i},
        )
        print(f"  Done ({len(vector)} dims)")


def ingest_pdf_files(docs_dir: str = "assets/docs"):
    pdf_files = glob.glob(os.path.join(docs_dir, "*.pdf"))
    for path in pdf_files:
        filename = os.path.basename(path)
        print(f"Ingesting PDF: {filename}")
        text, page_count = extract_pdf_text(path)
        chunks = chunk_text(text)
        print(f"  {page_count} pages, {len(text)} chars -> {len(chunks)} chunk(s)")
        for i, chunk in enumerate(chunks):
            vector = embed_text(chunk)
            insert_document(
                content=chunk,
                embedding=vector,
                source_type="text",
                source_file=filename,
                chunk_index=i if len(chunks) > 1 else None,
                metadata={"original_file": filename, "page_count": page_count, "chunk_index": i, "total_chunks": len(chunks)},
            )
        print(f"  Done ({len(chunks)} chunk(s))")


def ingest_audio_chunks(audio_dir: str = "assets/audio"):
    chunk_files = sorted(
        glob.glob(os.path.join(audio_dir, "chunk_*.mp3")) +
        glob.glob(os.path.join(audio_dir, "chunk_*.wav"))
    )
    for i, path in enumerate(chunk_files):
        filename = os.path.basename(path)
        print(f"Ingesting audio chunk: {filename}")
        mime = _audio_mime(path)
        description = describe_content(path, mime)
        vector = embed_audio(path)
        insert_document(
            content=description,
            embedding=vector,
            source_type="audio",
            source_file=filename,
            chunk_index=i,
            metadata={"description": description, "chunk_index": i},
        )
        print(f"  Done ({len(vector)} dims)")


if __name__ == "__main__":
    print("=== Ingesting text documents ===")
    ingest_text_docs()

    print("\n=== Ingesting PDF files ===")
    ingest_pdf_files()

    print("\n=== Ingesting images ===")
    ingest_images()

    print("\n=== Ingesting video chunks ===")
    ingest_video_chunks()

    print("\n=== Ingesting audio chunks ===")
    ingest_audio_chunks()

    print("\nIngestion complete.")

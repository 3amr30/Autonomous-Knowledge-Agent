from __future__ import annotations

import re
import traceback

from langchain_core.documents import Document
import youtube_transcript_api


def extract_video_id(url: str) -> str:
    """Extract the 11-character YouTube video ID from common URL formats."""
    patterns = [
        r"(?:v=)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be/)([0-9A-Za-z_-]{11})",
        r"(?:shorts/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid YouTube URL format.")


def _format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_youtube_url_to_documents(youtube_url: str) -> list[Document]:
    """
    Parse a YouTube URL and return transcript chunks as LangChain Documents.

    The function uses absolute module import access to avoid local namespace
    shadowing and includes diagnostics for AttributeError scenarios.
    """
    video_id = extract_video_id(youtube_url)

    try:
        api_class = youtube_transcript_api.YouTubeTranscriptApi
        if hasattr(api_class, "get_transcript"):
            # Legacy youtube-transcript-api versions.
            transcript = api_class.get_transcript(video_id)
        else:
            # Newer versions expose instance methods: fetch/list.
            api_instance = api_class()
            if hasattr(api_instance, "fetch"):
                transcript = api_instance.fetch(video_id)
            else:
                raise AttributeError(
                    "YouTubeTranscriptApi has neither 'get_transcript' nor 'fetch'."
                )
    except AttributeError as exc:
        # Diagnostic block requested: show what Python actually loaded.
        print("\n[DIAGNOSTIC] youtube_transcript_api module path:")
        print(getattr(youtube_transcript_api, "__file__", "unknown"))
        print("[DIAGNOSTIC] youtube_transcript_api module attributes:")
        print(sorted(dir(youtube_transcript_api)))
        print("[DIAGNOSTIC] YouTubeTranscriptApi class attributes:")
        api_candidate = getattr(youtube_transcript_api, "YouTubeTranscriptApi", None)
        print(sorted(dir(api_candidate)) if api_candidate else "class not found")
        traceback.print_exc()
        raise RuntimeError(
            "youtube_transcript_api loaded without expected get_transcript API. "
            "Check for environment corruption or package version mismatch."
        ) from exc
    except Exception as exc:
        try:
            from youtube_transcript_api import _errors as yta_errors

            if isinstance(
                exc,
                (
                    yta_errors.NoTranscriptFound,
                    yta_errors.TranscriptsDisabled,
                    yta_errors.VideoUnavailable,
                ),
            ):
                raise ValueError(
                    "This video does not have an accessible transcript. "
                    "Try another video with captions enabled."
                ) from exc
        except Exception:
            # If error typing fails for any reason, fall through to generic error.
            pass
        raise ValueError(
            "Failed to retrieve transcript from YouTube. "
            "Please validate the URL or try a different video."
        ) from exc

    from src.config import settings
    documents: list[Document] = []
    current_chunk = []
    current_len = 0

    for segment in transcript:
        if isinstance(segment, dict):
            text_raw = segment.get("text", "")
            start_raw = segment.get("start", 0.0)
            duration_raw = segment.get("duration", 0.0)
        else:
            text_raw = getattr(segment, "text", "")
            start_raw = getattr(segment, "start", 0.0)
            duration_raw = getattr(segment, "duration", 0.0)

        text = str(text_raw).strip()
        if not text:
            continue
        start = float(start_raw)
        duration = float(duration_raw)

        current_chunk.append((text, start, duration))
        current_len += len(text) + 1

        if current_len >= settings.chunk_size:
            chunk_text = " ".join(item[0] for item in current_chunk)
            first_start = current_chunk[0][1]
            total_duration = sum(item[2] for item in current_chunk)
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": youtube_url,
                        "video_id": video_id,
                        "timestamp": _format_timestamp(first_start),
                        "start_seconds": first_start,
                        "duration_seconds": total_duration,
                    },
                )
            )
            overlap_chunk = []
            overlap_len = 0
            for item in reversed(current_chunk):
                if overlap_len + len(item[0]) + 1 > settings.chunk_overlap:
                    break
                overlap_chunk.insert(0, item)
                overlap_len += len(item[0]) + 1
            current_chunk = overlap_chunk
            current_len = overlap_len

    if current_chunk:
        chunk_text = " ".join(item[0] for item in current_chunk)
        first_start = current_chunk[0][1]
        total_duration = sum(item[2] for item in current_chunk)
        documents.append(
            Document(
                page_content=chunk_text,
                metadata={
                    "source": youtube_url,
                    "video_id": video_id,
                    "timestamp": _format_timestamp(first_start),
                    "start_seconds": first_start,
                    "duration_seconds": total_duration,
                },
            )
        )

    if not documents:
        raise ValueError(
            "Transcript retrieval succeeded, but no usable text was returned. "
            "Try a different video."
        )
    return documents

def parse_multiple_youtube_urls(urls: list[str]) -> list[Document]:
    """Parse multiple YouTube URLs and return combined transcript chunks."""
    all_documents = []
    errors = []
    
    for url in urls:
        url = url.strip()
        if not url:
            continue
        try:
            docs = parse_youtube_url_to_documents(url)
            all_documents.extend(docs)
        except Exception as e:
            errors.append(f"{url}: {str(e)}")
            
    if not all_documents and errors:
        raise ValueError("Failed to retrieve any transcripts:\n" + "\n".join(errors))
        
    return all_documents
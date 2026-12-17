import os
import sys
from typing import Dict, Any, List, Optional
from mcp.server.fastmcp import FastMCP
from whatsapp import (
    list_messages as whatsapp_list_messages,
    get_chat as whatsapp_get_chat,
    get_message_context as whatsapp_get_message_context,
    format_messages_list,
    send_message as whatsapp_send_message,
    send_file as whatsapp_send_file,
    send_audio_message as whatsapp_audio_voice_message,
    download_media as whatsapp_download_media,
)
import sqlite3
from whatsapp import MESSAGES_DB_PATH, get_sender_name
import media

# This server is locked to a single chat. Every tool reads from or sends to
# this JID only; no tool accepts a chat, contact or recipient argument.
ALLOWED_CHAT_JID = os.environ.get("WHATSAPP_ALLOWED_CHAT_JID", "").strip()
if not ALLOWED_CHAT_JID:
    sys.exit("WHATSAPP_ALLOWED_CHAT_JID is not set; refusing to start without a chat restriction.")

mcp = FastMCP("whatsapp")


@mcp.tool()
def get_group_info() -> Any:
    """Get metadata (name, JID, last message) for the one WhatsApp chat this server can access."""
    return whatsapp_get_chat(ALLOWED_CHAT_JID, True)


@mcp.tool()
def list_messages(
    after: Optional[str] = None,
    before: Optional[str] = None,
    sender_phone_number: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 20,
    page: int = 0,
    include_context: bool = True,
    context_before: int = 1,
    context_after: int = 1,
) -> Any:
    """Get messages from the allowed WhatsApp chat, newest first.

    Args:
        after: Optional ISO-8601 date; only messages after it
        before: Optional ISO-8601 date; only messages before it
        sender_phone_number: Optional sender to filter by
        query: Optional text to search for in message content
        limit: Maximum number of messages to return (default 20)
        page: Page number for pagination (default 0)
        include_context: Include surrounding messages for each match (default True)
        context_before: Messages to include before each match (default 1)
        context_after: Messages to include after each match (default 1)
    """
    return whatsapp_list_messages(
        after=after,
        before=before,
        sender_phone_number=sender_phone_number,
        chat_jid=ALLOWED_CHAT_JID,
        query=query,
        limit=limit,
        page=page,
        include_context=include_context,
        context_before=context_before,
        context_after=context_after,
    )


@mcp.tool()
def get_message_context(message_id: str, before: int = 5, after: int = 5) -> Any:
    """Get the messages around a specific message in the allowed chat.

    Args:
        message_id: The ID of the message
        before: Messages to include before it (default 5)
        after: Messages to include after it (default 5)
    """
    try:
        ctx = whatsapp_get_message_context(message_id, before, after, chat_jid=ALLOWED_CHAT_JID)
    except ValueError:
        return "Message not found in the allowed chat."
    return format_messages_list(list(reversed(ctx.before)) + [ctx.message] + ctx.after)


@mcp.tool()
def send_message(message: str) -> Dict[str, Any]:
    """Send a text message to the allowed WhatsApp chat.

    Args:
        message: The message text to send
    """
    success, status = whatsapp_send_message(ALLOWED_CHAT_JID, message)
    return {"success": success, "message": status}


@mcp.tool()
def send_file(media_path: str) -> Dict[str, Any]:
    """Send a file (image, video, document, raw audio) to the allowed WhatsApp chat.

    Args:
        media_path: Absolute path to the file to send
    """
    success, status = whatsapp_send_file(ALLOWED_CHAT_JID, media_path)
    return {"success": success, "message": status}


@mcp.tool()
def send_audio_message(media_path: str) -> Dict[str, Any]:
    """Send an audio file as a voice message to the allowed WhatsApp chat. Needs ffmpeg unless the file is .ogg Opus; otherwise use send_file.

    Args:
        media_path: Absolute path to the audio file
    """
    success, status = whatsapp_audio_voice_message(ALLOWED_CHAT_JID, media_path)
    return {"success": success, "message": status}


@mcp.tool()
def download_media(message_id: str) -> Dict[str, Any]:
    """Download the media of a message in the allowed chat and return its local file path.

    Args:
        message_id: The ID of the message containing the media
    """
    file_path = whatsapp_download_media(message_id, ALLOWED_CHAT_JID)
    if file_path:
        return {"success": True, "message": "Media downloaded successfully", "file_path": file_path}
    return {"success": False, "message": "Failed to download media"}


def _media_message(message_id: str):
    """Return (media_type, timestamp, sender) for a message in the allowed chat, or None."""
    conn = sqlite3.connect(MESSAGES_DB_PATH)
    try:
        return conn.execute(
            "SELECT media_type, timestamp, sender FROM messages WHERE id = ? AND chat_jid = ?",
            (message_id, ALLOWED_CHAT_JID),
        ).fetchone()
    finally:
        conn.close()


def _transcribe_one(message_id: str, language: Optional[str]) -> Dict[str, Any]:
    row = _media_message(message_id)
    if not row:
        return {"success": False, "message": "Message not found in the allowed chat."}
    media_type, ts, sender = row
    sender = get_sender_name(sender)
    if media_type not in ("audio", "video"):
        return {"success": False, "message": f"Message is {media_type or 'text'}, not audio or video."}
    cached = None if language else media.get_cached_transcript(message_id, ALLOWED_CHAT_JID)
    if cached:
        return {"success": True, "message_id": message_id, "timestamp": ts, "sender": sender, **cached}
    path = whatsapp_download_media(message_id, ALLOWED_CHAT_JID)
    if not path:
        return {"success": False, "message_id": message_id, "message": "Could not download the media (is the phone online?)."}
    try:
        result = media.transcribe_file(path, message_id, ALLOWED_CHAT_JID, language)
    except Exception as e:
        return {"success": False, "message_id": message_id, "message": f"Transcription failed: {e}"}
    return {"success": True, "message_id": message_id, "timestamp": ts, "sender": sender, **result}


@mcp.tool()
def transcribe_voice_message(message_id: str, language: Optional[str] = None) -> Dict[str, Any]:
    """Transcribe a voice note (or the soundtrack of a video) from the allowed chat, locally on this computer.

    Most voice notes in this chat are Bangla; the transcript is raw speech-to-text and may contain
    misheard words, so interpret it with care. Results are cached.

    Args:
        message_id: The ID of the audio or video message
        language: Optional ISO code to force a language, e.g. "bn" (Bangla) or "en"; auto-detected if omitted
    """
    return _transcribe_one(message_id, language)


@mcp.tool()
def transcribe_voice_messages(after: Optional[str] = None, before: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    """Transcribe all voice notes in the allowed chat within a date range, oldest first (max 40 per call).

    Args:
        after: Optional ISO-8601 date; only voice notes after it
        before: Optional ISO-8601 date; only voice notes before it
        limit: Maximum number of voice notes (default 20, max 40)
    """
    limit = max(1, min(limit, 40))
    q = "SELECT id FROM messages WHERE chat_jid = ? AND media_type = 'audio'"
    params: list = [ALLOWED_CHAT_JID]
    if after:
        q += " AND timestamp > ?"
        params.append(after)
    if before:
        q += " AND timestamp < ?"
        params.append(before)
    q += " ORDER BY timestamp ASC LIMIT ?"
    params.append(limit)
    conn = sqlite3.connect(MESSAGES_DB_PATH)
    try:
        ids = [r[0] for r in conn.execute(q, params).fetchall()]
    finally:
        conn.close()
    return [_transcribe_one(i, None) for i in ids]


@mcp.tool()
def get_video_frames(message_id: str, count: int = 4) -> Dict[str, Any]:
    """Extract evenly spaced still frames from a video in the allowed chat and return the image file paths
    (open them to see the video). Use transcribe_voice_message for its sound.

    Args:
        message_id: The ID of the video message
        count: Number of frames (default 4, max 12)
    """
    row = _media_message(message_id)
    if not row:
        return {"success": False, "message": "Message not found in the allowed chat."}
    if row[0] != "video":
        return {"success": False, "message": f"Message is {row[0] or 'text'}, not a video."}
    path = whatsapp_download_media(message_id, ALLOWED_CHAT_JID)
    if not path:
        return {"success": False, "message": "Could not download the video (is the phone online?)."}
    try:
        frames = media.extract_video_frames(path, message_id, count)
    except Exception as e:
        return {"success": False, "message": f"Frame extraction failed: {e}"}
    return {"success": True, "video_path": path, "frames": frames}


if __name__ == "__main__":
    mcp.run(transport="stdio")

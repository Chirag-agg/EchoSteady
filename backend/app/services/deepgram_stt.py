"""Deepgram RT integration with speaker diarization.

Replaces Speechmatics. Emits one transcript event per speaker segment so in-person
(single-mic, two voices) produces separate clinician / patient transcripts.
"""
import asyncio
import json
import logging
from typing import Callable, Any

from nanoid import generate as nanoid_generate
import websockets

from app.config import settings

logger = logging.getLogger("echosteady.deepgram")

_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def _extract_segments(message: dict) -> list[tuple[str | None, str]]:
    """Return [(speaker_label_or_None, text), ...] grouped by speaker runs."""
    try:
        if not message.get("is_final"):
            return []
        
        alts = message.get("channel", {}).get("alternatives", [])
        if not alts:
            return []
            
        words = alts[0].get("words", [])
        if not words:
            return []
            
        segments = []
        current_speaker = "__unset__"
        current_words = []
        
        def flush():
            nonlocal current_speaker, current_words
            if current_words and current_speaker != "__unset__":
                joined = " ".join(current_words).strip()
                joined = joined.replace(" ,", ",").replace(" .", ".").replace(" ?", "?").replace(" !", "!")
                if joined:
                    segments.append((str(current_speaker) if current_speaker is not None else None, joined))
            current_words = []

        for w in words:
            word_text = w.get("punctuated_word") or w.get("word", "")
            speaker = w.get("speaker")
            
            if current_speaker == "__unset__":
                current_speaker = speaker
                current_words.append(word_text)
                continue
                
            if speaker == current_speaker:
                current_words.append(word_text)
            else:
                flush()
                current_speaker = speaker
                current_words.append(word_text)
                
        flush()
        return segments
    except Exception:
        logger.exception("[dg] extract error")
        return []


class DeepgramService:
    def __init__(self, api_key: str = "", split_speakers: bool = False):
        self._api_key = api_key or settings.deepgram_api_key.get_secret_value()
        self._split_speakers = split_speakers

    @staticmethod
    async def _safe_send_transcript(thymia_service, text: str) -> None:
        try:
            await thymia_service.send_transcript(text)
        except Exception as e:
            logger.warning("[dg] thymia send_transcript failed: %s", e)

    async def start(self, room, role: str) -> None:
        distributor = room.audio_distributors.get(role)
        if distributor is None:
            logger.warning("[dg] no distributor for %s@%s", role, room.room_id)
            return
            
        audio_queue = distributor.subscribe()
        speaker_to_role: dict[str, str] = {}

        def _resolve_role(speaker_label: str | None) -> str:
            if not self._split_speakers or speaker_label is None:
                return role
            if speaker_label in speaker_to_role:
                return speaker_to_role[speaker_label]
            if len(speaker_to_role) == 0:
                assigned = "clinician"
            elif len(speaker_to_role) == 1:
                assigned = "patient"
            else:
                assigned = role
            speaker_to_role[speaker_label] = assigned
            return assigned

        def _publish_final(segments) -> None:
            end_ms = room.now_ms()
            for speaker_label, text in segments:
                if not text:
                    continue
                resolved_role = _resolve_role(speaker_label)
                evt = {
                    "type": "transcript_final",
                    "role": resolved_role,
                    "text": text,
                    "start_ms": end_ms,
                    "end_ms": end_ms,
                    "utterance_id": nanoid_generate(_ID_ALPHABET, 10),
                }
                room.eventbus.publish(evt)
                room.transcripts.append({
                    "role": resolved_role,
                    "text": text,
                    "start_ms": evt["start_ms"],
                    "end_ms": evt["end_ms"],
                    "utterance_id": evt["utterance_id"],
                })
                if resolved_role == "patient" and room.thymia_service is not None:
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(self._safe_send_transcript(room.thymia_service, text))
                    except RuntimeError:
                        pass

        url = "wss://api.deepgram.com/v1/listen?model=nova-2-medical&diarize=true&encoding=linear16&sample_rate=16000"
        headers = {"Authorization": f"Token {self._api_key}"}

        try:
            async with websockets.connect(url, additional_headers=headers) as ws:
                logger.info("[dg] %s@%s session started", role, room.room_id)
                
                async def sender():
                    while True:
                        chunk = await audio_queue.get()
                        await ws.send(chunk)
                        
                async def receiver():
                    async for message in ws:
                        data = json.loads(message)
                        if data.get("type") == "Results":
                            segs = _extract_segments(data)
                            if segs:
                                _publish_final(segs)

                sender_task = asyncio.create_task(sender())
                receiver_task = asyncio.create_task(receiver())
                
                done, pending = await asyncio.wait(
                    [sender_task, receiver_task],
                    return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("[dg] %s@%s session error: %s", role, room.room_id, e)
        finally:
            distributor.unsubscribe(audio_queue)

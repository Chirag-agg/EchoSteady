"""Wav2Vec2 integration (patient-only).

Replaces Thymia Sentinel. Uses a local HuggingFace audio classification model
to extract emotions, then maps those to the required Helios/Apollo/Psyche events.
"""
import asyncio
import logging
import time
from typing import Any

import numpy as np

logger = logging.getLogger("echosteady.wav2vec")

_MODEL_NAME = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
_pipeline = None
_pipeline_lock = asyncio.Lock()


async def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        async with _pipeline_lock:
            if _pipeline is None:
                logger.info("[wav2vec] loading model %s (this may take a minute)...", _MODEL_NAME)
                loop = asyncio.get_running_loop()
                def _load():
                    from transformers import pipeline
                    return pipeline("audio-classification", model=_MODEL_NAME)
                _pipeline = await loop.run_in_executor(None, _load)
                logger.info("[wav2vec] model loaded successfully")
    return _pipeline


class Wav2Vec2Service:
    def __init__(self, api_key: str = ""):
        self._send_lock = asyncio.Lock()

    async def start(self, room) -> None:
        distributor = room.audio_distributors.get("patient")
        if distributor is None:
            logger.warning("[wav2vec] no patient distributor for %s", room.room_id)
            return
            
        audio_queue = distributor.subscribe()
        
        # Load model first (in background thread so we don't block WS)
        try:
            pipe = await _get_pipeline()
        except Exception as e:
            logger.error("[wav2vec] failed to load model: %s", e)
            distributor.unsubscribe(audio_queue)
            return

        logger.info("[wav2vec] %s connected", room.room_id)
        
        buffer = bytearray()
        CHUNK_SIZE = 16000 * 2 * 3  # 3 seconds of 16kHz PCM16
        
        try:
            while True:
                chunk = await audio_queue.get()
                buffer.extend(chunk)
                
                if len(buffer) >= CHUNK_SIZE:
                    raw_bytes = bytes(buffer[:CHUNK_SIZE])
                    buffer = buffer[CHUNK_SIZE:]
                    
                    loop = asyncio.get_running_loop()
                    
                    def _infer():
                        # Convert PCM16 to float32
                        arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                        return pipe(arr)
                    
                    try:
                        results = await loop.run_in_executor(None, _infer)
                        await self._emit_results(room, results)
                    except Exception as e:
                        logger.warning("[wav2vec] inference error: %s", e)
                        
        except asyncio.CancelledError:
            logger.info("[wav2vec] %s cancelled", room.room_id)
            raise
        except Exception as e:
            logger.exception("[wav2vec] %s session error: %s", room.room_id, e)
        finally:
            distributor.unsubscribe(audio_queue)

    async def _emit_results(self, room, results: list[dict]) -> None:
        """Map raw HF output to Psyche, Helios, and Apollo."""
        # results looks like: [{'label': 'happy', 'score': 0.8}, ...]
        # Psyche expects: neutral, happy, sad, angry, fearful, disgusted, surprised
        affect = {}
        for r in results:
            lbl = r["label"].lower()
            if lbl == "fear": lbl = "fearful"
            if lbl == "disgust": lbl = "disgusted"
            if lbl == "surprise": lbl = "surprised"
            if lbl == "anger": lbl = "angry"
            affect[lbl] = float(r["score"])

        ts_ms = room.now_ms()

        if affect:
            room.eventbus.publish({
                "type": "psyche_update",
                "affect": affect,
                "ts_ms": ts_ms,
            })
            for name, value in affect.items():
                room.biomarker_history.append({
                    "model": "psyche",
                    "name": name,
                    "value": value,
                    "ts_ms": ts_ms,
                })

        # Derive Helios (distress, stress, fatigue)
        distress = affect.get("sad", 0) + affect.get("fearful", 0) + affect.get("angry", 0)
        distress = min(1.0, distress)
        
        # Derive Apollo (low_mood, anhedonia)
        low_mood = affect.get("sad", 0) + (1.0 - affect.get("happy", 0.0)) * 0.2
        low_mood = min(1.0, low_mood)

        metrics = [
            ("helios", "distress", distress),
            ("helios", "stress", affect.get("fearful", 0)),
            ("apollo", "low_mood", low_mood)
        ]
        metrics = [m for m in metrics if m[2] > 0]
        
        def _db_save_and_compute():
            from sqlmodel import Session
            from app.db import engine, BiomarkerReading
            from app.services.baseline import process_and_get_zscore
            final = []
            with Session(engine) as db:
                for model_name, metric_name, raw_val in metrics:
                    if room.patient_id and room.session_id:
                        reading = BiomarkerReading(
                            session_id=room.session_id,
                            user_id=room.patient_id,
                            biomarker_name=metric_name,
                            value=raw_val,
                        )
                        db.add(reading)
                        z_val, is_est = process_and_get_zscore(db, room.patient_id, metric_name, raw_val)
                        final.append((model_name, metric_name, raw_val, z_val, is_est))
                    else:
                        final.append((model_name, metric_name, raw_val, None, False))
                db.commit()
            return final

        loop = asyncio.get_running_loop()
        try:
            final_metrics = await loop.run_in_executor(None, _db_save_and_compute)
        except Exception as e:
            logger.error("[wav2vec] error saving/computing biomarker: %s", e)
            final_metrics = [(m[0], m[1], m[2], None, False) for m in metrics]

        for model_name, metric, raw_val, z_val, is_est in final_metrics:
            room.eventbus.publish({
                "type": "biomarker_result",
                "model": model_name,
                "name": metric,
                "value": raw_val,
                "z_score": z_val,
                "is_baseline_established": is_est,
                "ts_ms": ts_ms,
            })
            room.biomarker_history.append({
                "model": model_name,
                "name": metric,
                "value": raw_val,
                "z_score": z_val,
                "is_baseline_established": is_est,
                "ts_ms": ts_ms,
            })

    async def send_transcript(self, text: str) -> None:
        # Wav2vec2 doesn't need text transcripts
        pass

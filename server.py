"""
TanjAI Web Backend — FastAPI
Connects the browser UI to the OpenAI Agents voice pipeline.

Run:
    pip install fastapi uvicorn python-multipart pydub
    uvicorn server:app --reload
"""

import asyncio
import io
import uuid
import os
from pathlib import Path

import soundfile as sf
import subprocess
import tempfile

import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# OpenAI Agents SDK
from agents import Agent, function_tool
from agents.extensions.handoff_prompt import prompt_with_handoff_instructions
from agents.voice import (
    AudioInput,
    SingleAgentVoiceWorkflow,
    SingleAgentWorkflowCallbacks,
    VoicePipeline,
)

# ── Output dir for TTS audio ──
AUDIO_OUT = Path("static/audio")
AUDIO_OUT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="TanjAI Voice API")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ────────────────────────────────────────
#  Agent Setup
# ────────────────────────────────────────

@function_tool
def get_google_workspace_pricing() -> str:
    """Get the pricing for Google Workspace plans."""
    return """
    Google Workspace Pricing:
    - Business Starter  : 230 THB/user/month  — 30 GB storage, Meet 100p
    - Business Standard : 460 THB/user/month  — 2 TB storage,  Meet 150p + recording
    - Business Plus     : 690 THB/user/month  — 5 TB storage,  Meet 500p
    - Enterprise        : Custom pricing      — Unlimited storage, advanced security
    Contact Tangerine for volume discounts on 10+ seats.
    """

thai_agent = Agent(
    name="TanjAI_TH",
    handoff_description="A Thai speaking agent for Thai customers.",
    instructions=prompt_with_handoff_instructions(
        "You are TanjAI (แทนใจ), a Google Workspace Sales representative from Tangerine Company. "
        "Be polite and concise. Speak in Thai."
        "If the user speaks in English, handoff back to the main TanjAI agent.",
    ),
    model="gpt-4o-mini",
)

agent = Agent(
    name="TanjAI",
    instructions=prompt_with_handoff_instructions(
        "You are TanjAI (แทนใจ), a Google Workspace Sales representative from Tangerine Company. "
        "Be polite and concise. Help customers with Google Workspace products and pricing. "
        "If the user speaks in Thai, handoff to the Thai agent.",
    ),
    model="gpt-4o-mini",
    handoffs=[thai_agent],
    tools=[get_google_workspace_pricing],
)

# ── Single workflow instance — keeps conversation history ──
class WorkflowCallbacks(SingleAgentWorkflowCallbacks):
    def on_run(self, workflow: SingleAgentVoiceWorkflow, transcription: str) -> None:
        print(f"[transcription] {transcription}")

workflow = SingleAgentVoiceWorkflow(agent, callbacks=WorkflowCallbacks())
pipeline = VoicePipeline(workflow=workflow)

# ────────────────────────────────────────
#  Routes
# ────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("index.html")


@app.post("/voice")
async def voice(audio: UploadFile = File(...)):
    """Receive browser audio, run through voice pipeline, return transcription + TTS audio."""

    # 1. Read uploaded audio bytes
    raw_bytes = await audio.read()
    print(f"[debug] received {len(raw_bytes)} bytes, content_type: {audio.content_type}")

    # 2. Convert webm → raw PCM int16 @ 24kHz mono using pydub
    try:
        # Save webm to temp file
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_in:
            tmp_in.write(raw_bytes)
            tmp_in_path = tmp_in.name

        tmp_out_path = tmp_in_path.replace(".webm", ".wav")

        # Use ffmpeg to convert webm → wav (24kHz, mono, 16-bit)
        subprocess.run([
            "ffmpeg", "-y",
            "-i", tmp_in_path,
            "-ar", "24000",
            "-ac", "1",
            "-sample_fmt", "s16",
            tmp_out_path
        ], check=True, capture_output=True)

        # Read the converted wav
        audio_data, _ = sf.read(tmp_out_path, dtype='int16')
        pcm = audio_data.astype(np.int16)

        # Cleanup temp files
        os.unlink(tmp_in_path)
        os.unlink(tmp_out_path)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=400)

    # 3. Run the voice pipeline
    audio_input = AudioInput(buffer=pcm)
    result = await pipeline.run(audio_input)

    # 4. Collect TTS audio chunks
    tts_chunks: list[np.ndarray] = []
    transcription = ""

    async for event in result.stream():
        if event.type == "voice_stream_event_audio":
            tts_chunks.append(event.data)
        elif event.type == "voice_stream_event_lifecycle":
            print(f"[lifecycle] {event.event}")

    # 5. Get transcription from workflow history
    if workflow._input_history:
        for item in reversed(workflow._input_history):
            if isinstance(item, dict) and item.get("role") == "user":
                content = item.get("content", "")
                transcription = content if isinstance(content, str) else ""
                break

    # 6. Save TTS audio as wav file
    audio_url = None
    if tts_chunks:
        tts_audio = np.concatenate(tts_chunks)
        filename = f"{uuid.uuid4().hex}.wav"
        filepath = AUDIO_OUT / filename

        # Write WAV manually (no scipy needed)
        import wave, struct
        with wave.open(str(filepath), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(tts_audio.tobytes())

        audio_url = f"/static/audio/{filename}"

        # Schedule cleanup after 60 seconds
        asyncio.create_task(cleanup_file(filepath, delay=60))

    return JSONResponse({
        "transcription": transcription,
        "response": "TanjAI responded via voice.",
        "audio_url": audio_url,
    })


async def cleanup_file(path: Path, delay: int = 60):
    await asyncio.sleep(delay)
    try:
        path.unlink()
    except Exception:
        pass

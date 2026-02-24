# TanjAI Web UI — Setup

## Files
```
tanjai_ui/
├── index.html   ← Frontend (waveform UI)
├── server.py    ← FastAPI backend
└── static/
    └── audio/   ← TTS output (auto-created)
```

## Install dependencies
```powershell
pip install fastapi uvicorn python-multipart pydub
```

> pydub also needs ffmpeg installed:
> Download from https://ffmpeg.org/download.html and add to PATH

## Run
```powershell
$env:OPENAI_API_KEY="sk-..."
uvicorn server:app --reload
```

Then open http://localhost:8000 in your browser.

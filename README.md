# Qwen 2.5 local Interview Assistant

This is a terminal-based real-time interview assistant that captures and transcribes your voice (microphone) and the interviewer's voice (system speaker audio), feeding the conversation context to your local Qwen 2.5 model running via Ollama.

## Features

- **Double-Sided Audio Capture**: Captures both your microphone and system audio (the interviewer speaking) concurrently on Linux without complex loopback setups.
- **Smart Voice Activity Detection (VAD)**: Dynamically calibrates ambient noise thresholds and segments voice from silence.
- **Real-Time Transcription**: Converts spoken audio into text streams labeled `[You]` and `[Interviewer]`.
- **Local Ollama Integration**: Connects directly to `qwen2.5-coder:7b-instruct` to generate suggested responses.
- **Responsive Terminal Dashboard**: Built with a clean Dark-themed terminal UI using the `rich` library.
- **Manual Overrides**: Press `Space` at any time to force a response based on the recent conversation, or toggle auto-answer on/off.

---

## Installation & Setup

1. **Activate the Virtual Environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Verify System Dependencies**:
   This tool uses PulseAudio/PipeWire utilities (`parec` and `pactl`) to record audio, which are standard on modern Linux installations. Verify they are available by typing:
   ```bash
   pactl --version
   parec --version
   ```

3. **Make Sure Ollama is Running**:
   Make sure the Ollama background service is running and that your Qwen model is available:
   ```bash
   ollama run qwen2.5-coder:7b-instruct
   ```

---

## How to Run

Launch the assistant from the project folder:
```bash
.venv/bin/python assistant.py
```

---

## Controls & Hotkeys

While the dashboard is running, the terminal runs in a non-blocking listening mode. You can use these keys to manage the assistant:

| Key | Action |
| --- | --- |
| `[SPACE]` | **Force Answer**: Immediately queries Qwen 2.5 with the current transcript, streaming the answer to the right panel. |
| `[A]` | **Toggle Auto-Answer**: Turn automatic question detection on/off. When disabled, the tool will transcribe everything but only answer when you press `Space`. |
| `[C]` | **Clear**: Clears the current dialogue history and answer panel to start fresh. |
| `[Q]` / `[Ctrl+C]` | **Quit**: Exits the assistant safely and restores terminal settings. |

---

## Customization

### Changing the LLM Model
Open `assistant.py` and modify the default model in the `__main__` entrypoint block (line 228) to point to another model listed in `ollama list` (e.g. `llama3`, `gemma4:e4b`):
```python
assistant = InterviewAssistant(model="your-model-name")
```

### Changing Silence Thresholds or Calibration
If you want to tweak how long the system waits after someone stops speaking before transcribing, edit `audio_manager.py` (lines 35-36):
- `silence_seconds`: Defaults to `1.3` seconds. Reduce this if you want faster transcribing, increase it if you speak with long pauses.
- `min_speech_duration`: Defaults to `0.5` seconds. Ignores audio shorter than this to prevent background pops/clicks from registering as speech.

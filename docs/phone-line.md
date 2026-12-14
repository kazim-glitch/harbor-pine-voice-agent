# Putting it on a phone line (plan, not built)

**Transport:** Twilio Media Streams. A Twilio number's call webhook returns TwiML with
`<Connect><Stream url="wss://…/media"/></Connect>`, and Twilio opens a WebSocket to our server.
No Claude connector or plugin is involved: those don't carry live call audio, and the brief rules out
voice frameworks, so this is one small WebSocket endpoint of our own (a new `agent/phone.py`).

**Audio in.** Twilio sends the caller's audio as base64 **8 kHz μ-law** frames every 20 ms (`media`
messages). Decode μ-law to 16-bit PCM with a 256-entry lookup table, upsample 8 → 16 kHz, and feed
the same `Segmenter` as the microphone. VAD thresholds need re-tuning for phone-line noise, and
Whisper loses some accuracy on narrowband audio (as with a Bluetooth headset mic in phone mode), so a
larger model (`small.en`) or a domain prompt matters more.

**Audio out.** Kokoro produces 24 kHz audio; downsample to 8 kHz, μ-law-encode, and send it back
as `media` messages, each followed by a `mark` so we know when the caller actually heard it. Marks
drive "first audio" timing, barge-in and "talked over before hearing anything".

**Barge-in.** Send Twilio a `clear` message to flush its buffered audio, then cancel the LLM and
TTS exactly as today. Handsets cancel their own echo, so the echo model matters less.

**Callers.** The caller's phone number becomes the caller ID in `data/calls.jsonl`, so the dashboard
groups calls per customer with no extra work.

**Latency.** The network adds roughly 100–200 ms each way, so voice-to-voice would be ~0.2–0.4 s
higher than on the laptop.

**What it needs.** A Twilio account and number, and a public HTTPS/WSS URL for the server (ngrok
during development). Everything between transport and audio (guard, retrieval, fees, LLM,
history, call records, limits) stays unchanged.

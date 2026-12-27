# Assistant voice: local setup and offline measurement

Model loading, first enrollment and owner acceptance are separate operations.
A successful model test means CAM++ can run locally. Enrollment stores a
normalized embedding, not audio, in `data/speaker/owner.npy`. It never replaces
an existing template. Neither operation grants permission to send voice.

**Personal trial:** the first check uses 1.2 s (19,200 samples at 16 kHz);
both the prefix and final cosine cutoffs are 0.50. All five owner recordings
passed both checks in offline measurements. These were long utterances, not
short approvals; no other-speaker false-accept rate has been measured. The
enrollment, service configuration and final transcript are still required as before.

## Runtime

Install `requirements-assistant-voice.txt` in the project's Python environment.
Place [the Chinese 16 kHz CAM++ ONNX model](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx)
at `data/speaker/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`.
SHA-256: `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25`.
Model and template are local, ignored files. There is no automatic model download.

On the development machine, the optional packages are isolated under
`.validation-assistant-voice/packages`. The CPU smoke test using sherpa-onnx
1.13.8 loaded this model in 420 ms and extracted a finite, normalized 192-value
vector from two seconds of synthetic tone in 39 ms (one observation). This is
neither speaker identification accuracy nor microphone-to-transcript latency.

## Offline evaluation

Use consented mono, uncompressed 16 kHz, 16-bit PCM WAV recordings. Keep the
owner's enrollment reading separate from **all** evaluation files. Have the owner
and another speaker say the same short commands and natural sentences with pauses,
in both quiet and normal background noise. Label the recording condition in each
filename. Match the microphone and leading silence of actual assistant captures.
Keep recordings outside the repository.

PowerShell, from the project root on this machine:

```powershell
$env:PYTHONPATH = (Resolve-Path .validation-assistant-voice/packages).Path
$python = '.\.validation-python-313b\Scripts\python.exe'
$samples = Read-Host 'Directory containing enrollment.wav, owner/, other/'
$owner = (Get-ChildItem "$samples/owner/*.wav").FullName
$other = (Get-ChildItem "$samples/other/*.wav").FullName
$prefix = Read-Host 'Candidate prefix duration (ms, offline experiment only)'
& $python -m human_chat.voice.measure_speaker --enrollment "$samples/enrollment.wav" --owner $owner --other $other --prefix-ms $prefix
```

Each JSON line reports prefix and full-utterance cosine similarity, plus local
prefix compute time. A missing score cannot pass; ending before the prefix
window never opens STT. To evaluate candidate thresholds, append
`--cutoffs $prefixCosine $finalCosine` after assigning the two candidate values.
This reports false accepts and false rejects with their denominators. Select
candidates on development recordings and report results on separate held-out
recordings, including the shortest commands. The command does not read or write
the enrolled template, change calibration, send audio or contact an STT service.
Production calibration requires a reviewed change in `human_chat/voice/speaker.py`.

## Realtime integration

After startup confirmation, availability also requires a local enrolled template,
loadable model, optional dependencies, the DashScope provider with its default
Beijing address, and an independent STT key. A chat key or a custom provider key
is never substituted. Readiness does not test the key against the network.
The candidate transport uses [Paraformer realtime](https://help.aliyun.com/en/model-studio/websocket-for-paraformer-real-time-service)
(`paraformer-realtime-v2`). A live test using synthetic Mandarin speech returned
intermediate and final text. This verifies the provider path, not speaker identity.

The browser buffers the opening audio; the server starts the 1.2 s verification
window at the first of three consecutive above-threshold 20 ms frames. This is
an energy check, not a speech classifier. The original buffered audio is sent
only after the prefix passes. Local diagnostics report duration, cosine score
and cutoff (no score for an insufficient window), not audio or transcript.

One socket owns one utterance. Only a passing prefix opens the provider stream.
Only a client finish, completed provider transcript and passing whole-utterance
check can emit a final result. The assistant stops listening while a tool review
or a request for user input is open. Use the on-screen controls to decide or
type an answer. The chat-only `/voice/listen` socket rejects legacy review
parameters before processing audio; it cannot return an approval decision.
Measure time from speech onset to the first displayed partial separately
in a live browser run; offline extraction timings do not measure it.

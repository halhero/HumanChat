/** The signal owns both pending permission acquisition and the physical tracks. */
export async function capturePcm(signal: AbortSignal, onFrame: (data: ArrayBuffer) => void) {
  signal.throwIfAborted();
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true },
  });
  let context: AudioContext | undefined;
  const release = () => {
    stream.getTracks().forEach(track => track.stop());
    if (context && context.state !== "closed") void context.close();
  };
  try {
    signal.throwIfAborted();
    signal.addEventListener("abort", release, { once: true });
    context = new AudioContext({ sampleRate: 16000 });
    await context.audioWorklet.addModule("/pcm-capture.js");
    signal.throwIfAborted();
    const source = context.createMediaStreamSource(stream);
    const capture = new AudioWorkletNode(context, "pcm-capture", { numberOfOutputs: 0 });
    capture.port.onmessage = event => { if (!signal.aborted) onFrame(event.data); };
    source.connect(capture);
    await context.resume();
  } catch (error) {
    signal.removeEventListener("abort", release);
    if (!signal.aborted || !context) release();
    throw error;
  }
}

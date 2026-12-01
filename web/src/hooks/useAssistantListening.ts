import { useLayoutEffect, useRef } from "react";
import { API_BASE } from "../api";
import { capturePcm } from "./pcmCapture";

// Frame durations are fixed by pcm-capture.js. These are segmentation parameters,
// not identity checks. Authorization and the final transcript both belong to the server.
const FRAME_MS = 20;
const SILENCE_MS = 800;
const MAX_SPEECH_MS = 30_000;

export function useAssistantListening(
  enabled: boolean, onPartial: (s: string) => void, onFinal: (s: string) => void,
  onError: (s: string) => void, scope: string, review?: { turnId: string; itemId: string },
) {
  const handlers = useRef({ onPartial, onFinal, onError });
  useLayoutEffect(() => { handlers.current = { onPartial, onFinal, onError }; });
  const turnId = review?.turnId;
  const itemId = review?.itemId;
  useLayoutEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let socket: WebSocket | null = null;
    let prefix: ArrayBuffer[] = [];
    let waiting: ArrayBuffer[] = [];
    let silentMs = 0, elapsedMs = 0;
    let finishing = false;
    let waitForQuiet = false;
    let timer: ReturnType<typeof setTimeout>;
    const reset = () => {
      clearTimeout(timer);
      const previous = socket;
      socket = null;
      previous?.close();
      prefix = []; waiting = []; silentMs = 0; elapsedMs = 0; finishing = false;
    };
    const fail = (text: string) => {
      // After an early refusal the rest of the same utterance is not a new command.
      waitForQuiet = silentMs < SILENCE_MS;
      reset();
      handlers.current.onPartial("");
      handlers.current.onError(text);
    };
    const finishAudio = () => {
      finishing = true;
      if (socket?.readyState === WebSocket.OPEN) socket.send("finish");
      timer = setTimeout(() => fail("本轮语音未取得最终结果，请重新说或打字。"), 15_000);
    };
    const start = () => {
      const url = new URL(API_BASE + "/voice/listen", window.location.href);
      url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
      if (itemId && turnId) {
        url.searchParams.set("turn_id", turnId);
        url.searchParams.set("item_id", itemId);
      }
      const current = new WebSocket(url);
      socket = current;
      waiting = prefix;
      prefix = [];
      current.onopen = () => {
        if (current !== socket) return;
        for (const frame of waiting) current.send(frame);
        waiting = [];
        if (finishing) current.send("finish");
      };
      current.onmessage = event => {
        if (current !== socket) return;
        const packet = JSON.parse(event.data);
        if (packet.type === "partial") handlers.current.onPartial(packet.text);
        else if (packet.type === "error") fail(packet.text);
        else if (finishing && (itemId ? packet.type === "decision" : packet.type === "final")) {
          const value = typeof packet.text === "string" ? packet.text.trim() : "";
          reset();
          if (value) {
            controller.abort(); // release tracks before sending a message or deciding an item
            handlers.current.onFinal(value);
          }
        }
      };
      current.onclose = () => { if (current === socket) fail("语音连接已关闭，本轮未提交。"); };
    };
    void capturePcm(controller.signal, frame => {
      if (finishing) return;
      const samples = new Int16Array(frame);
      const power = samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length;
      const audible = power > (0.012 * 32768) ** 2;
      if (waitForQuiet) {
        silentMs = audible ? 0 : silentMs + FRAME_MS;
        if (silentMs >= SILENCE_MS) { waitForQuiet = false; silentMs = 0; }
        return;
      }
      if (!socket) {
        if (!audible) {
          prefix.push(frame);
          if (prefix.length > 10) prefix.shift();
          return;
        }
        start();
      }
      if (socket?.readyState === WebSocket.OPEN) socket.send(frame);
      else waiting.push(frame);
      elapsedMs += FRAME_MS;
      silentMs = audible ? 0 : silentMs + FRAME_MS;
      if (silentMs >= SILENCE_MS) finishAudio();
      else if (elapsedMs >= MAX_SPEECH_MS) fail("单次发言过长，本轮未提交。");
    }).catch(() => {
      if (!controller.signal.aborted) handlers.current.onError("无法启动麦克风，请检查权限，或使用文字输入。");
    });
    return () => { controller.abort(); reset(); };
  }, [enabled, scope, turnId, itemId]);
}

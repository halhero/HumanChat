import { useEffect, useRef, useState } from "react";
import { Mic, Square } from "lucide-react";
import { API_BASE, requestJson, responseError } from "../api";
import { capturePcm } from "../hooks/pcmCapture";

export function SpeakerEnrollment() {
  const [enrolled, setEnrolled] = useState<boolean | null>(null);
  const [busy, setBusy] = useState<"" | "test" | "record" | "save">("");
  const [feedback, setFeedback] = useState("");
  const active = useRef<AbortController | null>(null);
  const frames = useRef<ArrayBuffer[]>([]);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    const c = new AbortController();
    requestJson<{ enrolled: boolean }>("/voice/speaker/status", { signal: c.signal })
      .then(x => setEnrolled(x.enrolled))
      .catch(() => { if (!c.signal.aborted) setFeedback("无法读取声纹录入状态。"); });
    return () => {
      alive.current = false; c.abort(); active.current?.abort(); frames.current = [];
    };
  }, []);
  async function test() {
    setBusy("test"); setFeedback("");
    try {
      await requestJson("/voice/speaker/test", { method: "POST" });
      if (alive.current) setFeedback("声纹模型已加载。");
    } catch (e) { if (alive.current) setFeedback(String(e)); }
    finally { if (alive.current) setBusy(""); }
  }
  async function finish() {
    if (!active.current) return;
    active.current.abort(); active.current = null;
    setBusy("save");
    const body = new Blob(frames.current, { type: "application/octet-stream" });
    frames.current = [];
    try {
      const r = await fetch(API_BASE + "/voice/speaker/enroll", { method: "POST", body });
      if (!r.ok) throw await responseError(r);
      if (alive.current) { setEnrolled(true); setFeedback("主人声纹已在本机保存。"); }
    } catch (e) { if (alive.current) setFeedback(String(e)); }
    finally { if (alive.current) setBusy(""); }
  }
  async function record() {
    if (active.current) return;
    const c = new AbortController(); active.current = c;
    setBusy("record"); setFeedback(""); frames.current = [];
    try {
      await capturePcm(c.signal, frame => {
        frames.current.push(frame);
        if (frames.current.length >= 1500) void finish();
      });
    } catch {
      if (!c.signal.aborted && alive.current) {
        active.current = null; setBusy(""); setFeedback("无法录音，请检查麦克风权限。");
      }
    }
  }
  return <fieldset className="speaker-enrollment"><legend>主人声纹</legend>
    <p>{enrolled ? "已录入" : "请用平时的语速和音量朗读一段中文，读完后结束录音。"}</p>
    {enrolled === false && <blockquote>你好，我正在尝试录入我的声音，请你记住我的声音</blockquote>}
    <button type="button" disabled={!!busy} onClick={test}>{busy === "test" ? "加载中…" : "测试模型"}</button>
    {enrolled === false && <button type="button" disabled={!!busy && busy !== "record"}
      onClick={busy === "record" ? finish : record}>
      {busy === "record" ? <Square size={15}/> : <Mic size={15}/>}
      {busy === "record" ? "结束并录入" : "开始录音"}</button>}
    <p role="status">{busy === "save" ? "正在生成模板…" : feedback}</p>
  </fieldset>;
}

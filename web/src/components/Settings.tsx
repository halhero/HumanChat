import { ArrowLeft, Check, FolderOpen, LoaderCircle, Play, Plug } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { applySettings, getMcpStartup, testSettings, type McpStartup, type ModelTest, type SettingsEdits, type SettingsSnapshot } from "../settingsClient";
import { avatarPresets } from "./AssistantView";
import { SpeakerEnrollment } from "./SpeakerEnrollment";

const startupLabels = { disabled: "未启用", starting: "启动中", success: "启动成功", failed: "启动失败" };

function McpStartupStatus() {
  const [snapshot, setSnapshot] = useState<McpStartup | "error" | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: number | undefined;
    async function refresh() {
      try {
        const result = await getMcpStartup(signal);
        if (signal.aborted) return;
        setSnapshot(result);
        if (result.services.some(row => row.status === "starting")) {
          timer = window.setTimeout(refresh, 1500);
        }
      } catch {
        if (!signal.aborted) setSnapshot("error");
      }
    }
    void refresh();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, []);

  return <section aria-live="polite">
    <h2>MCP 启动状态</h2>
    {!snapshot ? <p>正在读取…</p> :
      snapshot === "error" ? <p>暂时无法获取 MCP 状态</p> :
      !snapshot.enabled ? <p>MCP 未开启</p> :
      !snapshot.services.length ? <p>未配置 MCP 服务</p> :
      <dl className="mcp-startup">{snapshot.services.map(({ name, status, reason }) =>
        <div key={name}>
          <dt>{name}</dt>
          <dd className={status}>{startupLabels[status]}{reason && `：${reason}`}</dd>
        </div>
      )}</dl>}
  </section>;
}

const models = {
  chat: ["llm_base_url", "llm_model", "openai_api_key"],
  stt: ["stt_provider", "stt_base_url", "stt_model", "stt_api_key"],
  tts: ["tts_service_url", "ref_audio_path", "prompt_text", "prompt_lang", "text_lang"],
};

function fileData(file: File) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error("无法读取参考录音。"));
    reader.readAsDataURL(file);
  });
}

export function Settings({ snapshot, onSaved, onClose }: {
  snapshot: SettingsSnapshot; onSaved: (s: SettingsSnapshot) => void; onClose?: () => void;
}) {
  const [edits, setEdits] = useState<SettingsEdits>({});
  const [audio, setAudio] = useState<File | null>(null);
  const [busy, setBusy] = useState("");
  const [feedback, setFeedback] = useState<Record<string,string>>({});
  const audioInput = useRef<HTMLInputElement>(null);
  const audioPath = String(snapshot.values.ref_audio_path ?? "");
  const audioName = audio?.name ?? audioPath.split(/[\\/]/).pop();
  const value = (key: string) => edits[key] ?? snapshot.values[key] ?? "";
  const env = (key: string) => snapshot.environment_fields.includes(key);
  const change = (key: string, next: string | boolean) => {
    setEdits(old => {
      const result = { ...old, [key]: next };
      if (next === (snapshot.values[key] ?? "")) delete result[key];
      return result;
    });
    setFeedback({});
  };
  async function run(action: ModelTest | "save") {
    setBusy(action); setFeedback(old => ({...old, [action]: ""}));
    try {
      const payload = action === "save" ? {...edits} :
        Object.fromEntries(Object.entries(edits).filter(([key]) => models[action].includes(key)));
      if (audio && (action === "save" || action === "tts")) {
        if (audio.size > 16 * 1024 * 1024) throw new Error("参考录音不能超过 16 MiB。");
        payload.reference_audio = await fileData(audio);
        payload.reference_audio_name = audio.name;
      }
      if (action === "save") {
        const saved = await applySettings(payload, !snapshot.running);
        setEdits({}); setAudio(null);
        if (audioInput.current) audioInput.current.value = "";
        setFeedback({save: "已保存，重启 HumanChat 后生效。"}); onSaved(saved);
      } else {
        const result = await testSettings(action, payload);
        setFeedback(old => ({...old, [action]: result.message || "连接测试成功。"}));
      }
    } catch (e) { setFeedback(old => ({...old, [action]: e instanceof Error ? e.message : "请求失败。"})); }
    finally { setBusy(""); }
  }
  function field(key: string, label: string, options?: string[]) {
    const secret = key === "openai_api_key" || key === "stt_api_key";
    const configured = secret && snapshot.configured_keys[key];
    return <label className="settings-field">
      <span>{label}{env(key) && <small> · 环境变量</small>}{secret && <small>{configured ? " · 已配置" : " · 未配置"}</small>}</span>
      {options ? <select disabled={env(key)} value={String(value(key))} onChange={e => change(key, e.target.value)}>
        {!options.includes(String(value(key))) && <option>{value(key)}</option>}
        {options.map(o => <option key={o} value={o}>{o === "dashscope" ? "百炼（DashScope）" : "OpenAI 兼容接口"}</option>)}
      </select> : <input type={secret ? "password" : "text"} disabled={env(key)} autoComplete={secret ? "new-password" : "off"}
        value={secret ? String(edits[key] ?? "") : String(value(key))} placeholder={configured ? "••••••••" :
          key === "stt_base_url" ? (value("stt_provider") === "dashscope" ? "留空使用百炼默认地址" : "留空使用服务商默认地址") : ""}
        onChange={e => change(key, e.target.value)}/>}
    </label>;
  }
  const test = (kind: ModelTest) => <div className="test-row">
    <button className="secondary-button" type="button" onClick={() => void run(kind)}>
      {busy === kind ? <LoaderCircle className="spin" size={16}/> : <Plug size={16}/>}
      {busy === kind ? "正在测试" : kind === "tts" ? "测试合成" : "测试连接"}</button><span role="status">{feedback[kind]}</span>
  </div>;

  return <main className="settings-page"><div className="settings-inner">
    <header><div><p className="brand">HumanChat</p><h1>{snapshot.running ? "设置" : "启动配置"}</h1></div>
      {onClose && <button className="secondary-button" disabled={!!busy} onClick={onClose}><ArrowLeft size={16}/>返回</button>}</header>
    <fieldset className="settings-fields" disabled={!!busy}>
      <section><h2>助手形象</h2>
        {avatarPresets.length ? <div className="preset-options">{avatarPresets.map(p => <label key={p.id}>
          <img src={p.src} alt=""/><input type="radio" checked={value("avatar") === p.id} onChange={() => change("avatar",p.id)}/>{p.name}</label>)}</div>
          : <p>预设形象待提供</p>}
      </section>
      <SpeakerEnrollment/>
      <section><h2>助手语音</h2><div className="settings-grid">
        {field("tts_service_url","TTS 服务地址")}
        <div className="settings-field"><span>参考录音</span>
          <div className="reference-picker">
            <span title={audio?.name ?? audioPath}>{audioName || "未选择录音"}</span>
            <button type="button" className="icon-button" title="更换参考录音" aria-label="更换参考录音"
              onClick={() => audioInput.current?.click()}><FolderOpen size={17}/></button>
            <input ref={audioInput} type="file" hidden accept=".wav,.mp3,.flac,.m4a,.ogg,.webm"
              onChange={e => { const file = e.target.files?.[0]; if (file) { setAudio(file); setFeedback({}); } }}/>
          </div>
        </div>
        {field("prompt_text","参考原文")}{field("prompt_lang","参考录音语言")}{field("text_lang","助手朗读语言")}
        <label><input type="checkbox" checked={value("auto_speak") === true} onChange={e => change("auto_speak", e.target.checked)}/> 自动朗读</label>
      </div>{test("tts")}</section>
      <section><h2>回复文字</h2>{field("reply_language","屏幕回复语言")}</section>
      <section><h2>聊天模型</h2><div className="settings-grid">{field("llm_base_url","API 地址")}{field("llm_model","模型 ID")}{field("openai_api_key","聊天 API Key")}</div>{test("chat")}</section>
      <section><h2>语音识别</h2><div className="settings-grid">{field("stt_provider","服务类型",["dashscope","openai"])}{field("stt_base_url","API 地址")}{field("stt_model","模型 ID")}{field("stt_api_key","语音识别 API Key")}</div>{test("stt")}</section>
      {snapshot.running && <McpStartupStatus/>}
    </fieldset>
    <footer><span role="status">{feedback.save}</span><button className="primary-button" disabled={!!busy} onClick={() => void run("save")}>
      {busy === "save" ? <LoaderCircle className="spin" size={16}/> : snapshot.running ? <Check size={16}/> : <Play size={16}/>}
      {snapshot.running ? "保存" : "确认并启动"}</button></footer>
  </div></main>;
}

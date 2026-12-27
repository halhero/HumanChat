import { LoaderCircle, Plus, SendHorizontal, Square, Volume2 } from "lucide-react";
import { MESSAGE_MAX_LENGTH, submitOnEnter } from "./composerInput";

// Only files supplied for formal presets belong in this directory.
const portraits = import.meta.glob<string>("../assets/avatars/*.{webp,png,jpg,jpeg}", {
  eager: true, query: "?url", import: "default",
});
export const avatarPresets = [
  { id: "nanami", name: "七海", src: "/assistant-avatar.png" },
  ...Object.entries(portraits).map(([path, src]) => {
    const id = path.split("/").pop()!.replace(/\.[^.]+$/, "");
    return { id, name: id, src };
  }),
];

interface Props {
  avatar: string;
  reply?: string;
  onReplay?: () => void;
  playing: boolean;
  hasSession: boolean;
  loading: boolean;
  busy: boolean;
  workspaceUnavailable: boolean;
  draft: string;
  partial: string;
  onDraft: (s: string) => void;
  onSend: () => void;
  onCancel: () => void;
  onCreate: () => void;
}

export function AssistantView(p: Props) {
  const portrait = avatarPresets.find(a => a.id === p.avatar);
  return <main className="assistant-view">
    <section className="assistant-stage" aria-label="助手">
      {portrait ? <img className="assistant-portrait" src={portrait.src} alt={portrait.name} />
        : <div className="portrait-pending">预设形象待提供</div>}
      <div className="assistant-bubble" role="status" tabIndex={0}>
        {p.busy ? "等待回复中" : p.loading ? "正在读取对话" : p.reply || (p.hasSession ? "今天想聊些什么？" : "还没有对话")}
        {p.reply && p.onReplay && !p.busy && !p.loading && <div><button className="icon-button"
          onClick={p.onReplay} aria-label={p.playing ? "停止朗读" : "朗读消息"} title={p.playing ? "停止朗读" : "朗读消息"}>
          {p.playing ? <Square size={15}/> : <Volume2 size={17}/>}</button></div>}
      </div>
    </section>
    <footer className="composer-area">
      {!p.hasSession && !p.loading ? <button className="primary-button" onClick={p.onCreate}><Plus size={18}/>新建对话</button>
      : <form className="composer" onSubmit={e => { e.preventDefault(); p.onSend(); }}>
        <textarea aria-label="消息内容" placeholder="输入消息" rows={1} maxLength={MESSAGE_MAX_LENGTH}
          value={p.partial || p.draft} disabled={p.loading || p.busy} onChange={e => p.onDraft(e.target.value)}
          onKeyDown={e => { if (!e.nativeEvent.isComposing) submitOnEnter(e, p.onSend); }} />
        {p.busy ? <button type="button" className="composer__action" onClick={p.onCancel} title="停止生成" aria-label="停止生成"><Square size={16}/></button>
          : <button className="composer__action" disabled={p.workspaceUnavailable || p.loading || !!p.partial || !p.draft.trim()} title="发送消息" aria-label="发送消息">
            {p.loading ? <LoaderCircle className="spin" size={18}/> : <SendHorizontal size={18}/>}
          </button>}
      </form>}
    </footer>
  </main>;
}

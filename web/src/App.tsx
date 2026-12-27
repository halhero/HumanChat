import { AlertCircle, Menu, MessageSquare, Settings2, UserRound, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { errorMessage, requestJson } from "./api";
import { useConversation } from "./hooks/useConversation";
import { useSessions } from "./hooks/useSessions";
import { ChatView } from "./components/ChatView";
import { AssistantView } from "./components/AssistantView";
import { Settings } from "./components/Settings";
import { getSettings, type SettingsSnapshot } from "./settingsClient";
import { useAssistantListening } from "./hooks/useAssistantListening";
import "./assistant.css";
import { ReviewDialog, UnavailableTool } from "./components/ReviewDialog";
import { Sidebar } from "./components/Sidebar";
import { useVoice } from "./hooks/useVoice";

export default function App() {
  const [snapshot, setSnapshot] = useState<SettingsSnapshot | "remote" | null>(null);
  const [failure, setFailure] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setFailure("");
    getSettings(c.signal).then(s => { if (!c.signal.aborted) setSnapshot(s); })
      .catch(e => { if (!c.signal.aborted) setFailure(errorMessage(e)); });
    return () => c.abort();
  }, [attempt]);
  if (!snapshot) return <main className="center-state" role="status">{failure || "正在读取配置"}
    {failure && <button className="secondary-button" onClick={() => setAttempt(a => a + 1)}>重新读取</button>}</main>;
  if (snapshot !== "remote" && !snapshot.running) return <Settings snapshot={snapshot} onSaved={setSnapshot}/>;
  return <Workspace snapshot={snapshot === "remote" ? null : snapshot} onSaved={setSnapshot}/>;
}

function Workspace({ snapshot, onSaved }: {snapshot: SettingsSnapshot | null; onSaved: (s: SettingsSnapshot) => void}) {
  const [mode, setMode] = useState<"assistant" | "chat">(snapshot ? "assistant" : "chat");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [realtimeVoiceReady, setRealtimeVoiceReady] = useState(false);
  const [partial, setPartial] = useState("");
  const speechScripts = useRef(new Map<string,string>());
  const playbackText = (id: string, content: string) => speechScripts.current.get(id) ??
    (snapshot?.active?.text_lang && snapshot.active.text_lang === snapshot.active.reply_language ? content : "");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const {
    sessions, activeSession, activeSessionId, loadingSessions,
    refreshSessions, createAndSelect, selectSession,
  } = useSessions(setError);
  // A failed send in one session must not populate another session's composer.
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const draft = activeSessionId ? drafts[activeSessionId] ?? "" : "";
  const setDraft = (text: string) => {
    if (!activeSessionId) return;
    setDrafts(current => {
      const next = { ...current };
      if (text) next[activeSessionId] = text;
      else delete next[activeSessionId];
      return next;
    });
  };
  const voice = useVoice({
    initialAutoSpeak: snapshot?.active?.auto_speak === true,
    onTranscription: text => setDraft(draft.trim() ? `${draft.trim()} ${text}` : text),
    onError: setError,
  });

  const {
    messages, review, skippedReview, currentTurnId, progress, busy, locked, loadingHistory,
    sessionReady, workspaceUnavailable, submit, cancel, submitReview,
  } = useConversation({
    activeSessionId,
    inputBlocked: loadingSessions || voice.recording || voice.transcribing,
    refreshSessions,
    setError,
    setDraft,
    onReply: ({ message, speech_text }) => {
      if (speech_text?.trim()) speechScripts.current.set(message.id, speech_text);
      const script = playbackText(message.id, message.content);
      if (script) voice.speakAutomatically(message.id, script);
    },
  });

  useEffect(() => {
    speechScripts.current.clear();
  }, [activeSessionId]);

  useEffect(() => {
    setRealtimeVoiceReady(false);
    if (mode !== "assistant" || settingsOpen) return;
    const c = new AbortController();
    requestJson<{ready: boolean}>("/voice/speaker/status", { signal: c.signal })
      .then(s => { if (!c.signal.aborted) setRealtimeVoiceReady(s.ready); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [mode, settingsOpen]);

  const handleCreateSession = async () => {
    if (!locked && await createAndSelect()) setSidebarOpen(false);
  };

  const handleSelectSession = (sessionId: string) => {
    if (!locked && sessionId !== activeSessionId) {
      selectSession(sessionId);
      setError(null);
    }
    setSidebarOpen(false);
  };

  const listeningAllowed = mode === "assistant" && !settingsOpen && realtimeVoiceReady &&
    sessionReady && !workspaceUnavailable && !loadingSessions && !loadingHistory &&
    !busy && !voice.recording && !voice.transcribing && !voice.speakingId && !voice.speechLoadingId;
  useAssistantListening(listeningAllowed && !review, setPartial, text => {
    setPartial(""); void submit(text);
  }, setError, activeSessionId ?? "");
  useEffect(() => { if (!listeningAllowed || review) setPartial(""); }, [listeningAllowed, review]);
  const lastReply = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--)
      if (messages[i].role === "assistant") return messages[i];
  }, [messages]);
  const replay = (id: string, text: string) => {
    const script = playbackText(id, text);
    if (script) voice.toggleSpeech(id, script);
    else setError("这条回复没有可用的朗读稿，请查看文字回复。");
  };
  if (settingsOpen && snapshot) return <Settings snapshot={snapshot} onSaved={onSaved} onClose={() => setSettingsOpen(false)}/>;
  return (
    <div className="app-layout">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        open={sidebarOpen}
        locked={locked}
        onClose={() => setSidebarOpen(false)}
        onCreate={() => void handleCreateSession()}
        onSelect={handleSelectSession}
      />
      <div className={snapshot ? "workspace-view" : "remote-chat"}>
      {snapshot && <nav className="workspace-nav" aria-label="工作区">
        <button className="icon-button chat-header__menu" title="会话列表" aria-label="会话列表" onClick={() => setSidebarOpen(true)}><Menu size={19}/></button>
        <div className="mode-selector">{(["assistant","chat"] as const).map(m =>
          <button key={m} aria-pressed={m === mode} disabled={voice.recording || voice.transcribing || !!review} onClick={() => setMode(m)}>
            {m === "assistant" ? <UserRound size={16}/> : <MessageSquare size={16}/>}
            {m === "assistant" ? "助手" : "聊天"}</button>)}</div>
        <button className="icon-button settings-open" title="设置" aria-label="设置" disabled={locked} onClick={() => { voice.stopPlayback(); setSettingsOpen(true); }}><Settings2 size={19}/></button>
      </nav>}
      {!review && skippedReview && skippedReview.session === activeSessionId && <details className="review-receipt">
        <summary>未执行的旧工具调用（{skippedReview.items.length}）</summary>
        {skippedReview.items.map(item => <UnavailableTool key={item.id} item={item}/>)}
      </details>}
      {mode === "assistant" ? <AssistantView
        avatar={snapshot?.active?.avatar ?? ""} hasSession={!!activeSession}
        reply={lastReply?.content}
        playing={!!lastReply && (voice.speakingId === lastReply.id || voice.speechLoadingId === lastReply.id)}
        onReplay={voice.capabilities?.tts_enabled && lastReply ? () => replay(lastReply.id,lastReply.content) : undefined}
        loading={loadingSessions || loadingHistory} busy={busy}
        workspaceUnavailable={workspaceUnavailable}
        draft={draft} partial={partial} onDraft={text => {setPartial(""); setDraft(text);}}
        onSend={() => { if (!partial) void submit(draft); }}
        onCancel={() => void cancel()} onCreate={() => void handleCreateSession()}
      /> : <ChatView
        sessionTitle={activeSession?.title || "HumanChat"}
        hasSession={activeSession !== null}
        messages={messages}
        loadingHistory={loadingSessions || loadingHistory}
        workspaceUnavailable={workspaceUnavailable}
        busy={busy}
        progress={progress}
        draft={draft}
        onDraftChange={setDraft}
        onOpenSidebar={() => setSidebarOpen(true)}
        onCreateSession={() => void handleCreateSession()}
        onSubmit={() => void submit(draft)}
        onCancel={() => void cancel()}
        sttEnabled={voice.capabilities?.stt_enabled === true}
        ttsEnabled={voice.capabilities?.tts_enabled === true}
        recording={voice.recording}
        transcribing={voice.transcribing}
        autoSpeak={voice.autoSpeak}
        speechLoadingId={voice.speechLoadingId}
        speakingId={voice.speakingId}
        onToggleRecording={voice.toggleRecording}
        onAudioFile={voice.transcribeFile}
        onToggleAutoSpeak={voice.toggleAutoSpeak}
        onToggleSpeech={replay}
      />}
      </div>

      {error && (
        <div className="error-toast" role="alert">
          <AlertCircle size={19} aria-hidden="true" />
          <span>{error}</span>
          <button
            className="icon-button"
            type="button"
            onClick={() => setError(null)}
            aria-label="关闭错误提示"
            title="关闭"
          >
            <X size={17} aria-hidden="true" />
          </button>
        </div>
      )}

      {review && (
        <ReviewDialog
          key={currentTurnId + ":" + (review.kind === "tool" ? review.items[0].id : review.kind)}
          assistantMode={mode === "assistant"}
          turnId={currentTurnId}
          review={review}
          submitting={busy}
          onDecision={(decision) => void submitReview(decision)}
        />
      )}
    </div>
  );
}

import { AlertCircle, Menu, MessageSquare, Settings2, UserRound, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  ApiError,
  cancelTurn,
  createSession,
  getSession,
  getSessionTurn,
  getTurn,
  listSessions,
  resumeTurn,
  requestJson,
  startTurn,
} from "./api";
import { ChatView } from "./components/ChatView";
import { AssistantView } from "./components/AssistantView";
import { Settings } from "./components/Settings";
import { getSettings, type SettingsSnapshot } from "./settingsClient";
import { useAssistantListening } from "./hooks/useAssistantListening";
import "./assistant.css";
import { ReviewDialog, UnavailableTool } from "./components/ReviewDialog";
import { Sidebar } from "./components/Sidebar";
import { useVoice } from "./hooks/useVoice";
import type {
  ChatMessage,
  CompletedMessageEvent,
  ConversationEvent,
  ProgressEvent,
  ReviewDecision,
  ReviewItem,
  ReviewRequest,
  SessionSummary,
} from "./types";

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
  const [speakerReady, setSpeakerReady] = useState(false);
  const [readySession, setReadySession] = useState<string | null>(null);
  const [partial, setPartial] = useState("");
  const speechScripts = useRef(new Map<string,string>());
  const playbackText = (id: string, content: string) => speechScripts.current.get(id) ??
    (snapshot?.active?.text_lang && snapshot.active.text_lang === snapshot.active.reply_language ? content : "");
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [currentTurnId, setCurrentTurnId] = useState<string | null>(null);
  const [review, setReview] = useState<ReviewRequest | null>(null);
  const [skippedReview, setSkippedReview] = useState<{ session: string; items: ReviewItem[] } | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const streamControllerRef = useRef<AbortController | null>(null);
  const optimisticSequence = useRef(0);
  const voice = useVoice({
    initialAutoSpeak: snapshot?.active?.auto_speak === true,
    onTranscription: (text) =>
      setDraft((current) =>
        current.trim() ? `${current.trim()} ${text}` : text,
      ),
    onError: setError,
  });

  const activeSession = useMemo(
    () => sessions.find((session) => session.id === activeSessionId) ?? null,
    [activeSessionId, sessions],
  );
  const locked = busy || review !== null || voice.recording || voice.transcribing;

  useEffect(() => {
    setSpeakerReady(false);
    if (mode !== "assistant" || settingsOpen) return;
    const c = new AbortController();
    requestJson<{ready: boolean; enrolled: boolean}>("/voice/speaker/status", { signal: c.signal })
      .then(s => { if (!c.signal.aborted) setSpeakerReady(s.ready && s.enrolled); })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [mode, settingsOpen]);

  useEffect(() => {
    const controller = new AbortController();
    listSessions(controller.signal)
      .then((items) => {
        setSessions(items);
        setActiveSessionId((current) => current ?? items[0]?.id ?? null);
      })
      .catch((reason: unknown) => {
        if (!isAbortError(reason)) {
          setError(errorMessage(reason));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingSessions(false);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    setReadySession(null);
    speechScripts.current.clear();
    if (!activeSessionId) {
      setMessages([]);
      setReview(null);
      setCurrentTurnId(null);
      return;
    }

    const controller = new AbortController();
    setLoadingHistory(true);
    setMessages([]);
    setReview(null);
    setCurrentTurnId(null);

    const load = async () => {
      const detail = await getSession(activeSessionId, controller.signal);
      if (controller.signal.aborted) return;
      setMessages(detail.messages);

      let turn = await getSessionTurn(activeSessionId, controller.signal);
      if (controller.signal.aborted || !turn) return;
      if (turn.status === "awaiting_review" && turn.review) {
        setCurrentTurnId(turn.id);
        setReview(turn.review);
        return;
      }
      if (turn.status === "running" || turn.status === "cancelling") {
        setCurrentTurnId(turn.id);
        setBusy(true);
        setProgress("正在停止断开的对话");
        try {
          await cancelTurn(turn.id);
        } catch (reason) {
          // The phase may have completed between the snapshot and cancel request.
          if (!(reason instanceof ApiError && reason.status === 409)) throw reason;
        }
        // A provider call may finish after the browser reloads. Keep the composer
        // locked until cancellation settles instead of racing a new turn.
        while (turn.status === "running" || turn.status === "cancelling") {
          await new Promise((resolve) => window.setTimeout(resolve, 500));
          if (controller.signal.aborted) return;
          turn = await getTurn(turn.id, controller.signal);
        }
        const refreshed = await getSession(activeSessionId, controller.signal);
        if (controller.signal.aborted) return;
        setMessages(refreshed.messages);
        setBusy(false);
        setProgress(null);
        setCurrentTurnId(null);
      }
    };

    load().then(() => { if (!controller.signal.aborted) setReadySession(activeSessionId); })
      .catch((reason: unknown) => {
        if (!isAbortError(reason)) {
          setError(errorMessage(reason));
          setBusy(false);
          setProgress(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoadingHistory(false);
        }
      });
    return () => controller.abort();
  }, [activeSessionId]);

  const recoveringReview = review?.kind === "tool" && review.items.some(item => item.availability === "recovering");
  useEffect(() => {
    if (!recoveringReview || !currentTurnId || busy) return;
    const controller = new AbortController();
    let timer: number;
    const refresh = async () => {
      try {
        const turn = await getTurn(currentTurnId, controller.signal);
        if (controller.signal.aborted || turn.status !== "awaiting_review" || !turn.review) return;
        setReview(turn.review);
        if (turn.review.kind === "tool" && turn.review.items.some(it => it.availability === "recovering")) {
          timer = window.setTimeout(refresh, 750);
        }
      } catch (reason) {
        if (!controller.signal.aborted) setError(errorMessage(reason));
      }
    };
    timer = window.setTimeout(refresh, 750);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [recoveringReview, currentTurnId, activeSessionId, busy]);

  useEffect(
    () => () => {
      streamControllerRef.current?.abort();
    },
    [],
  );

  const refreshSessions = async () => {
    try {
      setSessions(await listSessions());
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  const handleCreateSession = async () => {
    if (locked) {
      return;
    }
    setError(null);
    try {
      const session = await createSession();
      setSessions((current) => [
        session,
        ...current.filter((item) => item.id !== session.id),
      ]);
      setActiveSessionId(session.id);
      setSidebarOpen(false);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  const handleSelectSession = (sessionId: string) => {
    if (locked || sessionId === activeSessionId) {
      setSidebarOpen(false);
      return;
    }
    setActiveSessionId(sessionId);
    setSidebarOpen(false);
    setError(null);
  };

  const rememberTurn = (turnId: string) => {
    setCurrentTurnId(turnId);
  };

  const clearTurn = () => {
    setCurrentTurnId(null);
  };

  const handleConversationEvent = (event: ConversationEvent) => {
    switch (event.type) {
      case "turn.started":
        setSkippedReview(null);
        setProgress("正在理解你的问题");
        break;
      case "turn.resumed":
        if (review?.kind === "tool" && activeSessionId) {
          const items = review.items.filter(it => it.unavailable_reason);
          if (items.length) setSkippedReview({ session: activeSessionId, items });
        }
        setReview(null);
        setProgress("正在继续处理");
        break;
      case "turn.progress": {
        const data = event.data as unknown as ProgressEvent;
        setProgress(data.message);
        break;
      }
      case "message.completed": {
        const data = event.data as unknown as CompletedMessageEvent;
        setMessages((current) =>
          current.some((message) => message.id === data.message.id)
            ? current
            : [...current, data.message],
        );
        if (data.message.role === "assistant") {
          if (data.speech_text?.trim()) speechScripts.current.set(data.message.id, data.speech_text);
          const script = playbackText(data.message.id, data.message.content);
          if (script) voice.speakAutomatically(data.message.id, script);
        }
        break;
      }
      case "review.required": {
        const nextReview = event.data as unknown as ReviewRequest;
        setReview(nextReview);
        setProgress(null);
        break;
      }
      case "turn.failed":
        setError(String(event.data.message || "本轮对话未能完成。"));
        setReview(null);
        setProgress(null);
        clearTurn();
        break;
      case "turn.cancelled":
        setReview(null);
        setProgress(null);
        clearTurn();
        break;
      case "turn.completed":
        setReview(null);
        setProgress(null);
        clearTurn();
        break;
      default:
        break;
    }
  };

  const runStream = async (
    operation: (signal: AbortSignal) => Promise<void>,
    sessionId: string,
  ): Promise<boolean> => {
    const controller = new AbortController();
    streamControllerRef.current = controller;
    setBusy(true);
    setError(null);
    try {
      await operation(controller.signal);
      return true;
    } catch (reason) {
      if (!isAbortError(reason)) {
        setError(errorMessage(reason));
        setProgress(null);
      }
      return false;
    } finally {
      if (streamControllerRef.current === controller) {
        streamControllerRef.current = null;
      }
      // Reconcile optimistic messages and stable ids with the committed checkpoint.
      try {
        const detail = await getSession(sessionId);
        setMessages(detail.messages);
        await refreshSessions();
      } catch (reason) {
        setError(errorMessage(reason));
      } finally {
        setBusy(false);
      }
    }
  };

  const handleSubmit = async (text = draft) => {
    const message = text.trim();
    const sessionId = activeSessionId;
    if (!message || !sessionId || locked || loadingHistory || streamControllerRef.current) {
      return;
    }

    const optimisticId = `local-${++optimisticSequence.current}`;
    setMessages((current) => [
      ...current,
      { id: optimisticId, role: "user", content: message },
    ]);
    setDraft("");
    let opened = false;
    const succeeded = await runStream((signal) =>
      startTurn(
        sessionId,
        message,
        (turnId) => {
          opened = true;
          rememberTurn(turnId);
        },
        handleConversationEvent,
        signal,
      ),
      sessionId,
    );
    if (!succeeded && !opened) {
      setMessages((current) =>
        current.filter((item) => item.id !== optimisticId),
      );
      setDraft(message);
    }
  };

  const handleCancel = async () => {
    if (!currentTurnId) {
      return;
    }
    setProgress("正在停止");
    try {
      await cancelTurn(currentTurnId);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  const submitReview = async (decision: ReviewDecision) => {
    const turnId = currentTurnId;
    const sessionId = activeSessionId;
    if (!turnId || !sessionId || !review || busy) {
      return;
    }
    await runStream((signal) =>
      resumeTurn(
        turnId,
        decision,
        (activeTurnId) => rememberTurn(activeTurnId),
        handleConversationEvent,
        signal,
      ),
      sessionId,
    );
  };

  const listeningAllowed = mode === "assistant" && !settingsOpen && speakerReady &&
    !!activeSessionId && readySession === activeSessionId && !loadingSessions && !loadingHistory &&
    !busy && !voice.recording && !voice.transcribing && !voice.speakingId && !voice.speechLoadingId;
  useAssistantListening(listeningAllowed && !review, setPartial, text => {
    setPartial(""); void handleSubmit(text);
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
        draft={draft} partial={partial} onDraft={text => {setPartial(""); setDraft(text);}}
        onSend={() => { if (!partial) void handleSubmit(); }}
        onCancel={() => void handleCancel()} onCreate={() => void handleCreateSession()}
      /> : <ChatView
        sessionTitle={activeSession?.title || "HumanChat"}
        hasSession={activeSession !== null}
        messages={messages}
        loadingHistory={loadingSessions || loadingHistory}
        busy={busy}
        progress={progress}
        draft={draft}
        onDraftChange={setDraft}
        onOpenSidebar={() => setSidebarOpen(true)}
        onCreateSession={() => void handleCreateSession()}
        onSubmit={() => void handleSubmit()}
        onCancel={() => void handleCancel()}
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
          listeningAllowed={listeningAllowed}
          review={review}
          submitting={busy}
          onDecision={(decision) => void submitReview(decision)}
        />
      )}
    </div>
  );
}

function errorMessage(reason: unknown): string {
  return reason instanceof Error ? reason.message : "请求未能完成，请稍后重试。";
}

function isAbortError(reason: unknown): boolean {
  return reason instanceof DOMException && reason.name === "AbortError";
}

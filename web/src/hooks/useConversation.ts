import { useEffect, useRef, useState } from "react";
import { useRunningReviews } from "./useRunningReviews";

import {
  ApiError, cancelTurn, errorMessage, getSession, getSessionTurn, getTurn,
  isAbortError, resumeTurn, startTurn,
} from "../api";
import type {
  ChatMessage, CompletedMessageEvent, ConversationEvent, ReviewDecision, ReviewItem, ReviewRequest,
} from "../types";

interface ConversationOptions {
  activeSessionId: string | null;
  inputBlocked: boolean;
  refreshSessions: () => Promise<void>;
  setError: (message: string | null) => void;
  setDraft: (message: string) => void;
  onReply: (reply: CompletedMessageEvent) => void;
}

export function useConversation({
  activeSessionId, inputBlocked, refreshSessions, setError, setDraft, onReply,
}: ConversationOptions) {
  const [readySession, setReadySession] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [busy, setBusy] = useState(false);
  const [workspaceUnavailable, setWorkspaceUnavailable] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [currentTurnId, setCurrentTurnId] = useState<string | null>(null);
  const runningReviews = useRunningReviews(activeSessionId);
  const [review, setReview] = useState<ReviewRequest | null>(null);
  const [skippedReview, setSkippedReview] = useState<{ session: string; items: ReviewItem[] } | null>(null);
  const streamControllerRef = useRef<AbortController | null>(null);
  const optimisticSequence = useRef(0);
  const locked = busy || review !== null || inputBlocked;

  useEffect(() => {
    setReadySession(null);
    setWorkspaceUnavailable(false);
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
  }, [activeSessionId, setError]);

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
  }, [recoveringReview, currentTurnId, activeSessionId, busy, setError]);

  useEffect(
    () => () => {
      streamControllerRef.current?.abort();
    },
    [],
  );

  const openTurn = (id: string) => {
    setCurrentTurnId(id);
    runningReviews.start(id);
  };

  const handleConversationEvent = (event: ConversationEvent, unsent?: string) => {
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
        setProgress(event.data.message);
        break;
      }
      case "message.completed": {
        const { data } = event;
        setMessages((current) =>
          current.some((message) => message.id === data.message.id)
            ? current
            : [...current, data.message],
        );
        if (data.message.role === "assistant") onReply(data);
        break;
      }
      case "review.updated":
        runningReviews.update(event.data);
        break;
      case "review.required": {
        runningReviews.close();
        setReview(event.data);
        setProgress(null);
        break;
      }
      case "turn.failed":
      case "turn.cancelled":
      case "turn.completed":
        runningReviews.close();
        if (event.type === "turn.failed") {
          if (event.data.code === "workspace_unavailable") {
            setWorkspaceUnavailable(true);
            if (unsent !== undefined) setDraft(unsent);
          }
          setError(event.data.message || "本轮对话未能完成。");
        }
        setReview(null);
        setProgress(null);
        setCurrentTurnId(null);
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
        runningReviews.close();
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

  const submit = async (text: string) => {
    const message = text.trim();
    const sessionId = activeSessionId;
    if (!message || !sessionId || locked || workspaceUnavailable || loadingHistory || streamControllerRef.current) {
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
          openTurn(turnId);
        },
        event => handleConversationEvent(event, text),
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

  const cancel = async () => {
    if (!currentTurnId) {
      return;
    }
    const stream = streamControllerRef.current;
    runningReviews.pause(currentTurnId);
    setProgress("正在停止");
    try {
      await cancelTurn(currentTurnId, AbortSignal.timeout(15000));
      if (streamControllerRef.current === stream) runningReviews.close();
    } catch (reason) {
      if (streamControllerRef.current !== stream) return;
      setError(errorMessage(reason));
      try {
        const turn = await getTurn(currentTurnId, stream?.signal);
        if (streamControllerRef.current !== stream) return;
        if (turn.status === "running") {
          runningReviews.restore(currentTurnId);
          setProgress(progress);
        } else {
          runningReviews.close();
        }
      } catch (queryError) {
        if (streamControllerRef.current === stream) setError(errorMessage(queryError));
      }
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
        openTurn,
        handleConversationEvent,
        signal,
      ),
      sessionId,
    );
  };

  return {
    messages, review, skippedReview, currentTurnId, progress, busy, locked, loadingHistory,
    workspaceUnavailable, runningReviews,
    sessionReady: !!activeSessionId && readySession === activeSessionId,
    submit, cancel, submitReview,
  };
}

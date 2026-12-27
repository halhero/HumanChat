import { useEffect, useMemo, useState } from "react";

import { createSession, errorMessage, isAbortError, listSessions } from "../api";
import type { SessionSummary } from "../types";

export function useSessions(setError: (message: string | null) => void) {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const activeSession = useMemo(
    () => sessions.find((session) => session.id === activeSessionId) ?? null,
    [activeSessionId, sessions],
  );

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
  }, [setError]);

  const refreshSessions = async () => {
    try {
      setSessions(await listSessions());
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  const createAndSelect = async () => {
    setLoadingSessions(true);
    setError(null);
    try {
      const session = await createSession();
      setSessions((current) => [
        session,
        ...current.filter((item) => item.id !== session.id),
      ]);
      setActiveSessionId(session.id);
      return true;
    } catch (reason) {
      setError(errorMessage(reason));
      return false;
    } finally {
      setLoadingSessions(false);
    }
  };

  return {
    sessions, activeSession, activeSessionId, loadingSessions,
    refreshSessions, createAndSelect, selectSession: setActiveSessionId,
  };
}

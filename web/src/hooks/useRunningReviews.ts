import { useEffect, useRef, useState } from "react";

import { ApiError, errorMessage, submitItemDecision } from "../api";
import type { ItemDecision, PendingItem, ReviewSnapshot } from "../types";

interface Card {
  item: PendingItem;
  draft: string;
  sending?: ItemDecision;
  error?: string;
  retry?: ItemDecision;
}

interface Queue {
  cards: Card[];
  selected?: string;
}

function reconcile(previous: Queue, items: PendingItem[]): Queue {
  const old = new Map(previous.cards.map(card => [card.item.item_id, card]));
  const cards = items.map(item => ({ draft: "", ...old.get(item.item_id), item }));
  const before = new Set<string>();
  for (const { item } of previous.cards) {
    if (item.item_id === previous.selected) break;
    before.add(item.item_id);
  }
  // New arrivals follow all existing items in registration order.
  const selected = items.find(item => !before.has(item.item_id)) ?? items.at(-1);
  return { cards, selected: selected?.item_id };
}

interface ReviewStream {
  turnId: string;
  requests: AbortController;
  // Last SSE kinds survive an earlier HTTP removal just long enough to identify expiry.
  kinds: Map<string, PendingItem["kind"]>;
}

export function useRunningReviews(sessionId: string | null) {
  const stream = useRef<ReviewStream | null>(null);
  const [queue, setQueue] = useState<Queue>({ cards: [] });
  const [stopping, setStopping] = useState(false);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    setNotice("");
    return () => stream.current?.requests.abort();
  }, [sessionId]);

  function close() {
    stream.current?.requests.abort();
    stream.current = null;
    setQueue({ cards: [] });
    setStopping(false);
  }

  function start(turnId: string) {
    close();
    setNotice("");
    stream.current = { turnId, requests: new AbortController(), kinds: new Map() };
  }

  function update(snapshot: ReviewSnapshot) {
    const active = stream.current;
    if (!active || snapshot.turn_id !== active.turnId) return;
    if (snapshot.expired_item_id && !active.requests.signal.aborted) {
      const kind = active.kinds.get(snapshot.expired_item_id);
      if (kind === "tool") setNotice(prev => prev + "审批已超时，本次工具调用未执行。");
      if (kind === "user_input") setNotice(prev => prev + "提问已超时，未收到回答。");
    }
    active.kinds = new Map(snapshot.items.map(item => [item.item_id, item.kind]));
    setQueue(previous => reconcile(previous, snapshot.items));
  }

  function change(id: string, patch: Partial<Card>) {
    setQueue(previous => ({ ...previous, cards: previous.cards.map(card =>
      card.item.item_id === id ? { ...card, ...patch } : card) }));
  }

  function remove(id: string) {
    setQueue(previous => reconcile(previous, previous.cards.filter(c => c.item.item_id !== id).map(c => c.item)));
  }

  const index = queue.cards.findIndex(c => c.item.item_id === queue.selected);
  const current = stopping ? undefined : queue.cards[index];

  async function submit(decision: ItemDecision) {
    const active = stream.current;
    if (!active || !current || current.sending || active.requests.signal.aborted) return;
    const id = current.item.item_id;
    const lifetime = active.requests.signal;
    const timeout = AbortSignal.timeout(15000);
    change(id, { sending: decision, error: undefined });
    try {
      const result = await submitItemDecision(active.turnId, id, decision, AbortSignal.any([lifetime, timeout]));
      if (lifetime.aborted) return;
      if (result.decision_accepted) remove(id);
      else change(id, { sending: undefined, error: "提交结果未确认", retry: decision });
    } catch (reason) {
      if (lifetime.aborted) return;
      if (reason instanceof ApiError && reason.status === 404 && reason.code === "review_not_pending") {
        remove(id);
        return;
      }
      const invalid = reason instanceof ApiError && reason.status === 400 && reason.code === "invalid_review_decision";
      change(id, { sending: undefined, error: timeout.aborted ? "提交结果未确认" : errorMessage(reason),
        retry: invalid ? undefined : decision });
    }
  }

  function pause(turnId: string) {
    const active = stream.current;
    if (!active || active.turnId !== turnId) return;
    active.requests.abort();
    setStopping(true);
    setNotice("");
    setQueue(previous => ({ ...previous, cards: previous.cards.map(({ item, draft, sending, retry }) =>
      ({ item, draft, retry: sending ?? retry })) }));
  }

  function restore(turnId: string) {
    const active = stream.current;
    if (!active || active.turnId !== turnId) return;
    active.requests = new AbortController();
    setStopping(false);
  }

  return {
    start, close, update, pause, restore, current, index, count: queue.cards.length, notice, submit,
    move: (to: number) => setQueue(prev => ({ ...prev, selected: prev.cards[to]?.item.item_id ?? prev.selected })),
    draft: (value: string) => current && change(current.item.item_id, { draft: value }),
  };
}

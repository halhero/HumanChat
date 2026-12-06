import {
  Check,
  MessageSquareText,
  Send,
  ShieldAlert,
  X,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

import { useAssistantListening } from "../hooks/useAssistantListening";
import type { ReviewDecision, ReviewItem, ReviewRequest, ToolItemDecision, ToolReviewRequest } from "../types";

interface ReviewDialogProps {
  review: ReviewRequest;
  assistantMode: boolean;
  turnId: string | null;
  listeningAllowed: boolean;
  submitting: boolean;
  onDecision: (decision: ReviewDecision) => void;
}

export function ReviewDialog({
  review,
  assistantMode, turnId, listeningAllowed,
  submitting,
  onDecision,
}: ReviewDialogProps) {
  const [message, setMessage] = useState("");
  const [restoringBatch] = useState(() => review.kind === "tool" &&
    review.items.some(item => item.availability && item.availability !== "ready"));
  const normalizedMessage = message.trim();

  useEffect(() => setMessage(""), [review]);

  if (review.kind === "tool") {
    if (review.items.some(it => it.availability === "unknown")) return <DialogFrame
      icon={<ShieldAlert size={20}/>} title={review.title} description="旧审批未记录原工具来源，暂不能恢复执行。">
      {review.items.map(it => <div className="review-item" key={it.id}><strong>{it.title}</strong>
        <pre>{JSON.stringify(it.details, null, 2)}</pre></div>)}
    </DialogFrame>;
    if ((assistantMode || restoringBatch) && turnId) return <ItemSequence key={turnId + review.items[0].id}
      review={review} turnId={turnId} submitting={submitting} listeningAllowed={listeningAllowed}
      onDecision={onDecision}/>;
    return (
      <DialogFrame
        icon={<ShieldAlert size={20} aria-hidden="true" />}
        title={review.title}
        description={review.description}
      >
        <div className="review-list">
          {review.items.map((item) => (
            <div className="review-item" key={item.id}>
              <div>
                <strong>{item.title}</strong>
                {item.description && <p>{item.description}</p>}
              </div>
              {item.details && (
                <pre>{JSON.stringify(item.details, null, 2)}</pre>
              )}
            </div>
          ))}
        </div>
        <div className="review-dialog__actions">
          <button
            className="secondary-button"
            type="button"
            onClick={() => onDecision({ decision: "reject" })}
            disabled={submitting}
          >
            <X size={17} aria-hidden="true" />
            拒绝
          </button>
          <button
            className="primary-button"
            type="button"
            onClick={() => onDecision({ decision: "approve" })}
            disabled={submitting}
          >
            <Check size={17} aria-hidden="true" />
            确认
          </button>
        </div>
      </DialogFrame>
    );
  }

  if (review.kind === "user_input") {
    return (
      <DialogFrame
        icon={<MessageSquareText size={20} aria-hidden="true" />}
        title="需要你补充信息"
        description={review.question}
      >
        <label className="review-dialog__input">
          <span>你的回答</span>
          <textarea
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            rows={4}
            autoFocus
          />
        </label>
        <div className="review-dialog__actions">
          <button
            className="secondary-button"
            type="button"
            onClick={() => onDecision({ decision: "stop" })}
            disabled={submitting}
          >
            <X size={17} aria-hidden="true" />
            停止
          </button>
          <button
            className="primary-button"
            type="button"
            onClick={() =>
              onDecision({ decision: "respond", message: normalizedMessage })
            }
            disabled={submitting || !normalizedMessage}
          >
            <Send size={17} aria-hidden="true" />
            提交
          </button>
        </div>
      </DialogFrame>
    );
  }
}

function ItemSequence({ review, turnId, submitting, listeningAllowed, onDecision }: {
  review: ToolReviewRequest; turnId: string; submitting: boolean; listeningAllowed: boolean;
  onDecision: (decision: ReviewDecision) => void;
}) {
  const [choices, setChoices] = useState<ToolItemDecision[]>([]);
  const settled = review.items.flatMap(it => {
    const choice = choices.find(c => c.id === it.id);
    return choice ? [choice] : it.availability === "unavailable" ? [{ id: it.id, decision: "unavailable" as const }] : [];
  });
  const item = review.items.find(it => !settled.some(c => c.id === it.id));
  const sent = useRef(false);
  useEffect(() => {
    if (!item && !sent.current && !submitting) {
      sent.current = true;
      onDecision({ items: settled });
    }
  }, [item, submitting, settled, onDecision]);
  return <DialogFrame icon={<ShieldAlert size={20}/>} title={review.title}
    description={item ? `第 ${review.items.indexOf(item) + 1} / ${review.items.length} 项` : "本批审核已齐全"}>
    {review.items.filter(it => it.availability === "unavailable").map(it =>
      <p key={it.id}>{it.title}：工具不可用，未执行。</p>)}
    {item ? <CurrentTool key={item.id} item={item} turnId={turnId} submitting={submitting}
      listen={listeningAllowed && !submitting} choose={decision => setChoices([...choices, { id: item.id, decision }])}/>
      : sent.current && !submitting
        ? <button type="button" onClick={() => onDecision({ items: settled })}>重新提交整批决定</button>
        : <p role="status">正在提交整批决定</p>}
  </DialogFrame>;
}

function CurrentTool({ item, turnId, submitting, listen, choose }: {
  item: ReviewItem; turnId: string; submitting: boolean; listen: boolean;
  choose: (choice: "approve" | "reject") => void;
}) {
  const decided = useRef(false);
  const [feedback, setFeedback] = useState("");
  // A failed HTTP submission leaves this same item visible for a manual decision.
  useEffect(() => { if (!submitting) decided.current = false; }, [submitting]);
  const decide = (decision: "approve" | "reject") => {
    if (decided.current || submitting || (decision === "approve" && item.availability === "recovering")) return;
    decided.current = true;
    choose(decision);
  };
  useAssistantListening(listen, setFeedback, s => decide(s === "approve" ? "approve" : "reject"),
    setFeedback, item.id, { turnId, itemId: item.id });
  return <>
    <div className="review-item"><strong>{item.title}</strong>
      <p>{item.description}</p>{item.details && <pre>{JSON.stringify(item.details, null, 2)}</pre>}</div>
    {item.availability === "recovering" && <p role="status">正在恢复原工具，可先拒绝。</p>}
    {feedback && <p role="status">{feedback}</p>}
    <div className="review-dialog__actions">
      <button className="secondary-button" disabled={submitting} onClick={() => decide("reject")}><X size={17}/>拒绝</button>
      <button className="primary-button" disabled={submitting || item.availability === "recovering"} onClick={() => decide("approve")}><Check size={17}/>同意</button>
    </div>
  </>;
}

interface DialogFrameProps {
  icon: ReactNode;
  title: string;
  description: string;
  children: ReactNode;
}

function DialogFrame({
  icon,
  title,
  description,
  children,
}: DialogFrameProps) {
  return (
    <div className="dialog-backdrop">
      <section
        className="review-dialog"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="review-title"
        aria-describedby="review-description"
      >
        <div className="review-dialog__heading">
          <span className="review-dialog__icon">{icon}</span>
          <div>
            <h2 id="review-title">{title}</h2>
            <p id="review-description">{description}</p>
          </div>
        </div>
        {children}
      </section>
    </div>
  );
}

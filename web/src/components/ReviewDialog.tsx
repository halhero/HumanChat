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
  const normalizedMessage = message.trim();

  useEffect(() => setMessage(""), [review]);

  if (review.kind === "tool") {
    if (assistantMode && turnId) return <ItemSequence key={turnId + review.items[0].id}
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
  const item = review.items[choices.length];
  return <DialogFrame icon={<ShieldAlert size={20}/>} title={review.title}
    description={`第 ${choices.length + 1} / ${review.items.length} 项`}>
    <CurrentTool key={item.id} item={item} turnId={turnId} submitting={submitting}
      listen={listeningAllowed && !submitting} choose={decision => {
        const next = [...choices, { id: item.id, decision }];
        if (next.length === review.items.length) onDecision({ items: next });
        else setChoices(next);
      }}/>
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
    if (decided.current || submitting) return;
    decided.current = true;
    choose(decision);
  };
  useAssistantListening(listen, setFeedback, s => decide(s === "approve" ? "approve" : "reject"),
    setFeedback, item.id, { turnId, itemId: item.id });
  return <>
    <div className="review-item"><strong>{item.title}</strong>
      <p>{item.description}</p>{item.details && <pre>{JSON.stringify(item.details, null, 2)}</pre>}</div>
    {feedback && <p role="status">{feedback}</p>}
    <div className="review-dialog__actions">
      <button className="secondary-button" disabled={submitting} onClick={() => decide("reject")}><X size={17}/>拒绝</button>
      <button className="primary-button" disabled={submitting} onClick={() => decide("approve")}><Check size={17}/>同意</button>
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

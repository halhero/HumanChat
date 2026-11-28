import {
  Check,
  MessageSquareText,
  Send,
  ShieldAlert,
  X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import type { ReviewDecision, ReviewRequest } from "../types";

interface ReviewDialogProps {
  review: ReviewRequest;
  submitting: boolean;
  onDecision: (decision: ReviewDecision) => void;
}

export function ReviewDialog({
  review,
  submitting,
  onDecision,
}: ReviewDialogProps) {
  const [message, setMessage] = useState("");
  const normalizedMessage = message.trim();

  useEffect(() => setMessage(""), [review]);

  if (review.kind === "tool") {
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

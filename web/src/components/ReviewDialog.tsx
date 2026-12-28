import {
  Check,
  ChevronLeft,
  ChevronRight,
  MessageSquareText,
  RotateCw,
  Send,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import type { useRunningReviews } from "../hooks/useRunningReviews";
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

export function RunningReviewDialog({ reviews, onStop }: {
  reviews: ReturnType<typeof useRunningReviews>;
  onStop: () => void;
}) {
  const { current, notice, count, index, move, submit } = reviews;
  if (!current) return notice ? <p className="review-notice" role="status">{notice}</p> : null;
  const { item, draft, retry, error } = current;
  const sending = !!current.sending;
  const question = item.kind === "user_input";
  return <DialogFrame
    icon={question ? <MessageSquareText size={20}/> : <ShieldAlert size={20}/>}
    title={question ? "需要你的回答" : item.title}
    description={question ? item.question : "本次工具调用"}
  >
    <div className="review-navigation">
      <button type="button" title="停止任务" aria-label="停止任务" onClick={onStop}><Square size={16}/></button>
      {count > 1 && <nav aria-label="待处理项">
        <button type="button" aria-label="上一项" title="上一项" disabled={!index} onClick={() => move(index - 1)}>
          <ChevronLeft size={18}/>
        </button>
        <span>{index + 1} / {count}</span>
        <button type="button" aria-label="下一项" title="下一项" disabled={index === count - 1} onClick={() => move(index + 1)}>
          <ChevronRight size={18}/>
        </button>
      </nav>}
    </div>
    {question ? <label className="review-dialog__input">回答
      <textarea key={item.item_id} value={draft} disabled={sending || !!retry}
        onChange={event => reviews.draft(event.target.value)} />
    </label> : <dl className="review-fields">
      {item.details.map(({ label, value }, i) => <div key={i}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>}
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert" className="review-error">{error}</p>}
    <div className="review-dialog__actions">
      {retry ? <button className="primary-button" disabled={sending} onClick={() => void submit(retry)}>
        <RotateCw size={16}/>重试原决定
      </button> : <>
        <button className="secondary-button" disabled={sending}
          onClick={() => void submit({ decision: question ? "decline" : "reject" })}>
          <X size={16}/>{question ? "拒绝回答" : "拒绝"}
        </button>
        <button className="primary-button" disabled={sending || (question && !draft.trim())}
          onClick={() => void submit(question ? { decision: "respond", message: draft } : { decision: "approve" })}>
          {question ? <Send size={16}/> : <Check size={16}/>}{question ? "回答" : "批准"}
        </button>
      </>}
    </div>
  </DialogFrame>;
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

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
import { useEffect, useRef, useState, type ReactNode } from "react";

import type { useRunningReviews } from "../hooks/useRunningReviews";
import type { ReviewDecision, ReviewItem, ReviewRequest, ToolItemDecision, ToolReviewRequest } from "../types";

interface ReviewDialogProps {
  review: ReviewRequest;
  assistantMode: boolean;
  turnId: string | null;
  submitting: boolean;
  onDecision: (decision: ReviewDecision) => void;
}

export function ReviewDialog({
  review,
  assistantMode, turnId,
  submitting,
  onDecision,
}: ReviewDialogProps) {
  const [message, setMessage] = useState("");
  const [restoringBatch] = useState(() => review.kind === "tool" &&
    review.items.some(item => item.availability && item.availability !== "ready"));
  const normalizedMessage = message.trim();

  useEffect(() => setMessage(""), [review]);

  if (review.kind === "tool") {
    if ((assistantMode || restoringBatch) && turnId) return <ItemSequence key={turnId + review.items[0].id}
      review={review} submitting={submitting}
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

function ItemSequence({ review, submitting, onDecision }: {
  review: ToolReviewRequest; submitting: boolean;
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
    {review.items.filter(it => it.availability === "unavailable").map(it => <UnavailableTool key={it.id} item={it}/>)}
    {item ? <CurrentTool key={item.id} item={item} submitting={submitting}
      choose={decision => setChoices([...choices, { id: item.id, decision }])}/>
      : sent.current && !submitting
        ? <button type="button" onClick={() => onDecision({ items: settled })}>重新提交整批决定</button>
        : <p role="status">正在提交整批决定</p>}
  </DialogFrame>;
}

export function UnavailableTool({ item }: { item: ReviewItem }) {
  return <div className="review-item"><strong>{item.title}</strong>
    <p>工具不可用，未执行。{item.unavailable_reason}</p>
    {item.details && <pre>{JSON.stringify(item.details, null, 2)}</pre>}
  </div>;
}

function CurrentTool({ item, submitting, choose }: {
  item: ReviewItem; submitting: boolean;
  choose: (choice: "approve" | "reject") => void;
}) {
  const decided = useRef(false);
  const decide = (decision: "approve" | "reject") => {
    if (decided.current || submitting || (decision === "approve" && item.availability === "recovering")) return;
    decided.current = true;
    choose(decision);
  };
  return <>
    <div className="review-item"><strong>{item.title}</strong>
      <p>{item.description}</p>{item.details && <pre>{JSON.stringify(item.details, null, 2)}</pre>}</div>
    {item.availability === "recovering" && <p role="status">正在恢复原工具，可先拒绝。</p>}
    <div className="review-dialog__actions">
      <button className="secondary-button" disabled={submitting} onClick={() => decide("reject")}><X size={17}/>拒绝</button>
      <button className="primary-button" disabled={submitting || item.availability === "recovering"} onClick={() => decide("approve")}><Check size={17}/>同意</button>
    </div>
  </>;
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

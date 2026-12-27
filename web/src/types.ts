export interface SessionSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
}

export interface SessionDetail extends SessionSummary {
  messages: ChatMessage[];
}

export interface ReviewItem {
  id: string;
  title: string;
  description?: string;
  details?: Record<string, unknown>;
  availability?: "ready" | "recovering" | "unavailable";
  unavailable_reason?: string;
}

export interface ToolReviewRequest {
  kind: "tool";
  title: string;
  description: string;
  items: ReviewItem[];
}

export interface UserInputReviewRequest {
  kind: "user_input";
  question: string;
}

export type ReviewRequest = ToolReviewRequest | UserInputReviewRequest;

export type PendingItem =
  | { item_id: string; kind: "tool"; title: string; details: { label: string; value: string }[] }
  | { item_id: string; kind: "user_input"; question: string };

export interface ReviewSnapshot {
  turn_id: string;
  items: PendingItem[];
  expired_item_id?: string;
}

export type ItemDecision =
  | { decision: "approve" | "reject" | "decline" }
  | { decision: "respond"; message: string };

export type ToolItemDecision = { id: string; decision: "approve" | "reject" | "unavailable" };
export type ReviewDecision = { items: ToolItemDecision[] } | {
  decision:
    | "approve"
    | "reject"
    | "respond"
    | "stop";
  message?: string;
};

export type TurnStatus =
  | "running"
  | "awaiting_review"
  | "cancelling"
  | "cancelled"
  | "completed"
  | "failed";

export interface TurnSnapshot {
  id: string;
  session_id: string;
  status: TurnStatus;
  review: ReviewRequest | null;
}

export type ConversationEvent =
  | { type: "turn.started" | "turn.resumed"; data: { turn_id: string; session_id: string } }
  | { type: "turn.progress"; data: ProgressEvent }
  | { type: "message.completed"; data: CompletedMessageEvent }
  | { type: "review.required"; data: ReviewRequest & { turn_id: string } }
  | { type: "review.updated"; data: ReviewSnapshot }
  | { type: "turn.cancelled" | "turn.completed"; data: { turn_id: string } }
  | { type: "turn.failed"; data: { turn_id: string; message: string; code?: "workspace_unavailable" } }
  | { type: "heartbeat"; data: { time: string } };

export interface CompletedMessageEvent {
  message: ChatMessage;
  speech_text?: string;
}

export interface ProgressEvent {
  stage: string;
  message: string;
}

export interface VoiceCapabilities {
  stt_enabled: boolean;
  tts_enabled: boolean;
  tts_available: boolean;
  tts_auto_start: boolean;
  max_audio_bytes: number;
}

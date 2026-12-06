import type { KeyboardEvent } from "react";

export const MESSAGE_MAX_LENGTH = 20_000;

export function submitOnEnter(event: KeyboardEvent<HTMLTextAreaElement>, send: () => void) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    send();
  }
}

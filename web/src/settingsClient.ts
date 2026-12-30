import { API_BASE, requestJson, responseError } from "./api";

export type SettingsEdits = Record<string, string | boolean>;
export type ModelTest = "chat" | "stt" | "tts";
export interface SettingsSnapshot {
  running: boolean;
  values: SettingsEdits;
  configured_keys: { openai_api_key: boolean; stt_api_key: boolean };
  environment_fields: string[];
  active: { avatar: string; auto_speak: boolean; reply_language: string; text_lang: string } | null;
}

export interface McpStartup {
  enabled: boolean;
  services: Array<{
    name: string;
    status: "disabled" | "starting" | "success" | "failed";
    reason: string | null;
  }>;
}

export const getMcpStartup = (signal: AbortSignal) =>
  requestJson<McpStartup>("/settings/mcp-status", { signal });

export async function getSettings(signal: AbortSignal): Promise<SettingsSnapshot | "remote"> {
  const res = await fetch(API_BASE + "/settings", { signal });
  if (res.ok) return res.json();
  if (res.status === 403 && (await res.clone().json().catch(() => null))?.error?.code === "local_only") {
    const health = await fetch(API_BASE + "/health", { signal });
    if (health.ok) return "remote";
    if (health.status === 503 && (await health.clone().json().catch(() => null))?.error?.code === "startup_required")
      throw new Error("请先在运行 HumanChat 的电脑上确认配置并启动，然后重新读取。");
    throw await responseError(health);
  }
  throw await responseError(res);
}

export async function applySettings(edits: SettingsEdits, start: boolean) {
  return requestJson<SettingsSnapshot>(start ? "/settings/start" : "/settings",
    { method: start ? "POST" : "PATCH", body: JSON.stringify(edits) });
}

export const testSettings = (model: ModelTest, edits: SettingsEdits) =>
  requestJson<{ message?: string }>(`/settings/test/${model}`, { method: "POST", body: JSON.stringify(edits) });

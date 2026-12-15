import type { BaseMessage } from "@langchain/core/messages";

/** 后端 State 的形状（与 Python 端 create_agent 默认 state 对齐） */
export interface AgentState {
  messages: BaseMessage[];
}

export const TOOL_LABELS: Record<string, string> = {
  get_weather: "天气查询",
  search_flights: "航班搜索",
  book_flight: "机票预订",
};

export const TOOL_ICONS: Record<string, string> = {
  get_weather: "☁️",
  search_flights: "✈️",
  book_flight: "🎫",
};

/**
 * 消息内容可能是字符串，也可能是 content block 数组，
 * 这里统一拍平成纯文本，供 Markdown 渲染。
 */
export function getMessageText(message: BaseMessage): string {
  const content = message.content as unknown;
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((block) => {
        if (typeof block === "string") return block;
        if (block && typeof block === "object" && "text" in block) {
          const text = (block as { text?: unknown }).text;
          return typeof text === "string" ? text : "";
        }
        return "";
      })
      .join("");
  }
  return "";
}

export function isHuman(message: BaseMessage): boolean {
  return message.type === "human" || (message as { role?: string }).role === "user";
}

export function isAI(message: BaseMessage): boolean {
  return message.type === "ai";
}

export function formatTime(ts: number): string {
  const d = new Date(ts);
  const now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  return sameDay
    ? `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`
    : `${d.getMonth() + 1}/${d.getDate()}`;
}

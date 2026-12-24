"use client";

import { useState } from "react";
import type { AssembledToolCall } from "@langchain/react";
import { Markdown } from "@/components/Markdown";
import { TOOL_ICONS, TOOL_LABELS } from "@/lib/agent";

const STATUS_STYLE: Record<string, { label: string; className: string; dot: string }> = {
  running: { label: "执行中", className: "bg-blue-50 text-blue-700 border-blue-200", dot: "bg-blue-500 animate-pulse" },
  finished: { label: "已完成", className: "bg-emerald-50 text-emerald-700 border-emerald-200", dot: "bg-emerald-500" },
  error: { label: "失败", className: "bg-rose-50 text-rose-700 border-rose-200", dot: "bg-rose-500" },
};

function renderValue(value: unknown): string {
  if (value == null) return "";
  if (typeof value === "string") return value;
  try {
    return "```json\n" + JSON.stringify(value, null, 2) + "\n```";
  } catch {
    return String(value);
  }
}

export function ToolCallCard({ call }: { call: AssembledToolCall }) {
  const [open, setOpen] = useState(true);
  const style = STATUS_STYLE[call.status] ?? STATUS_STYLE.running;
  const args = (call.args ?? {}) as Record<string, unknown>;
  const output = renderValue(call.output);

  return (
    <div className="fade-up my-2 overflow-hidden rounded-xl border border-ink-200 bg-white">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-ink-50"
      >
        <span className="text-base leading-none">{TOOL_ICONS[call.name] ?? "🛠️"}</span>
        <span className="text-[0.82rem] font-medium text-ink-900">
          {TOOL_LABELS[call.name] ?? call.name}
        </span>
        <code className="hidden rounded bg-ink-100 px-1.5 py-0.5 text-[0.7rem] text-ink-600 sm:inline">
          {call.name}
        </code>
        <span
          className={`ml-auto inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[0.7rem] ${style.className}`}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} />
          {style.label}
        </span>
        <span className={`text-ink-400 transition-transform ${open ? "rotate-180" : ""}`}>⌄</span>
      </button>

      {open && (
        <div className="border-t border-ink-100 px-3 py-2">
          {Object.keys(args).length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1.5">
              {Object.entries(args).map(([key, value]) => (
                <span
                  key={key}
                  className="rounded-md bg-ink-50 px-2 py-0.5 text-[0.72rem] text-ink-600"
                >
                  {key}：<span className="text-ink-900">{String(value)}</span>
                </span>
              ))}
            </div>
          )}

          {call.status === "finished" && output && (
            <div className="rounded-lg bg-ink-50/70 px-3 py-2">
              <Markdown>{output}</Markdown>
            </div>
          )}

          {call.status === "running" && (
            <p className="text-[0.78rem] text-ink-400">正在调用工具，请稍候…</p>
          )}

          {call.status === "error" && (
            <p className="text-[0.78rem] text-rose-600">工具执行失败：{call.error ?? "未知错误"}</p>
          )}
        </div>
      )}
    </div>
  );
}

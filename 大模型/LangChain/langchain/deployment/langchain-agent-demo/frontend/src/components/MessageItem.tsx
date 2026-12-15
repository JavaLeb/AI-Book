"use client";

import type { AIMessage, BaseMessage } from "@langchain/core/messages";
import type { AssembledToolCall } from "@langchain/react";
import { Markdown } from "@/components/Markdown";
import { ToolCallCard } from "@/components/ToolCallCard";
import { getMessageText, isHuman } from "@/lib/agent";

interface MessageItemProps {
  message: BaseMessage;
  toolCalls: AssembledToolCall[];
  streaming: boolean;
}

export function MessageItem({ message, toolCalls, streaming }: MessageItemProps) {
  const human = isHuman(message);
  const text = getMessageText(message).trim();
  const calls = (message as AIMessage).tool_calls ?? [];

  // 纯工具调用的 AI 消息：只渲染工具卡片，不出现空气泡
  if (!human && !text && calls.length === 0) return null;

  return (
    <div className={`flex gap-3 ${human ? "flex-row-reverse" : ""}`}>
      <div
        className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-[0.7rem] font-semibold ${
          human ? "bg-ink-900 text-white" : "border border-ink-200 bg-white text-ink-600"
        }`}
      >
        {human ? "我" : "AI"}
      </div>

      <div className={`flex min-w-0 max-w-[min(46rem,88%)] flex-col ${human ? "items-end" : ""}`}>
        {text && (
          <div
            className={`w-fit max-w-full rounded-2xl px-4 py-2.5 ${
              human
                ? "rounded-tr-sm bg-ink-900 text-white"
                : "rounded-tl-sm border border-ink-200 bg-white text-ink-900 shadow-[0_1px_2px_rgba(16,24,40,0.04)]"
            }`}
          >
            {human ? (
              <p className="whitespace-pre-wrap text-[0.92rem] leading-relaxed break-words">{text}</p>
            ) : (
              <div className={streaming ? "streaming-caret" : undefined}>
                <Markdown>{text}</Markdown>
              </div>
            )}
          </div>
        )}

        {calls.length > 0 && (
          <div className="w-full">
            {calls.map((call) => {
              const live = toolCalls.find((item) => item.id === call.id);
              return (
                <ToolCallCard
                  key={call.id ?? call.name}
                  call={
                    live ?? {
                      id: call.id ?? call.name,
                      callId: call.id ?? call.name,
                      namespace: [],
                      name: call.name,
                      input: call.args,
                      args: call.args as Record<string, unknown>,
                      output: null,
                      status: "running",
                      error: undefined,
                    }
                  }
                />
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

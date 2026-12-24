"use client";

import { useEffect, useRef } from "react";
import { useStream } from "@langchain/react";
import type { AssembledToolCall } from "@langchain/react";
import { HumanMessage } from "@langchain/core/messages";
import { ApprovalCard } from "@/components/ApprovalCard";
import { Composer } from "@/components/Composer";
import { EmptyState } from "@/components/EmptyState";
import { MessageItem } from "@/components/MessageItem";
import { getMessageText, isAI, isHuman, type AgentState } from "@/lib/agent";

const API_URL = process.env.NEXT_PUBLIC_LANGGRAPH_API_URL ?? "http://localhost:2024";

interface ChatThreadProps {
  /** 已存在的会话 id；为空表示新会话 */
  threadId: string | null;
  onThreadId: (id: string) => void;
  /** 首条用户消息，用于侧边栏生成标题 */
  onFirstMessage: (text: string) => void;
  onReset: () => void;
  onOpenSidebar?: () => void;
}

export function ChatThread({
  threadId,
  onThreadId,
  onFirstMessage,
  onReset,
  onOpenSidebar,
}: ChatThreadProps) {
  const stream = useStream<AgentState>({
    apiUrl: API_URL,
    assistantId: "agent",
    threadId: threadId ?? undefined,
    onThreadId,
  });

  const messages = stream.messages;
  const bottomRef = useRef<HTMLDivElement>(null);
  const scrollerRef = useRef<HTMLDivElement>(null);

  // 新消息 / 流式输出时贴底滚动
  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 220;
    if (nearBottom) {
      bottomRef.current?.scrollIntoView({ behavior: stream.isLoading ? "auto" : "smooth", block: "end" });
    }
  }, [messages, stream.isLoading, stream.interrupts]);

  const lastMessage = messages[messages.length - 1];
  const waitingForFirstToken =
    stream.isLoading && !!lastMessage && isHuman(lastMessage);

  const toolCalls = stream.toolCalls as AssembledToolCall[];
  const error = stream.error as Error | undefined;

  function handleSend(text: string) {
    if (messages.length === 0) onFirstMessage(text);
    void stream.submit({ messages: [new HumanMessage(text)] });
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col bg-ink-50">
      {/* 头部 */}
      <header className="flex items-center gap-3 border-b border-ink-100 bg-white/80 px-4 py-2.5 backdrop-blur">
        <button
          type="button"
          onClick={onOpenSidebar}
          aria-label="打开会话列表"
          className="rounded-lg border border-ink-200 px-2 py-1 text-[0.8rem] text-ink-600 md:hidden"
        >
          ☰
        </button>
        <div className="flex items-center gap-2">
          <span className="relative flex h-2 w-2">
            <span
              className={`absolute inline-flex h-full w-full rounded-full ${
                stream.isLoading ? "animate-ping bg-emerald-400" : "bg-emerald-500"
              }`}
            />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
          </span>
          <h1 className="text-[0.9rem] font-semibold text-ink-900">差旅小助手</h1>
          <span className="hidden rounded-full bg-ink-100 px-2 py-0.5 text-[0.68rem] text-ink-600 sm:inline">
            LangGraph · agent
          </span>
        </div>

        <div className="ml-auto flex items-center gap-2">
          {stream.threadId && (
            <code className="hidden max-w-40 truncate rounded bg-ink-50 px-2 py-0.5 text-[0.68rem] text-ink-400 md:inline">
              thread {stream.threadId.slice(0, 8)}
            </code>
          )}
          <button
            type="button"
            onClick={onReset}
            className="rounded-lg border border-ink-200 bg-white px-2.5 py-1 text-[0.78rem] text-ink-600 hover:bg-ink-50"
          >
            新对话
          </button>
        </div>
      </header>

      {/* 消息区 */}
      <div ref={scrollerRef} className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-4 px-4 py-5">
          {messages.length === 0 && !stream.isThreadLoading ? (
            <EmptyState onPick={handleSend} />
          ) : (
            messages.map((message, index) => (
              <MessageItem
                key={message.id ?? index}
                message={message}
                toolCalls={toolCalls}
                streaming={stream.isLoading && index === messages.length - 1 && isAI(message)}
              />
            ))
          )}

          {waitingForFirstToken && (
            <div className="flex items-center gap-2 pl-11 text-[0.8rem] text-ink-400">
              <span className="flex gap-1">
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-400 [animation-delay:-0.2s]" />
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-400 [animation-delay:-0.1s]" />
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-ink-400" />
              </span>
              正在思考…
            </div>
          )}

          {/* 人工审批卡：有挂起的中断时出现 */}
          {stream.interrupts.map((interrupt) => (
            <ApprovalCard
              key={interrupt.id ?? "interrupt"}
              payload={interrupt.value}
              onApprove={() =>
                stream.respond(
                  { decisions: [{ type: "approve" }] },
                  interrupt.id ? { interruptId: interrupt.id } : undefined,
                )
              }
              onReject={(reason) =>
                stream.respond(
                  { decisions: [{ type: "reject", message: reason }] },
                  interrupt.id ? { interruptId: interrupt.id } : undefined,
                )
              }
            />
          ))}

          {error && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-[0.8rem] text-rose-700">
              <strong className="mr-1">出错了：</strong>
              {error.message || "无法连接后端服务，请确认 langgraph dev 已启动"}
            </div>
          )}

          <div ref={bottomRef} className="h-1" />
        </div>
      </div>

      <Composer
        loading={stream.isLoading}
        onSend={handleSend}
        onStop={() => void stream.stop()}
      />
    </section>
  );
}

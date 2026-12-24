"use client";

import { formatTime } from "@/lib/agent";

export interface ThreadMeta {
  id: string;
  title: string;
  updatedAt: number;
}

interface SidebarProps {
  threads: ThreadMeta[];
  activeId: string | null;
  open: boolean;
  onClose: () => void;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
}

export function Sidebar({
  threads,
  activeId,
  open,
  onClose,
  onSelect,
  onNew,
  onDelete,
}: SidebarProps) {
  return (
    <>
      {/* 移动端遮罩 */}
      {open && (
        <div
          className="fixed inset-0 z-30 bg-ink-900/30 backdrop-blur-sm md:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 shrink-0 flex-col border-r border-ink-100 bg-white transition-transform md:static md:z-auto md:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center gap-2 px-4 py-3.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-ink-900 text-[0.8rem] text-white">
            ✈️
          </div>
          <div className="leading-tight">
            <p className="text-[0.86rem] font-semibold text-ink-900">差旅小助手</p>
            <p className="text-[0.68rem] text-ink-400">LangChain Agent Demo</p>
          </div>
        </div>

        <div className="px-3">
          <button
            type="button"
            onClick={onNew}
            className="flex w-full items-center justify-center gap-1.5 rounded-xl bg-ink-900 px-3 py-2 text-[0.82rem] font-medium text-white hover:bg-ink-900/90"
          >
            <span className="text-base leading-none">＋</span> 新对话
          </button>
        </div>

        <div className="mt-4 flex-1 overflow-y-auto px-2 pb-3">
          <p className="px-2 pb-1 text-[0.68rem] font-medium tracking-wide text-ink-400">
            最近会话
          </p>
          {threads.length === 0 ? (
            <p className="px-2 py-3 text-[0.76rem] leading-relaxed text-ink-400">
              还没有会话。发一条消息就会自动创建，刷新页面也不会丢。
            </p>
          ) : (
            <ul className="space-y-0.5">
              {threads.map((thread) => (
                <li key={thread.id} className="group relative">
                  <button
                    type="button"
                    onClick={() => onSelect(thread.id)}
                    className={`w-full rounded-lg px-2.5 py-2 pr-8 text-left transition ${
                      thread.id === activeId
                        ? "bg-ink-100 text-ink-900"
                        : "text-ink-600 hover:bg-ink-50"
                    }`}
                  >
                    <span className="block truncate text-[0.8rem]">{thread.title}</span>
                    <span className="mt-0.5 block text-[0.66rem] text-ink-400">
                      {formatTime(thread.updatedAt)}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onDelete(thread.id)}
                    aria-label="删除会话"
                    className="absolute top-2 right-1.5 hidden h-6 w-6 items-center justify-center rounded text-[0.75rem] text-ink-400 hover:bg-white hover:text-rose-600 group-hover:flex"
                  >
                    ✕
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="border-t border-ink-100 px-4 py-3">
          <p className="text-[0.66rem] leading-relaxed text-ink-400">
            前端 @langchain/react v1 · 后端 Python LangGraph
          </p>
        </div>
      </aside>
    </>
  );
}

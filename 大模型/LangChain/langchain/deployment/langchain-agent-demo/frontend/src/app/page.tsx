"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ChatThread } from "@/components/ChatThread";
import { Sidebar, type ThreadMeta } from "@/components/Sidebar";

const STORAGE_KEY = "travel-agent.threads.v1";

export default function Page() {
  const [threads, setThreads] = useState<ThreadMeta[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // 只标识「用户主动切换/新建会话」，不随 threadId 自动变化，
  // 否则首条消息创建出线程时会把正在进行中的流式请求一起重挂载掉。
  const [viewKey, setViewKey] = useState(0);
  const pendingTitle = useRef("新对话");

  // 会话列表存在 localStorage：零后端也能做「历史记录」
  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) setThreads(JSON.parse(raw) as ThreadMeta[]);
    } catch {
      /* 忽略损坏的本地数据 */
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads.slice(0, 50)));
    } catch {
      /* 隐私模式下可能写入失败 */
    }
  }, [threads]);

  const upsertThread = useCallback((id: string, title?: string) => {
    setThreads((prev) => {
      const existing = prev.find((t) => t.id === id);
      const next: ThreadMeta = {
        id,
        title: title ?? existing?.title ?? pendingTitle.current,
        updatedAt: Date.now(),
      };
      return [next, ...prev.filter((t) => t.id !== id)];
    });
  }, []);

  const handleThreadId = useCallback(
    (id: string) => {
      setActiveId(id);
      upsertThread(id);
    },
    [upsertThread],
  );

  const handleFirstMessage = useCallback(
    (text: string) => {
      pendingTitle.current = text.slice(0, 24) || "新对话";
      if (activeId) upsertThread(activeId, pendingTitle.current);
    },
    [activeId, upsertThread],
  );

  function handleNew() {
    pendingTitle.current = "新对话";
    setActiveId(null);
    setSidebarOpen(false);
    setViewKey((k) => k + 1);
  }

  function handleSelect(id: string) {
    setActiveId(id);
    setSidebarOpen(false);
    setViewKey((k) => k + 1);
  }

  function handleDelete(id: string) {
    setThreads((prev) => prev.filter((t) => t.id !== id));
    if (activeId === id) setActiveId(null);
  }

  return (
    <div className="flex h-dvh overflow-hidden">
      <Sidebar
        threads={threads}
        activeId={activeId}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onSelect={handleSelect}
        onNew={handleNew}
        onDelete={handleDelete}
      />

      {/* key 只在用户主动切换/新建会话时变化，保证重新水合状态；
          首条消息拿到 threadId 时不重建，避免中断正在进行的 submit */}
      <ChatThread
        key={viewKey}
        threadId={activeId}
        onThreadId={handleThreadId}
        onFirstMessage={handleFirstMessage}
        onReset={handleNew}
        onOpenSidebar={() => setSidebarOpen(true)}
      />
    </div>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";

interface ComposerProps {
  disabled?: boolean;
  loading?: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
}

const MAX_LEN = 4000;

export function Composer({ disabled, loading, onSend, onStop }: ComposerProps) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  // 输入框高度自适应
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [value]);

  function submit() {
    const text = value.trim();
    if (!text || disabled) return;
    onSend(text);
    setValue("");
  }

  return (
    <div className="border-t border-ink-100 bg-white/90 px-4 py-3 backdrop-blur">
      <div className="mx-auto max-w-3xl">
        <div className="flex items-end gap-2 rounded-2xl border border-ink-200 bg-white px-3 py-2 shadow-sm focus-within:border-ink-400">
          <textarea
            ref={ref}
            rows={1}
            value={value}
            maxLength={MAX_LEN}
            disabled={disabled}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder="例如：下周三去上海出差，帮我看看天气和航班"
            className="max-h-42 flex-1 resize-none bg-transparent py-1 text-[0.92rem] leading-relaxed outline-none placeholder:text-ink-400 disabled:opacity-60"
          />

          {loading ? (
            <button
              type="button"
              onClick={onStop}
              className="mb-0.5 flex h-8 items-center gap-1.5 rounded-xl border border-ink-200 px-3 text-[0.8rem] text-ink-600 hover:bg-ink-50"
            >
              <span className="h-2 w-2 rounded-sm bg-rose-500" />
              停止
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={disabled || value.trim().length === 0}
              className="mb-0.5 flex h-8 w-8 items-center justify-center rounded-xl bg-ink-900 text-white transition hover:bg-ink-900/90 disabled:cursor-not-allowed disabled:bg-ink-200"
              aria-label="发送"
            >
              ↑
            </button>
          )}
        </div>
        <p className="mt-1.5 text-center text-[0.7rem] text-ink-400">
          Enter 发送 · Shift + Enter 换行 · AI 可能出错，订票前请核对信息
        </p>
      </div>
    </div>
  );
}

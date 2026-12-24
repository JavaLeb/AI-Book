"use client";

interface EmptyStateProps {
  onPick: (text: string) => void;
}

const SUGGESTIONS = [
  { icon: "☁️", text: "下周三去上海出差，帮我查一下天气和航班" },
  { icon: "✈️", text: "帮我订 MU1234，乘机人张三，12 月 20 日合肥飞上海" },
  { icon: "🗓️", text: "上海两天出差，帮我安排一个行程并说明注意事项" },
];

export function EmptyState({ onPick }: EmptyStateProps) {
  return (
    <div className="fade-up flex flex-col items-center px-2 pt-10 pb-6 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-ink-900 text-xl text-white">
        ✈️
      </div>
      <h2 className="text-[1.05rem] font-semibold text-ink-900">我是你的差旅小助手</h2>
      <p className="mt-1.5 max-w-md text-[0.85rem] leading-relaxed text-ink-600">
        可以查天气、搜航班、代订机票。涉及付款的操作会先暂停，等你点「批准」后才执行。
      </p>

      <div className="mt-6 grid w-full max-w-xl gap-2">
        {SUGGESTIONS.map((item) => (
          <button
            key={item.text}
            type="button"
            onClick={() => onPick(item.text)}
            className="flex items-center gap-2.5 rounded-xl border border-ink-200 bg-white px-3.5 py-2.5 text-left text-[0.84rem] text-ink-600 transition hover:border-ink-400 hover:text-ink-900"
          >
            <span>{item.icon}</span>
            <span className="flex-1">{item.text}</span>
            <span className="text-ink-400">→</span>
          </button>
        ))}
      </div>
    </div>
  );
}

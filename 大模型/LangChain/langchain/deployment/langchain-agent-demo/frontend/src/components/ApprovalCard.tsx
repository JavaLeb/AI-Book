"use client";

import { Fragment, useState } from "react";
import { TOOL_ICONS, TOOL_LABELS } from "@/lib/agent";

interface HitlAction {
  name: string;
  args: Record<string, unknown>;
  description?: string;
}

interface HitlPayload {
  action_requests?: HitlAction[];
  review_configs?: { action_name: string; allowed_decisions: string[] }[];
}

export interface ApprovalCardProps {
  payload: unknown;
  onApprove: () => Promise<void> | void;
  onReject: (reason: string) => Promise<void> | void;
}

/**
 * Human-in-the-loop 审批卡。
 * 后端 HumanInTheLoopMiddleware 中断时，payload 形如：
 * { action_requests: [{ name, args, description }], review_configs: [...] }
 */
export function ApprovalCard({ payload, onApprove, onReject }: ApprovalCardProps) {
  const [rejecting, setRejecting] = useState(false);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);

  const data = (payload ?? {}) as HitlPayload;
  const actions = data.action_requests ?? [];

  async function run(fn: () => Promise<void> | void) {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fade-up my-3 rounded-2xl border border-amber-300 bg-amber-50/70 p-4 shadow-sm">
      <div className="mb-2 flex items-center gap-2">
        <span className="text-base">🔐</span>
        <h3 className="text-[0.88rem] font-semibold text-amber-900">需要你的确认</h3>
        <span className="rounded-full bg-amber-200/70 px-2 py-0.5 text-[0.68rem] text-amber-900">
          人工审批
        </span>
      </div>

      {actions.length === 0 ? (
        <pre className="mb-3 max-h-40 overflow-auto rounded-lg bg-white/70 p-2 text-[0.72rem] text-ink-600">
          {JSON.stringify(payload, null, 2)}
        </pre>
      ) : (
        <ul className="mb-3 space-y-2">
          {actions.map((action, index) => (
            <li key={`${action.name}-${index}`} className="rounded-xl border border-amber-200 bg-white p-3">
              <div className="flex items-center gap-2 text-[0.84rem] font-medium text-ink-900">
                <span>{TOOL_ICONS[action.name] ?? "🛠️"}</span>
                {TOOL_LABELS[action.name] ?? action.name}
                <code className="rounded bg-ink-100 px-1.5 py-0.5 text-[0.68rem] text-ink-600">
                  {action.name}
                </code>
              </div>
              {action.description && (
                <p className="mt-1 text-[0.78rem] text-ink-600">{action.description}</p>
              )}
              <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[0.78rem]">
                {Object.entries(action.args ?? {}).map(([key, value]) => (
                  <Fragment key={key}>
                    <dt className="text-ink-400">{key}</dt>
                    <dd className="text-ink-900">{String(value)}</dd>
                  </Fragment>
                ))}
              </dl>
            </li>
          ))}
        </ul>
      )}

      {rejecting ? (
        <div className="space-y-2">
          <textarea
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="告诉助手拒绝的原因，例如：时间不合适，请改签下午的航班"
            rows={2}
            className="w-full resize-none rounded-xl border border-amber-200 bg-white px-3 py-2 text-[0.82rem] outline-none focus:border-amber-400"
          />
          <div className="flex gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => run(() => onReject(reason.trim() || "用户拒绝了该操作"))}
              className="rounded-lg bg-rose-600 px-3 py-1.5 text-[0.8rem] font-medium text-white hover:bg-rose-700 disabled:opacity-50"
            >
              确认拒绝
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => setRejecting(false)}
              className="rounded-lg border border-ink-200 bg-white px-3 py-1.5 text-[0.8rem] text-ink-600 hover:bg-ink-50"
            >
              返回
            </button>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => run(onApprove)}
            className="rounded-lg bg-ink-900 px-3.5 py-1.5 text-[0.8rem] font-medium text-white hover:bg-ink-900/90 disabled:opacity-50"
          >
            {busy ? "提交中…" : "批准并执行"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => setRejecting(true)}
            className="rounded-lg border border-ink-200 bg-white px-3.5 py-1.5 text-[0.8rem] text-ink-600 hover:bg-ink-50 disabled:opacity-50"
          >
            拒绝…
          </button>
        </div>
      )}
    </div>
  );
}

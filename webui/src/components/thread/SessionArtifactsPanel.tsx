import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, X } from "lucide-react";
import { MarkdownText } from "@/components/MarkdownText";
import { Button } from "@/components/ui/button";
import { fetchSessionArtifacts } from "@/lib/api";
import type { SessionArtifactsPayload } from "@/lib/types";

export function SessionArtifactsPanel({ sessionKey, token, onClose, onOpenFile }: {
  sessionKey: string;
  token: string;
  onClose: () => void;
  onOpenFile: (path: string) => void;
}) {
  const [payload, setPayload] = useState<SessionArtifactsPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requestRef = useRef(0);
  const load = useCallback(async (revision?: number) => {
    const requestId = ++requestRef.current;
    setLoading(true); setError("");
    try {
      const result = await fetchSessionArtifacts(token, sessionKey, revision);
      if (requestId === requestRef.current) setPayload(result);
    } catch (cause) {
      if (requestId === requestRef.current) setError(cause instanceof Error ? cause.message : "资料读取失败。");
    } finally { if (requestId === requestRef.current) setLoading(false); }
  }, [token, sessionKey]);
  useEffect(() => {
    setPayload(null); void load();
    return () => { ++requestRef.current; };
  }, [load]);
  const plan = payload?.planning;
  return <aside aria-label="当前会话任务与想定" className="absolute inset-y-0 right-0 z-20 flex w-full flex-col border-l border-border bg-background shadow-xl md:relative md:w-[min(46vw,560px)] md:min-w-[340px] md:shrink-0 md:shadow-none">
    <div className="flex items-center justify-between border-b border-border px-4 py-3">
      <div><h2 className="font-semibold">任务与想定</h2><p className="text-xs text-muted-foreground">只查看当前会话资料，不离开对话</p></div>
      <div className="flex gap-1">
        <Button size="icon" variant="ghost" aria-label="刷新会话资料" disabled={loading} onClick={() => void load(plan?.document?.revision)}><RefreshCw className="h-4 w-4" /></Button>
        <Button size="icon" variant="ghost" aria-label="关闭任务与想定" onClick={onClose}><X className="h-4 w-4" /></Button>
      </div>
    </div>
    <div className="flex-1 overflow-auto p-4 space-y-5">
      {loading && <p role="status" className="text-sm text-muted-foreground">正在读取…</p>}
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {payload && <>
        <section className="space-y-2"><h3 className="text-sm font-medium">本会话任务</h3>
          {payload.task_path ? <Button variant="outline" className="h-auto max-w-full justify-start whitespace-normal break-all text-left" onClick={() => onOpenFile(payload.task_path!)}>查看任务文档</Button> : <p className="text-sm text-muted-foreground">此旧会话尚未绑定任务资料。</p>}
          {payload.output_dir && <p className="break-all text-xs text-muted-foreground">资料目录：{payload.output_dir}</p>}
        </section>
        <section className="space-y-2"><h3 className="text-sm font-medium">想定文件</h3>
          {payload.scenario_paths.length ? payload.scenario_paths.map((path) => <Button key={path} variant="outline" className="block h-auto w-full justify-start whitespace-normal break-all text-left" onClick={() => onOpenFile(path)}>{path.split(/[\\/]/).pop()}</Button>) : <p className="text-sm text-muted-foreground">还没有想定文件；这不代表仿真已经通过。</p>}
        </section>
        <section className="space-y-3 border-t border-border pt-4"><h3 className="text-sm font-medium">任务规划历史</h3>
          {plan ? <>
            <p className="whitespace-pre-wrap text-sm text-muted-foreground">原始任务：{plan.mission}</p>
            <label className="block text-sm" htmlFor="session-plan-revision">规划版本</label>
            <select id="session-plan-revision" className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm" value={plan.document?.revision ?? plan.bound_revision} disabled={loading} onChange={(event) => void load(Number(event.target.value))}>
              {plan.versions.map((version) => <option key={version.revision} value={version.revision}>v{version.revision}{version.revision === plan.bound_revision ? " · 本会话绑定" : ""}{version.revision === plan.latest_revision ? " · 最新" : ""}</option>)}
            </select>
            <p className="text-xs text-muted-foreground">切换版本仅预览，不替换当前任务、不修改会话或重新生成想定。</p>
            {plan.document && <div aria-label="历史规划内容" className="rounded-lg border border-border p-3"><MarkdownText>{plan.document.markdown}</MarkdownText><p className="mt-3 break-all text-[11px] text-muted-foreground">内容校验：{plan.document.content_hash}</p></div>}
          </> : <p className="text-sm text-muted-foreground">此会话还没有关联任务规划。由任务规划交接进入会话后，可在这里查看对应的历史版本。</p>}
        </section>
      </>}
    </div>
  </aside>;
}

import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, MessageSquare, RefreshCw, X } from "lucide-react";
import { MarkdownText } from "@/components/MarkdownText";
import { Button } from "@/components/ui/button";
import { fetchFilePreview, fetchSessionArtifacts, fetchWebuiThread } from "@/lib/api";
import { useClient } from "@/providers/ClientProvider";
import type { FilePreviewPayload, SessionArtifactsPayload } from "@/lib/types";

/** Artifact-first surface. Reading this never attaches, sends or creates a chat. */
export function ScenarioWorkspace({ sessionKey, dispatchState, onContinueChat, onClose }: {
  sessionKey: string; dispatchState?: string;
  onContinueChat: () => void; onClose: () => void;
}) {
  const { token, client } = useClient();
  const [artifacts, setArtifacts] = useState<SessionArtifactsPayload | null>(null);
  const [file, setFile] = useState<FilePreviewPayload | null>(null);
  const [answer, setAnswer] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const epoch = useRef(0);
  const fileRequest = useRef(0);
  const refreshRequest = useRef(0);
  const userSelectedFile = useRef(false);
  const revisionRef = useRef<number | undefined>();
  const selectedPath = useRef<string | null>(null);

  const openFile = useCallback(async (path: string, manual = true) => {
    if (manual) userSelectedFile.current = true;
    const version = epoch.current;
    const request = ++fileRequest.current;
    selectedPath.current = path;
    setError("");
    try {
      const next = await fetchFilePreview(token, sessionKey, path);
      if (version === epoch.current && request === fileRequest.current) setFile(next);
    } catch (cause) {
      if (version === epoch.current && request === fileRequest.current) setError(cause instanceof Error ? cause.message : "文件读取失败。");
    }
  }, [token, sessionKey]);

  const refresh = useCallback(async () => {
    const version = epoch.current;
    const request = ++refreshRequest.current;
    try {
      const [next, thread] = await Promise.all([
        fetchSessionArtifacts(token, sessionKey, revisionRef.current),
        fetchWebuiThread(token, sessionKey, { limit: 30 }),
      ]);
      if (version !== epoch.current || request !== refreshRequest.current) return;
      setArtifacts(next);
      setPending(Boolean(thread?.has_pending_tool_calls));
      setAnswer([...(thread?.messages ?? [])].reverse().find((message) => message.role === "assistant" && message.kind !== "trace")?.content ?? "");
      const path = userSelectedFile.current ? selectedPath.current : next.scenario_paths[0];
      if (path) await openFile(path, false);
    } catch (cause) {
      if (version === epoch.current) setError(cause instanceof Error ? cause.message : "产物读取失败。");
    } finally { if (version === epoch.current) setLoading(false); }
  }, [token, sessionKey, openFile]);

  useEffect(() => {
    ++epoch.current; ++fileRequest.current;
    setArtifacts(null); setFile(null); setAnswer(""); setPending(false); setLoading(true); setError("");
    revisionRef.current = undefined; selectedPath.current = null; userSelectedFile.current = false;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      await refresh();
      if (!stopped) timer = setTimeout(poll, 2500);
    };
    void poll();
    const unsubscribe = client.onSessionUpdate((chatId) => {
      if (`websocket:${chatId}` === sessionKey) void refresh();
    });
    return () => { stopped = true; clearTimeout(timer); unsubscribe(); ++epoch.current; ++fileRequest.current; };
  }, [refresh, client, sessionKey]);

  const plan = artifacts?.planning;
  return <section className="flex min-h-0 flex-1 flex-col rounded-xl border border-border bg-background" aria-label="想定产物工作区">
    <header className="flex flex-wrap items-center gap-2 border-b border-border p-4">
      <FileText className="h-5 w-5 text-primary" aria-hidden="true" />
      <h2 className="mr-auto font-semibold">想定产物</h2>
      <Button variant="outline" size="sm" onClick={onContinueChat}><MessageSquare className="mr-1 h-4 w-4" />继续聊天 / 补充要求</Button>
      <Button variant="ghost" size="icon" aria-label="刷新想定产物" onClick={() => void refresh()}><RefreshCw className="h-4 w-4" /></Button>
      <Button variant="ghost" size="icon" aria-label="关闭想定产物" onClick={onClose}><X className="h-4 w-4" /></Button>
    </header>
    <div className="space-y-4 p-4">
      <p role="status" className="text-sm text-muted-foreground">{loading ? "正在读取本会话产物…" : pending ? "Agent 正在执行，可留在此页查看产物。" : dispatchState === "interrupted" ? "派发未确认；未自动重发，请核对原会话。" : "展示本会话当前文件与执行反馈。派发成功、文件存在均不代表仿真通过。"}</p>
      {error && <p role="alert" className="break-words text-sm text-destructive">{error}</p>}
      <div className="grid gap-4 lg:grid-cols-[220px_minmax(0,1fr)]">
        <aside className="space-y-3">
          <h3 className="text-sm font-semibold">任务与想定文件</h3>
          {artifacts?.task_path && <Button className="w-full justify-start" variant="outline" onClick={() => void openFile(artifacts.task_path!)}>任务文档</Button>}
          {artifacts?.scenario_paths.map((path) => <Button key={path} className="h-auto w-full justify-start whitespace-normal break-all text-left" variant={file?.path === path ? "secondary" : "outline"} onClick={() => void openFile(path)}>{artifacts.output_dir && path.startsWith(`${artifacts.output_dir}/`) ? path.slice(artifacts.output_dir.length + 1) : path.split(/[\\/]/).pop()}</Button>)}
          {artifacts && !artifacts.task_path && <p className="text-xs text-muted-foreground">旧会话未绑定产物目录；不会展示其它任务文件。</p>}
          <p className="break-all text-xs text-muted-foreground">{artifacts?.output_dir}</p>
        </aside>
        <div className="min-w-0 rounded-lg border border-border p-3">
          {file ? <><p className="mb-2 break-all text-xs text-muted-foreground">{file.display_path}{file.truncated ? " · 内容已截断" : ""}</p><pre aria-label="想定文件内容" className="max-h-[55vh] overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-relaxed">{file.content}</pre></> : <p className="text-sm text-muted-foreground">选择文件查看内容；草稿占位不等于已生成想定。</p>}
        </div>
      </div>
      {answer && <details><summary className="cursor-pointer text-sm font-medium">Agent 最近反馈</summary><div className="mt-2 max-h-80 overflow-auto rounded-lg border p-3"><MarkdownText>{answer}</MarkdownText></div></details>}
      {plan && <details><summary className="cursor-pointer text-sm font-medium">本会话规划历史 · 绑定 v{plan.bound_revision}</summary>
        <label className="mt-3 block text-sm">只读规划版本 <select aria-label="产物关联规划版本" className="ml-2 rounded border bg-background px-2 py-1" value={plan.document?.revision ?? plan.bound_revision} onChange={(event) => { revisionRef.current = Number(event.target.value); void refresh(); }}>
          {plan.versions.map((version) => <option key={version.revision} value={version.revision}>v{version.revision}{version.revision === plan.bound_revision ? " · 绑定" : ""}</option>)}
        </select></label>
        <p className="my-2 text-xs text-muted-foreground">仅查看历史，不修改生成来源、不重跑或重建会话。</p>
        {plan.document && <div className="max-h-96 overflow-auto rounded-lg border p-3"><MarkdownText>{plan.document.markdown}</MarkdownText></div>}
      </details>}
    </div>
  </section>;
}

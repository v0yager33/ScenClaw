import { useEffect, useMemo, useRef, useState } from "react";
import { ClipboardList, FilePlus2, FileText, MessageSquare, PanelLeft, RefreshCw, Search } from "lucide-react";
import { WorkspaceProjectPicker } from "@/components/thread/WorkspaceControls";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { getPlanningName, getPlanningTaskId, usePlanning } from "@/hooks/usePlanning";
import { useClient } from "@/providers/ClientProvider";
import { ScenarioWorkspace } from "./ScenarioWorkspace";
import { GenerationControls, useScenarioGenerationOptions } from "./GenerationControls";
import type { ChatSummary, PlanningDetail, PlanningHandoff, WorkspaceScopePayload, WorkspacesPayload } from "@/lib/types";

const normalizedPath = (path: string) => /^[A-Za-z]:/.test(path) ? path.replace(/\\/g, "/").toLowerCase().replace(/\/$/, "") : path.replace(/\/$/, "");

export function TaskWorkbench({ scope, workspaces, sessions, loading, onNewPlan, onOpenPlan, onOpenChat, onRegistered, onScopeChange, onToggleSidebar, afsimConfigured = false }: {
  scope: WorkspaceScopePayload | null; workspaces: WorkspacesPayload | null;
  sessions: ChatSummary[]; loading: boolean;
  onNewPlan: () => void; onOpenPlan: (id: string) => void; onOpenChat: (key: string) => void;
  onRegistered: (chatId: string, scope: WorkspaceScopePayload | null) => Promise<void>;
  onScopeChange: (scope: WorkspaceScopePayload) => void; onToggleSidebar: () => void;
  afsimConfigured?: boolean;
}) {
  const { client } = useClient();
  const p = usePlanning(scope, null);
  const { options, setOptions } = useScenarioGenerationOptions();
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const busyRef = useRef(false);
  const epoch = useRef(0);
  const requestIds = useRef(new Map<string, string>());
  const [error, setError] = useState("");
  const [result, setResult] = useState<{ key: string; status?: string } | null>(null);
  useEffect(() => { ++epoch.current; setResult(null); setError(""); return () => { ++epoch.current; }; }, [scope?.project_path, scope?.access_mode]);
  const inScope = useMemo(() => sessions.filter((session) => !scope || !session.workspaceScope || normalizedPath(session.workspaceScope.project_path) === normalizedPath(scope.project_path)), [sessions, scope]);
  const plansById = useMemo(() => new Map(p.plans.map((plan) => [plan.plan_id, plan])), [p.plans]);
  const sessionPlan = (session: ChatSummary) => session.taskBinding?.plan_id ? plansById.get(session.taskBinding.plan_id) : undefined;
  const sessionTitle = (session: ChatSummary) => {
    const plan = sessionPlan(session);
    return plan ? getPlanningName(plan) : session.title || session.preview.slice(0, 90) || "未命名任务会话";
  };
  const query = search.trim().toLowerCase();
  const visibleSessions = inScope.filter((session) => {
    const plan = sessionPlan(session);
    return `${sessionTitle(session)} ${plan ? getPlanningTaskId(plan) : ""} ${session.title ?? ""} ${session.preview}`.toLowerCase().includes(query);
  });
  const plans = p.plans.filter((plan) => `${getPlanningName(plan)} ${getPlanningTaskId(plan)} ${plan.mission}`.toLowerCase().includes(query));
  const unavailable = p.connection !== "open" || !p.service?.available;
  function requestId(binding: string) {
    if (!requestIds.current.has(binding)) requestIds.current.set(binding, crypto.randomUUID());
    return requestIds.current.get(binding)!;
  }
  async function run(key: string, operation: () => Promise<{ key: string; status?: string }>) {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(key); setError("");
    const current = epoch.current;
    try {
      const next = await operation();
      if (current === epoch.current) setResult(next);
    } catch (cause) {
      if (current === epoch.current) setError(cause instanceof Error ? cause.message : "操作失败，未自动重试。");
    } finally { busyRef.current = false; setBusy(null); if (options.runtime_validate) setOptions({ ...options, runtime_validate: false }); }
  }
  async function generatePlan(planId: string) {
    const workspace_scope = scope ?? undefined;
    const current = await client.planning<PlanningDetail>({ action: "get", plan_id: planId, workspace_scope });
    const document = current.document;
    if (!document) throw new Error("规划尚未就绪，请先打开规划查看进度。");
    const next = await client.planning<PlanningHandoff>({ action: "handoff", plan_id: planId, revision: document.revision,
      content_hash: document.content_hash, selected_task_ids: null,
      handoff_id: requestId(`${scope?.project_path}:${planId}:${document.revision}:${document.content_hash}:${JSON.stringify(options)}`), scenario_options: options, workspace_scope });
    await onRegistered(next.chat_id, scope);
    return { key: `websocket:${next.chat_id}`, status: next.status };
  }
  async function generateSession(session: ChatSummary) {
    const next = await client.planning<{ session_key: string; status: string }>({ action: "session_scenario", session_key: session.key,
      generation_request_id: requestId(`session:${session.key}:${session.updatedAt}:${JSON.stringify(options)}`), scenario_options: options, workspace_scope: session.workspaceScope ?? scope ?? undefined });
    await onRegistered(session.chatId, session.workspaceScope ?? scope);
    return { key: next.session_key, status: next.status };
  }
  useEffect(() => {
    if (p.connection !== "open" || !p.plans.some((plan) => ["queued", "running"].includes(plan.status))) return;
    let stopped = false;
    const timer = setTimeout(async () => {
      try {
        await Promise.all(p.plans.filter((plan) => ["queued", "running"].includes(plan.status)).map((plan) => client.planning({ action: "get", plan_id: plan.plan_id, workspace_scope: scope ?? undefined })));
        if (!stopped) await p.refreshList();
      } catch (cause) { if (!stopped) p.report(cause); }
    }, 2500);
    return () => { stopped = true; clearTimeout(timer); };
  }, [p.plans, p.connection, p.refreshList, p.report, client, scope]);

  return <section className="flex h-full min-w-0 flex-col" aria-label="任务规划工作台">
    <header className="flex items-center gap-3 border-b border-slate-800 bg-slate-950 px-4 py-3 text-slate-100">
      <Button size="icon" variant="ghost" className="lg:hidden" aria-label="打开侧栏" onClick={onToggleSidebar}><PanelLeft className="h-4 w-4" /></Button>
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-primary/10 text-primary"><ClipboardList className="h-4 w-4" /></div>
      <div className="mr-auto min-w-0"><h1 className="text-base font-semibold">任务规划工作台</h1><p className="text-xs text-slate-400">AFSIM · 任务需求 / 规划 / 想定工程 / 仿真校验</p></div>
      <Button size="sm" disabled={!!busy} onClick={onNewPlan}><FilePlus2 className="mr-1 h-4 w-4" />新建任务规划</Button>
    </header>
    <div className="min-h-0 flex-1 overflow-auto p-3">
      <div className="mx-auto max-w-6xl space-y-3">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4" aria-label="AFSIM 工程阶段">
          {[["01", "任务需求", `${inScope.length} 个任务会话`], ["02", "任务规划", `${p.plans.length} 个版本化规划`], ["03", "想定工程", "AFSIM 源码与结构数据"], ["04", "仿真校验", afsimConfigured ? "mission.exe 已配置" : "待配置本机 AFSIM"]].map(([index, name, status]) => <div key={index} className="rounded-md border border-border bg-card px-3 py-2"><p className="mb-1 font-mono text-[10px] tracking-widest text-muted-foreground">STAGE {index}</p><h2 className="text-sm font-semibold">{name}</h2><p className="mt-1 text-xs text-muted-foreground">{status}</p></div>)}
        </div>
        <GenerationControls value={options} onChange={setOptions} disabled={!!busy} runtimeAvailable={afsimConfigured} />
        <div className="flex flex-wrap items-center gap-3 rounded-md border border-border bg-muted/20 p-3">
          <div className="min-w-0 flex-1"><p className="mb-1 text-xs text-muted-foreground">任务工作区</p><p className="break-all text-sm">{scope?.project_path ?? "默认工作区"}</p></div>
          <WorkspaceProjectPicker isHero scope={scope} defaultScope={workspaces?.default_scope ?? null} controls={workspaces?.controls ?? null} disabled={!!busy} onChange={onScopeChange} />
          <Button size="sm" variant="outline" disabled={p.connection !== "open" || !!busy} onClick={() => void p.reload()}><RefreshCw className="mr-1 h-3 w-3" />刷新规划</Button>
        </div>
        <div className="relative max-w-md"><Search className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-muted-foreground" /><Input className="pl-9" aria-label="搜索任务" placeholder="搜索任务规划或会话" value={search} onChange={(event) => setSearch(event.target.value)} /></div>
        {p.service?.error && <p role="alert" className="rounded-lg border border-destructive/30 p-3 text-sm text-destructive">{p.service.error.message}。已有规划、会话与文件仍可查看。</p>}
        {(error || p.error) && <p role="alert" className="text-sm text-destructive">{error || p.error}</p>}
        {result && <ScenarioWorkspace sessionKey={result.key} dispatchState={result.status} onContinueChat={() => onOpenChat(result.key)} onClose={() => setResult(null)} />}
        <section className="space-y-3" aria-label="已保存任务规划">
          <div className="flex items-center gap-2"><h2 className="font-semibold">已保存任务规划</h2><span className="text-xs text-muted-foreground">{plans.length} 项</span></div>
          {!plans.length && <div className="rounded-xl border border-dashed p-8 text-center"><p className="text-sm text-muted-foreground">{search ? "没有匹配的规划。" : "当前工作区还没有任务规划。先新建任务，再查看方案和预期效果。"}</p></div>}
          <div className="space-y-1">{plans.map((plan) => <article className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-card px-3 py-2" key={plan.plan_id}>
            <h3 className="min-w-0 flex-1 text-sm font-medium"><button className="block w-full truncate text-left hover:text-primary" onClick={() => onOpenPlan(plan.plan_id)}>{getPlanningName(plan)}</button></h3>
            <div className="ml-auto flex shrink-0 gap-2">
              <Button size="sm" variant="outline" disabled={!!busy} onClick={() => onOpenPlan(plan.plan_id)}>打开规划</Button>
              <Button size="sm" disabled={!!busy || unavailable || !plan.revision} onClick={() => void run(plan.plan_id, () => generatePlan(plan.plan_id))}><FileText className="mr-1 h-3 w-3" />{busy === plan.plan_id ? "正在派发…" : "一键生成想定"}</Button>
            </div>
          </article>)}</div>
        </section>
        <section className="space-y-3" aria-label="已有会话任务">
          <h2 className="font-semibold">已有会话任务 <span className="ml-2 text-xs font-normal text-muted-foreground">{visibleSessions.length} 项{loading ? " · 正在刷新" : ""}</span></h2>
          {!visibleSessions.length && <p className="rounded-xl border border-dashed p-6 text-sm text-muted-foreground">没有匹配的会话；新建任务不会清空已有聊天。</p>}
          <div className="grid gap-3 xl:grid-cols-2">{visibleSessions.map((session) => <article key={session.key} className="space-y-2 rounded-md border border-border bg-card p-3">
            <button className="line-clamp-2 w-full text-left font-medium hover:text-primary" onClick={() => onOpenChat(session.key)}>{sessionTitle(session)}</button>
            <p className="text-xs text-muted-foreground">{session.runStartedAt ? "Agent 执行中" : session.taskBinding?.has_artifacts ? "已绑定任务与想定目录" : "旧会话 · 未绑定任务目录"}{session.taskBinding?.revision ? ` · 规划 v${session.taskBinding.revision}` : ""}</p>
            <div className="flex flex-wrap gap-2">
              <Button size="sm" variant="outline" onClick={() => onOpenChat(session.key)}><MessageSquare className="mr-1 h-3 w-3" />聊天历史 / 继续要求</Button>
              <Button size="sm" variant="outline" onClick={() => setResult({ key: session.key })}>查看任务与想定</Button>
              <Button size="sm" disabled={!!busy || p.connection !== "open" || !!session.runStartedAt || !session.taskBinding?.has_artifacts} onClick={() => void run(session.key, () => generateSession(session))}>{busy === session.key ? "正在派发…" : "一键转成想定"}</Button>
            </div>
          </article>)}</div>
        </section>
      </div>
    </div>
  </section>;
}

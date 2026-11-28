import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowLeft, ClipboardList, PanelLeft, Send, Save } from "lucide-react";
import { ScenarioWorkspace } from "./ScenarioWorkspace";
import { GenerationControls, useScenarioGenerationOptions } from "./GenerationControls";
import { MarkdownText } from "@/components/MarkdownText";
import { WorkspaceProjectPicker } from "@/components/thread/WorkspaceControls";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { getPlanningName, getPlanningTaskId, isPlanningTerminal, usePlanning } from "@/hooks/usePlanning";
import type { PlanningHandoff, PlanningIndex, WorkspaceScopePayload, WorkspacesPayload } from "@/lib/types";

const STATUS: Record<string, string> = {
  queued: "排队中", running: "生成中", completed: "已完成", failed: "失败",
  cancelled: "已取消", timed_out: "已超时", interrupted: "已中断，未自动重跑",
};
const DIAGNOSTICS: Record<string, string> = {
  duplicate_unit_id: "实体 ID 重复", duplicate_phase_id: "阶段 ID 重复",
  duplicate_effect_id: "效果 ID 重复", duplicate_decision_id: "决策 ID 重复",
  unknown_effect_unit: "效果引用的实体不存在", unknown_decision_phase: "决策引用的阶段不存在",
  duplicate_matrix_cell: "行动矩阵单元格重复", invalid_matrix_reference: "行动矩阵引用无效",
  empty_action: "行动为空", ambiguous_alias: "别名不明确",
};
function formatLog(log: NonNullable<PlanningIndex["logs"]>[number]) {
  const message = log.message?.trim();
  const status = message && Object.hasOwn(STATUS, message) ? STATUS[message] : null;
  const legacy = [log.stage?.trim(), log.type?.trim()].filter(Boolean).join(" · ");
  return [log.at?.trim() || log.ts?.trim(), status || legacy].filter(Boolean).join(" · ") || "暂无日志详情";
}

export function PlanningView({ planId, scope, workspaces, onSelectPlan, onHandoff, onScopeChange,
  onToggleSidebar, onLeaveGuardChange, onBackWorkbench, onRegistered, afsimConfigured = false }: {
  planId: string | null; scope: WorkspaceScopePayload | null; workspaces: WorkspacesPayload | null;
  onSelectPlan: (id: string | null) => void; onHandoff: (chatId: string, scope: WorkspaceScopePayload | null) => Promise<void>;
  onScopeChange: (scope: WorkspaceScopePayload) => void; onToggleSidebar: () => void;
  onLeaveGuardChange: (guard: (() => boolean) | null) => void;
  afsimConfigured?: boolean;
  onBackWorkbench?: () => void;
  onRegistered?: (chatId: string, scope: WorkspaceScopePayload | null) => Promise<void>;
}) {
  const { options, setOptions } = useScenarioGenerationOptions();
  const p = usePlanning(scope, planId, options);
  const [mission, setMission] = useState("");
  const [name, setName] = useState("");
  const [taskId, setTaskId] = useState("");
  const [tab, setTab] = useState<"preview" | "edit" | "select">("preview");
  const [interrupted, setInterrupted] = useState<PlanningHandoff | null>(null);
  const [scenario, setScenario] = useState<PlanningHandoff | null>(null);
  const invalidDocument = p.detail?.document?.validation.valid === false;
  const document = invalidDocument ? null : p.detail?.document;
  const failedDraft = p.detail?.plan.failed_draft;
  const recoverable = Boolean(p.detail && !p.detail.document && p.detail.plan.revision === 0 && isPlanningTerminal(p.detail.plan));
  const canLeave = useCallback(() => !p.hasPending() && (!p.isDirty() || window.confirm("有未保存的修改，是否放弃草稿并离开？")), [p.hasPending, p.isDirty]);
  useEffect(() => {
    onLeaveGuardChange(canLeave);
    return () => onLeaveGuardChange(null);
  }, [canLeave, onLeaveGuardChange]);
  useEffect(() => {
    if (!p.dirty) return;
    const beforeUnload = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = ""; };
    window.addEventListener("beforeunload", beforeUnload);
    return () => window.removeEventListener("beforeunload", beforeUnload);
  }, [p.dirty]);
  useEffect(() => { setInterrupted(null); setScenario(null); }, [planId, scope?.project_path]);
  const groups = useMemo(() => {
    const result = new Map<string, { name: string; tasks: NonNullable<typeof document>["tasks"] }>();
    for (const task of document?.tasks ?? []) {
      if (!result.has(task.phase_id)) result.set(task.phase_id, { name: task.phase_name, tasks: [] });
      result.get(task.phase_id)!.tasks.push(task);
    }
    return Array.from(result.entries());
  }, [document]);
  const unavailable = p.connection !== "open" || !p.service?.available;
  const count = p.mode === "full" ? document?.tasks.length ?? 0 : p.selected.length;
  const blocked = Boolean(p.busy) || unavailable || !document || count === 0;
  const openResult = async (result: PlanningHandoff | null) => {
    if (options.runtime_validate) setOptions({ ...options, runtime_validate: false });
    if (!result) return;
    if (result.status !== "dispatched") { setInterrupted(result); return; }
    setScenario(result);
    try { await onRegistered?.(result.chat_id, scope); }
    catch (err) { p.report(err); }
  };
  const saveContinue = async () => {
    const saved = await p.save();
    if (!saved?.document) return;
    if (p.mode === "selected") { setTab("select"); return; }
    await openResult(await p.transfer(saved.document));
  };

  return (
    <section className="flex h-full min-w-0 flex-col" aria-label="任务规划">
      <header className="flex shrink-0 items-center gap-3 border-b border-border px-4 py-3 sm:px-6">
        <Button variant="ghost" size="icon" className="shrink-0 lg:hidden" aria-label="打开侧栏" onClick={onToggleSidebar}><PanelLeft className="h-4 w-4" /></Button>
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
          <ClipboardList aria-hidden="true" className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <h1 className="text-lg font-semibold">任务规划</h1>
          <p className="text-xs text-muted-foreground">填写任务、查看方案，独立生成想定或继续聊天。</p>
        </div>
        {onBackWorkbench && <Button className="ml-auto" variant="outline" size="sm" onClick={onBackWorkbench}><ArrowLeft className="mr-1 h-4 w-4" />任务工作台</Button>}
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        <div className="mx-auto grid max-w-7xl items-start gap-3 lg:grid-cols-[240px_minmax(0,1fr)]">
          <aside className="space-y-2 rounded-md border border-border bg-muted/20 p-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold">当前工作区</h2>
              <Button size="sm" variant="ghost" disabled={p.connection !== "open" || !!p.busy} onClick={() => void p.reload()}>刷新</Button>
            </div>
            <p className="break-all text-xs text-muted-foreground">{scope?.project_path ?? "默认工作区"}</p>
            <WorkspaceProjectPicker isHero scope={scope} defaultScope={workspaces?.default_scope ?? null} controls={workspaces?.controls ?? null}
              disabled={!!p.busy} onChange={onScopeChange} />
            <Button className="w-full" variant="outline" disabled={!!p.busy} onClick={() => onSelectPlan(null)}>新建规划</Button>
            <h2 className="border-t border-border pt-3 text-sm font-semibold">已保存的方案</h2>
            {p.plans.length === 0 && <p className="text-xs text-muted-foreground">这里会显示当前工作区保存的方案。</p>}
            <div className="max-h-52 space-y-1 overflow-y-auto lg:max-h-[45vh]">
              {p.plans.map((plan) => <button key={plan.plan_id} disabled={!!p.busy} onClick={() => onSelectPlan(plan.plan_id)}
                aria-current={planId === plan.plan_id ? "page" : undefined}
                className={`w-full rounded-md border px-2 py-1.5 text-left text-sm ${planId === plan.plan_id ? "border-primary bg-accent" : "border-border bg-background hover:bg-accent"}`}>
                <span className="block truncate">{getPlanningName(plan)}</span>
              </button>)}
            </div>
          </aside>
          <div className="min-w-0 space-y-4">
            {p.connection !== "open" && <p role="alert" className="rounded-lg border p-3 text-sm">连接已断开；重连后将查询原作业，不自动重发生成。草稿仍保留。</p>}
            {p.service?.error && <p role="alert" className="rounded-lg border border-destructive/40 p-3 text-sm text-destructive">{p.service.error.code}：{p.service.error.message}。已保存的规划仍可查看。</p>}
            {p.error && <p role="alert" className="text-sm text-destructive">{p.error}</p>}
            {!planId && <form className="space-y-3 rounded-md border border-border p-4" onSubmit={async (event) => {
              event.preventDefault(); const id = await p.generate(mission, { name, task_id: taskId }); if (id) onSelectPlan(id);
            }}>
              <div className="space-y-1">
                <h2 className="text-base font-semibold">新建任务</h2>
                <p className="text-xs text-muted-foreground">设置任务标识、填写需求，再检查生成的方案。</p>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1">
                  <label htmlFor="planning-name" className="block text-sm font-medium">任务名称</label>
                  <Input id="planning-name" value={name} disabled={!!p.busy} maxLength={80}
                    aria-describedby="planning-name-help" placeholder="留空由系统自动分配" onChange={(event) => setName(event.target.value)} />
                  <p id="planning-name-help" className="text-xs text-muted-foreground">最多 80 字符；留空自动分配名称。</p>
                </div>
                <div className="space-y-1">
                  <label htmlFor="planning-task-id" className="block text-sm font-medium">任务 ID</label>
                  <Input id="planning-task-id" value={taskId} disabled={!!p.busy} maxLength={64} pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,63}"
                    aria-describedby="planning-task-id-help" placeholder="留空由系统自动分配" onChange={(event) => setTaskId(event.target.value)} />
                  <p id="planning-task-id-help" className="text-xs text-muted-foreground">最多 64 字符，以字母或数字开头，仅含字母、数字、下划线、连字符；留空自动分配。</p>
                </div>
              </div>
              <div className="space-y-2">
                <label htmlFor="planning-mission" className="block text-sm font-medium">用自然语言描述任务</label>
                <textarea id="planning-mission" aria-describedby="planning-input-help"
                  className="min-h-40 w-full rounded-lg border border-input bg-background p-3 text-sm leading-relaxed" value={mission}
                  disabled={!!p.busy} maxLength={65536} onChange={(event) => setMission(event.target.value)} placeholder="例如：在 AFSIM 中模拟两辆巡检车沿园区道路行驶；仿真时长 30 分钟，预期效果是两车完成全部巡检点并返回起点。" />
                <p id="planning-input-help" className="text-xs text-muted-foreground">可以写明目标、限制条件和预期效果。预期效果尽量用可判断的条件描述。</p>
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-border pt-4">
                <Button disabled={unavailable || !!p.busy || !mission.trim()} type="submit">{p.busy ?? "生成任务规划"}</Button>
                <p className="text-xs text-muted-foreground">生成期间可稍后回来查看进度。</p>
              </div>
            </form>}
            {p.detail && <div className="space-y-3 rounded-md border border-border p-4">
              <div className="flex flex-wrap items-center gap-3">
                <div className="min-w-0 flex-1">
                  <h2 className="truncate text-base font-semibold">{getPlanningName(p.detail.plan)}</h2>
                  <p className="mt-1 break-all font-mono text-xs text-muted-foreground">任务 ID：{getPlanningTaskId(p.detail.plan)}</p>
                </div>
                <span className="shrink-0 rounded-full border border-border bg-muted/50 px-2.5 py-0.5 text-xs">{invalidDocument || (!document && failedDraft && p.detail.plan.status === "completed") ? "未通过结构检查" : STATUS[p.detail.plan.status]}</span>
                {["queued", "running"].includes(p.detail.plan.status) && <Button size="sm" variant="outline" disabled={!!p.busy || unavailable} onClick={() => void p.cancel()}>取消生成</Button>}
              </div>
              <section className="border-t border-border pt-3" aria-label="原始任务需求">
                <h3 className="text-xs font-medium text-muted-foreground">原始任务需求</h3>
                <p className="mt-1 whitespace-pre-wrap break-words text-sm">{p.detail.plan.mission}</p>
              </section>
              {p.detail.plan.error && <p role="alert" className="text-sm text-destructive">{p.detail.plan.error.message}</p>}
              {!!p.detail.plan.logs?.length && <details open={!document}><summary className="cursor-pointer text-sm">阶段日志</summary>
                <ul className="max-h-40 overflow-y-auto text-xs text-muted-foreground">{p.detail.plan.logs.map((log, i) => <li key={i}>{formatLog(log)}</li>)}</ul></details>}
              {recoverable && <section className="space-y-2 border-t border-border pt-3" aria-label="规划恢复">
                <p className="text-xs text-muted-foreground">重新生成会重新调用当前模型，保留任务名称、任务 ID 和原始需求；不会自动重试。</p>
                <Button size="sm" variant="outline" disabled={unavailable || !!p.busy || p.dirty} onClick={() => void p.retry()}>重新生成规划</Button>
                {p.dirty && <p className="text-sm text-amber-600">有未保存的修改，请先保存草稿或还原原稿，再重新生成。</p>}
                {!failedDraft && <p className="text-sm text-muted-foreground">此前失败未保留模型原稿，可重新生成</p>}
              </section>}
              {!document && failedDraft && <section className="space-y-2 border-t border-border pt-3" aria-label="未通过结构检查的原稿">
                <p className="text-sm text-amber-600">模型原稿未通过结构检查，尚未保存为正式规划，不可交接。检查仅针对结构，不等于仿真通过。</p>
                <ul className="text-xs text-muted-foreground">{failedDraft.validation.errors.map((item, i) => <li key={i}>
                  {Object.hasOwn(DIAGNOSTICS, item.code) ? DIAGNOSTICS[item.code] : "其他结构检查问题"}：{Number.isSafeInteger(item.count) && item.count >= 0 ? item.count : 0} 项
                </li>)}</ul>
                <details open><summary className="cursor-pointer text-sm">查看 / 编辑未通过结构检查的原稿</summary>
                  <textarea aria-label="未通过结构检查的原稿 Markdown" spellCheck={false} disabled={!!p.busy}
                    className="mt-2 min-h-64 w-full rounded-lg border bg-background p-3 font-mono text-sm" value={p.draft} onChange={(event) => p.setDraft(event.target.value)} />
                </details>
                {p.dirty && <span className="text-xs text-amber-600">未保存修改</span>}
                <Button size="sm" variant="outline" disabled={!recoverable || unavailable || !!p.busy} onClick={() => void p.save()}>校验并保存草稿</Button>
              </section>}
              {document && <>
                <div className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-muted/25 px-3 py-2">
                  <label className="text-sm">方案版本 <select aria-label="规划版本" className="rounded-md border bg-background px-2 py-1" value={document.revision} disabled={!!p.busy}
                    onChange={(event) => { if (canLeave()) void p.loadRevision(Number(event.target.value)); }}>
                    {Array.from({ length: p.detail.plan.revision }, (_, i) => <option key={i + 1} value={i + 1}>v{i + 1}</option>)}
                  </select></label>
                  {p.dirty && <span className="text-xs text-amber-600">未保存修改</span>}
                  <Button size="sm" variant="outline" disabled={!!p.busy || unavailable || !p.dirty} onClick={() => void p.save()}><Save className="mr-1 h-3 w-3" />保存新版本</Button>
                  <span className="ml-auto text-xs text-muted-foreground">{document.generation ? `来源生成评分：${document.generation.final_score ?? "—"}` : "人工编辑版；来源评分不作为本版评分"}</span>
                </div>
                <div className="flex gap-2 border-b pb-2" role="tablist" aria-label="规划内容">
                  {([["preview", "预览"], ["edit", "编辑 Markdown"], ["select", "任务选择"]] as const).map(([key, label]) =>
                    <Button size="sm" key={key} role="tab" aria-selected={tab === key} variant={tab === key ? "default" : "ghost"} onClick={() => setTab(key)}>{label}</Button>)}
                </div>
                {tab === "preview" && <section className="space-y-3" aria-label="方案预览">
                  <p className="text-xs text-muted-foreground">核对方案是否覆盖原任务的预期效果。这里展示的是规划内容，不是仿真结果。</p>
                  <div className="overflow-x-auto rounded-lg border p-4"><MarkdownText>{p.draft}</MarkdownText></div>
                </section>}
                {tab === "edit" && <textarea aria-label="完整规划 Markdown" spellCheck={false} disabled={!!p.busy}
                  className="min-h-[28rem] w-full rounded-lg border bg-background p-3 font-mono text-sm" value={p.draft} onChange={(event) => p.setDraft(event.target.value)} />}
                {tab === "select" && <div className="space-y-3">
                  <fieldset className="flex flex-wrap gap-4"><legend className="sr-only">执行范围</legend>
                    <label><input type="radio" name="planning-mode" checked={p.mode === "full"} disabled={!!p.busy} onChange={() => p.setMode("full")} /> 整份规划</label>
                    <label><input type="radio" name="planning-mode" checked={p.mode === "selected"} disabled={!!p.busy} onChange={() => p.setMode("selected")} /> 仅所选任务</label>
                  </fieldset>
                  <p className="text-xs text-muted-foreground">已选 {count} / {document.tasks.length} 条行动。阶段勾选联动全部行动；依赖不会自动扩展。</p>
                  {p.dirty && <p className="text-sm text-amber-600">请先保存并重新选择任务，避免索引错位。</p>}
                  {groups.map(([phaseId, group]) => <fieldset key={phaseId} className="space-y-2 rounded-lg border p-3" disabled={p.mode === "full" || p.dirty || !!p.busy}>
                    <label className="flex gap-2 font-medium"><input type="checkbox" aria-label={`选择阶段 ${group.name}`} checked={group.tasks.every((task) => p.selected.includes(task.id))}
                      onChange={(event) => p.setSelected((current) => event.target.checked ? Array.from(new Set([...current, ...group.tasks.map((t) => t.id)])) : current.filter((id) => !group.tasks.some((t) => t.id === id)))} />{group.name}</label>
                    {group.tasks.map((task) => <label key={task.id} className="flex items-start gap-2 text-sm"><input type="checkbox" className="mt-1" checked={p.selected.includes(task.id)}
                      onChange={(event) => p.setSelected((current) => event.target.checked ? [...current, task.id] : current.filter((id) => id !== task.id))} /><span>{task.unit_name}：{task.text}</span></label>)}
                  </fieldset>)}
                </div>}
                <details><summary className="cursor-pointer text-sm">结构检查报告（不等于仿真通过）</summary><pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(document.validation, null, 2)}</pre></details>
                <div className="space-y-2 border-t border-border pt-3">
                  <h3 className="text-sm font-semibold">生成 AFSIM 想定</h3>
                  <GenerationControls value={options} onChange={setOptions} disabled={!!p.busy} runtimeAvailable={afsimConfigured} />
                  <p className="text-xs text-muted-foreground">使用已保存的方案版本。可以先预览将要交接的内容。</p>
                  <div className="flex flex-wrap gap-2">
                    <Button variant="outline" disabled={blocked || p.dirty} onClick={() => void p.transfer(document, true)}>交接预览</Button>
                    <Button disabled={blocked || p.dirty} onClick={async () => openResult(await p.transfer())}><Send aria-hidden="true" className="mr-2 h-4 w-4" />一键生成想定</Button>
                    {p.dirty && <Button variant="outline" disabled={!!p.busy || unavailable} onClick={() => void saveContinue()}>保存并继续</Button>}
                  </div>
                </div>
                {p.preview && <details open><summary className="text-sm">选中快照预览</summary><p className="my-2 text-xs text-muted-foreground">{p.preview.selection_note}</p>
                  <div className="overflow-x-auto rounded border p-3"><MarkdownText>{p.preview.snapshot_markdown}</MarkdownText></div></details>}
              </>}
            </div>}
            {scenario && <ScenarioWorkspace sessionKey={`websocket:${scenario.chat_id}`} dispatchState={scenario.status}
              onContinueChat={() => void onHandoff(scenario.chat_id, scope).catch(p.report)} onClose={() => setScenario(null)} />}
            {interrupted && <div role="alert" className="rounded-lg border p-3 text-sm">交接状态未确认或聊天跳转失败，未自动重放。请打开已有会话确认是否已经生成。
              <Button className="ml-2" size="sm" onClick={() => void onHandoff(interrupted.chat_id, scope).catch(p.report)}>打开已有会话确认</Button></div>}
          </div>
        </div>
      </div>
    </section>
  );
}

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { checkAfsimSettings, checkPlanningSettings, fetchAfsimCheck, saveAfsimSettings, savePlanningSettings, startAfsimCheck } from "@/lib/api";
import type { AfsimCheckRun, AfsimSettings, PlanningSettingsCheck, SettingsPayload } from "@/lib/types";

const ACTIVE = new Set(["queued", "running"]);

export function SimulationSettings({ token, settings }: { token: string; settings: SettingsPayload }) {
  const [path, setPath] = useState(settings.afsim?.mission_exe ?? "");
  const [timeout, setTimeout] = useState(settings.afsim?.timeout_s ?? 15);
  const [afsim, setAfsim] = useState<AfsimSettings | undefined>(settings.afsim);
  const [savedPath, setSavedPath] = useState(settings.afsim?.mission_exe ?? "");
  const [enabled, setEnabled] = useState(settings.planning?.enabled ?? true);
  const [backend, setBackend] = useState<"embedded" | "http">(settings.planning?.backend ?? "embedded");
  const [apiBase, setApiBase] = useState(settings.planning?.api_base ?? "http://127.0.0.1:8502");
  const [secret, setSecret] = useState("");
  const [run, setRun] = useState<AfsimCheckRun | null>(null);
  const [planningStatus, setPlanningSettingsCheck] = useState<PlanningSettingsCheck | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [restartRequired, setRestartRequired] = useState(false);
  const pathDirty = path !== savedPath || timeout !== (afsim?.timeout_s ?? 15);
  const active = !!run && ACTIVE.has(run.state);
  const planningError = ({ embedded_unavailable: "规划子模块未初始化或依赖缺失。", provider_not_configured: "当前模型尚未配置凭据，请到模型设置中配置。", dependency_missing: "规划子模块未初始化或依赖缺失。", not_configured: backend === "embedded" ? "当前模型尚未配置凭据，请到模型设置中配置。" : "尚未配置服务令牌。", service_unavailable: "规划服务未启动或无法连接。", target_blocked: "地址被网络保护拒绝；需要核对显式授权，未自动放宽保护。", unauthorized: "服务令牌校验失败。", service_timeout: "服务连接超时。" } as Record<string, string>)[planningStatus?.error ?? ""] ?? planningStatus?.error ?? "请启动对应服务并核对地址。";

  useEffect(() => {
    if (!run || !ACTIVE.has(run.state)) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      fetchAfsimCheck(token, run.run_id).then((next) => {
        if (!cancelled) setRun(next);
      }).catch((cause) => {
        if (!cancelled) setError(String(cause instanceof Error ? cause.message : cause));
      });
    }, 800);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [run, token]);

  async function act(action: () => Promise<void>) {
    setBusy(true); setError(""); setMessage("");
    try { await action(); } catch (cause) {
      setError(cause instanceof Error ? cause.message : "操作失败，请检查网关连接。");
    } finally { setBusy(false); }
  }

  return <section className="space-y-6 rounded-xl border border-border bg-card p-5" aria-label="本机仿真与任务规划">
    <div><h2 className="text-lg font-semibold">本机仿真与任务规划</h2><p className="mt-1 text-sm text-muted-foreground">配置网关所在电脑的软件。浏览器与网关在不同电脑时，路径仍指向网关电脑。</p></div>
    <div className="space-y-3">
      <h3 className="font-medium">AFSIM 仿真程序</h3>
      <label className="block text-sm" htmlFor="afsim-path">mission.exe 或安装目录</label>
      <Input id="afsim-path" disabled={busy || active} value={path} onChange={(event) => { setPath(event.target.value); setRun(null); }} placeholder="例如 D:\\afsim2.9.0\\bin\\mission.exe" />
      <p className="text-xs text-muted-foreground">使用命令行仿真引擎 mission.exe，不是 Wizard 编辑器。路径检查不会启动仿真。</p>
      <label className="block text-sm" htmlFor="afsim-timeout">试跑超时（秒）</label>
      <Input id="afsim-timeout" disabled={busy || active} type="number" min={1} max={60} value={timeout} onChange={(event) => { setTimeout(Number(event.target.value)); setRun(null); }} className="max-w-36" />
      <div className="flex flex-wrap gap-2">
        <Button disabled={busy || active || !path.trim() || !Number.isInteger(timeout) || timeout < 1 || timeout > 60} onClick={() => void act(async () => {
          const payload = await saveAfsimSettings(token, path, timeout);
          setAfsim(payload.afsim); setSavedPath(payload.afsim?.mission_exe ?? path); setPath(payload.afsim?.mission_exe ?? path); setRun(null); setMessage("仿真配置已保存。");
        })}>保存仿真配置</Button>
        <Button variant="outline" disabled={busy || active || pathDirty} onClick={() => void act(async () => {
          const payload = await checkAfsimSettings(token); setAfsim(payload.afsim);
        })}>检查路径</Button>
        <Button variant="outline" disabled={busy || active || pathDirty || !afsim?.path_valid} onClick={() => void act(async () => {
          setRun(await startAfsimCheck(token));
        })}>{active ? "正在试跑…" : "运行内置简单想定"}</Button>
      </div>
      {pathDirty && <p className="text-xs text-muted-foreground">先保存，再检查或试跑；历史成功不代表新路径可用。</p>}
      {afsim && !pathDirty && <p role="status" className="text-sm">{afsim.path_valid ? (run?.passed ? "路径有效；内置安装试跑已通过。" : "路径有效；尚需真实试跑验证。") : "未配置有效的仿真程序，请核对本机 mission.exe 路径。"}</p>}
      <p className="text-xs text-muted-foreground">试跑使用固定、短时的两座静止信息亭想定，仅检查安装与启动，不调用大模型。</p>
      {run && <div role="status" className="rounded-lg bg-muted/50 p-3 text-sm space-y-1">
        <p className="font-medium">{active ? "仿真正在运行" : run.passed ? "试跑通过" : "试跑未通过"}</p>
        <p>状态：{run.state} · 退出码：{run.exit_code ?? "待返回"} · 完成标记：{run.simulation_complete_marker ? "有" : "无"}</p>
        <p>错误日志：{run.has_errors ? "检测到错误" : active ? "待检查" : "未检测到错误"}</p>
        {run.error && <p>{run.error}</p>}
        {run.evidence_path && <p className="break-all text-xs text-muted-foreground">证据：{run.evidence_path}</p>}
      </div>}
    </div>
    <div className="space-y-3 border-t border-border pt-5">
      <h3 className="font-medium">任务规划模块</h3>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" disabled={busy} checked={enabled} onChange={(event) => setEnabled(event.target.checked)} />启用任务规划</label>
      <label className="block text-sm" htmlFor="planning-backend">运行方式</label>
      <select id="planning-backend" disabled={busy} className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm" value={backend} onChange={(event) => { setBackend(event.target.value as "embedded" | "http"); setPlanningSettingsCheck(null); }}>
        <option value="embedded">内置规划子模块（共用当前模型）</option><option value="http">独立 HTTP 规划服务</option>
      </select>
      {backend === "embedded" ? <p className="text-xs text-muted-foreground">直接使用仓库内的规划模块及当前模型配置，不需要另启 HTTP 服务或填写专用令牌。默认关闭 RAG。</p> : <>
      <label className="block text-sm" htmlFor="planning-api">服务地址</label>
      <Input id="planning-api" value={apiBase} onChange={(event) => setApiBase(event.target.value)} />
      <label className="block text-sm" htmlFor="planning-secret">服务令牌（留空保留已有配置）</label>
      <Input id="planning-secret" type="password" autoComplete="new-password" value={secret} onChange={(event) => setSecret(event.target.value)} placeholder={settings.planning?.token_configured ? "已有令牌，不显示原值" : "服务需要鉴权时填写"} />
      </>}
      <div className="flex flex-wrap gap-2">
        <Button disabled={busy || active || (backend === "http" && !apiBase.trim())} onClick={() => void act(async () => {
          const payload = await savePlanningSettings(token, enabled, apiBase, backend === "http" ? secret || undefined : undefined, backend);
          setSecret(""); setPlanningSettingsCheck(null); setRestartRequired(!!payload.requires_restart); setMessage("任务规划设置已保存；启用不代表服务已连接。");
        })}>保存规划设置</Button>
        <Button variant="outline" disabled={busy || active} onClick={() => void act(async () => { setPlanningSettingsCheck(await checkPlanningSettings(token)); })}>{backend === "embedded" ? "检查规划模块" : "检查服务连接"}</Button>
      </div>
      {restartRequired && <p className="text-sm text-amber-700 dark:text-amber-400">需要重启网关，使任务规划设置生效。</p>}
      {planningStatus && <p role="status" className="text-sm">{!planningStatus.enabled ? "任务规划未启用。" : planningStatus.available ? "任务规划服务可连接。" : `已启用，但服务不可用：${planningError}`}</p>}
      <p className="text-xs text-muted-foreground">检查使用已保存的配置，不会生成方案或调用模型。模块不可用时，历史规划仍可以查看。</p>
    </div>
    {message && <p role="status" className="text-sm">{message}</p>}
    {error && <p role="alert" className="text-sm text-destructive break-words">{error}</p>}
  </section>;
}

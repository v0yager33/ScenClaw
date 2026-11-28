import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TaskWorkbench } from "@/components/planning/TaskWorkbench";
import { ScenarioWorkspace } from "@/components/planning/ScenarioWorkspace";
import * as api from "@/lib/api";
import type {
  ChatSummary, ConnectionStatus, FilePreviewPayload, PlanningDetail, PlanningIndex,
  PlanningRequest, SessionArtifactsPayload, WebuiThreadPersistedPayload, WorkspaceScopePayload,
} from "@/lib/types";

type Request = Omit<PlanningRequest, "type" | "request_id">;
const rpc = vi.fn<(request: Request) => Promise<unknown>>();
const statusHandlers = new Set<(status: ConnectionStatus) => void>();
const sessionHandlers = new Set<(chatId: string) => void>();
const client = {
  status: "open" as ConnectionStatus,
  planning: <T,>(request: Request) => rpc(request) as Promise<T>,
  onStatus: (handler: (status: ConnectionStatus) => void) => {
    statusHandlers.add(handler);
    return () => { statusHandlers.delete(handler); };
  },
  onSessionUpdate: (handler: (chatId: string) => void) => {
    sessionHandlers.add(handler);
    return () => { sessionHandlers.delete(handler); };
  },
  sendMessage: vi.fn(), newChat: vi.fn(), attach: vi.fn(),
};
vi.mock("@/providers/ClientProvider", () => ({ useClient: () => ({ client, token: "test-token" }) }));
vi.mock("@/lib/api", () => ({ fetchSessionArtifacts: vi.fn(), fetchFilePreview: vi.fn(), fetchWebuiThread: vi.fn() }));
vi.mock("@/components/MarkdownText", () => ({ MarkdownText: ({ children }: { children: string }) => <pre>{children}</pre> }));
vi.mock("@/components/thread/WorkspaceControls", () => ({ WorkspaceProjectPicker: () => null }));

const scope: WorkspaceScopePayload = { project_path: "D:/tasks/current", access_mode: "restricted" };
const planId = "00000000-0000-4000-8000-000000000001";
function plan(revision = 1): PlanningIndex {
  return { plan_id: planId, name: "园区巡检", task_id: "PARK-Inspection_01", mission: "在 AFSIM 中模拟两辆巡检车沿园区道路行驶。".repeat(20), revision, status: "completed", created_at: "offline" };
}
function detail(revision = 5, hash = `latest-hash-${revision}`): PlanningDetail {
  return { plan: plan(revision), document: {
    plan_id: planId, revision, content_hash: hash, markdown: `完整规划 v${revision}`, tasks: [], coa: {}, validation: {},
  } };
}
function session(id = "existing", overrides: Partial<ChatSummary> = {}): ChatSummary {
  return { key: `websocket:${id}`, chatId: id, channel: "websocket", createdAt: "offline", updatedAt: "offline",
    title: `原会话 ${id}`, preview: "已有任务要求", workspaceScope: scope, taskBinding: { has_artifacts: true }, ...overrides };
}
function artifacts(key = "websocket:existing", revision = 1): SessionArtifactsPayload {
  const id = key.slice(key.indexOf(":") + 1);
  return { schema_version: 1, session_key: key, task_path: `scenarios/${id}/task.md`, output_dir: `scenarios/${id}`,
    scenario_paths: [`scenarios/${id}/scenario.txt`], planning: {
      plan_id: planId, bound_revision: 1, latest_revision: 5, mission: "园区巡检",
      versions: [{ revision: 1, content_hash: "bound-hash" }, { revision: 5, content_hash: "latest-hash-5" }],
      document: detail(revision).document,
    } };
}
function file(path: string, content = `本会话文件 ${path}`): FilePreviewPayload {
  return { path, display_path: path, project_path: scope.project_path, language: "text", content, size: content.length, truncated: false };
}
function thread(key: string): WebuiThreadPersistedPayload {
  return { schemaVersion: 1, sessionKey: key, messages: [
    { id: "user", role: "user", content: "原任务要求", createdAt: 1 },
    { id: "answer", role: "assistant", content: `当前反馈 ${key}`, createdAt: 2 },
    { id: "trace", role: "assistant", kind: "trace", content: "不应替代执行反馈的 trace", createdAt: 3 },
  ] };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function respond(request: Request): Promise<unknown> {
  if (request.action === "status") return Promise.resolve({ enabled: true, available: true, poll_interval_s: 2 });
  if (request.action === "list") return Promise.resolve({ plans: [plan()] });
  if (request.action === "get") return Promise.resolve(detail());
  if (request.action === "session_scenario") return Promise.resolve({ session_key: request.session_key, status: "dispatched" });
  if (request.action === "handoff") return Promise.resolve({ plan_id: planId, revision: request.revision, chat_id: "plan-result",
    handoff_id: request.handoff_id, status: "dispatched", coa_path: "scenarios/plan-result/coa.md", output_dir: "scenarios/plan-result" });
  return Promise.reject(new Error(`不应调用 ${request.action}`));
}
function requests(action: Request["action"]) {
  return rpc.mock.calls.map(([request]) => request).filter((request) => request.action === action);
}
async function renderWorkbench(sessions = [session()], afsimConfigured = false) {
  const props = { scope, workspaces: null, sessions, loading: false, afsimConfigured, onNewPlan: vi.fn(), onOpenPlan: vi.fn(),
    onOpenChat: vi.fn(), onRegistered: vi.fn().mockResolvedValue(undefined), onScopeChange: vi.fn(), onToggleSidebar: vi.fn() };
  const view = render(<TaskWorkbench {...props} />);
  await within(screen.getByRole("region", { name: "已保存任务规划" })).findByRole("button", { name: "园区巡检" });
  await waitFor(() => expect(screen.getByRole("button", { name: "一键生成想定" })).toBeEnabled());
  return { ...view, props };
}
function planCard() {
  return within(within(screen.getByRole("region", { name: "已保存任务规划" })).getByRole("button", { name: "园区巡检" }).closest("article")!);
}
function sessionCard(title = "原会话 existing") {
  return within(within(screen.getByRole("region", { name: "已有会话任务" })).getByRole("button", { name: title }).closest("article")!);
}
function expectReadOnly() {
  expect(client.sendMessage).not.toHaveBeenCalled();
  expect(client.newChat).not.toHaveBeenCalled();
  expect(client.attach).not.toHaveBeenCalled();
}

beforeEach(() => {
  localStorage.removeItem("scenclaw.scenario-generation");
  client.status = "open";
  statusHandlers.clear(); sessionHandlers.clear();
  client.sendMessage.mockReset(); client.newChat.mockReset(); client.attach.mockReset();
  rpc.mockReset().mockImplementation(respond);
  vi.mocked(api.fetchSessionArtifacts).mockReset().mockImplementation(async (_token, key, revision) => artifacts(key, revision));
  vi.mocked(api.fetchWebuiThread).mockReset().mockImplementation(async (_token, key) => thread(key));
  vi.mocked(api.fetchFilePreview).mockReset().mockImplementation(async (_token, _key, path) => file(path));
});
afterEach(() => { cleanup(); localStorage.removeItem("scenclaw.scenario-generation"); vi.useRealTimers(); vi.restoreAllMocks(); });

describe("TaskWorkbench 产物优先派发", () => {
  it.each(["handoff", "session_scenario"] as const)("select 改变后 %s RPC 携带所选 options，后续派发不沿用 runtime", async (action) => {
    const { props } = await renderWorkbench([session()], true);
    fireEvent.change(screen.getByLabelText("想定生成模式"), { target: { value: "llm_from_ir" } });
    fireEvent.change(screen.getByLabelText("智能体模式"), { target: { value: "step-back" } });
    expect(screen.getByLabelText("想定生成模式")).toHaveValue("llm_direct");
    fireEvent.click(screen.getByRole("checkbox"));
    expect(requests("handoff")).toHaveLength(0);
    expect(requests("session_scenario")).toHaveLength(0);
    const generate = () => action === "handoff"
      ? planCard().getByRole("button", { name: "一键生成想定" })
      : sessionCard().getByRole("button", { name: "一键转成想定" });

    fireEvent.click(generate());

    await screen.findByRole("region", { name: "想定产物工作区" });
    await waitFor(() => expect(generate()).toBeEnabled());
    expect(requests(action)).toHaveLength(1);
    expect(requests(action)[0]).toMatchObject({ action, workspace_scope: scope,
      scenario_options: { generation_mode: "llm_direct", codegen_strategy: "step-back", runtime_validate: true } });
    if (action === "handoff") {
      expect(requests(action)[0]).toMatchObject({ plan_id: planId, revision: 5, content_hash: "latest-hash-5" });
    } else {
      expect(requests(action)[0]).toMatchObject({ session_key: "websocket:existing" });
    }
    expect(screen.getByRole("checkbox")).not.toBeChecked();
    expect(props.onOpenChat).not.toHaveBeenCalled();
    expectReadOnly();

    fireEvent.change(screen.getByLabelText("智能体模式"), { target: { value: "verify" } });
    fireEvent.click(generate());
    await waitFor(() => expect(requests(action)).toHaveLength(2));
    expect(requests(action)[1]).toMatchObject({ action, workspace_scope: scope,
      scenario_options: { generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: false } });
    const idField = action === "handoff" ? "handoff_id" : "generation_request_id";
    expect(requests(action)[1][idField]).not.toBe(requests(action)[0][idField]);
    await waitFor(() => expect(generate()).toBeEnabled());
  });
  it("现有 session_key 在原会话后台派发，继续聊天才打开原聊天", async () => {
    const existing = session("existing:round-two");
    const { props } = await renderWorkbench([existing]);
    fireEvent.click(sessionCard(existing.title).getByRole("button", { name: "一键转成想定" }));
    const workspace = await screen.findByRole("region", { name: "想定产物工作区" });
    await within(workspace).findByLabelText("想定文件内容");
    expect(requests("session_scenario")).toMatchObject([{ action: "session_scenario", session_key: existing.key,
      workspace_scope: scope, generation_request_id: expect.any(String) }]);
    expect(props.onRegistered).toHaveBeenCalledWith(existing.chatId, scope);
    expect(props.onOpenChat).not.toHaveBeenCalled();
    expect(api.fetchSessionArtifacts).toHaveBeenCalledWith("test-token", existing.key, undefined);
    expect(requests("handoff")).toHaveLength(0);
    expectReadOnly();
    fireEvent.click(within(workspace).getByRole("button", { name: "继续聊天 / 补充要求" }));
    expect(props.onOpenChat).toHaveBeenCalledTimes(1);
    expect(props.onOpenChat).toHaveBeenCalledWith(existing.key);
    expect(requests("session_scenario")).toHaveLength(1);
  });

  it("规划生成先读取 latest，再固定 revision/hash；生成不打开聊天", async () => {
    const { props } = await renderWorkbench();
    expect(planCard().getByRole("heading", { name: "园区巡检" })).toBeInTheDocument();
    expect(planCard().queryByText(/v1|规划已就绪|关联会话/)).not.toBeInTheDocument();
    fireEvent.click(planCard().getByRole("button", { name: "一键生成想定" }));
    const workspace = await screen.findByRole("region", { name: "想定产物工作区" });
    expect(requests("get")).toEqual([{ action: "get", plan_id: planId, workspace_scope: scope }]);
    expect(requests("handoff")).toMatchObject([{ action: "handoff", plan_id: planId, revision: 5, content_hash: "latest-hash-5",
      selected_task_ids: null, handoff_id: expect.any(String), workspace_scope: scope }]);
    expect(props.onRegistered).toHaveBeenCalledWith("plan-result", scope);
    expect(props.onOpenChat).not.toHaveBeenCalled();
    expectReadOnly();
    fireEvent.click(within(workspace).getByRole("button", { name: "继续聊天 / 补充要求" }));
    expect(props.onOpenChat).toHaveBeenCalledTimes(1);
    expect(props.onOpenChat).toHaveBeenCalledWith("websocket:plan-result");
  });

  it("仅按 plan_id 绑定会话标题，限制工作区；绑定版本和继续聊天只保留在会话区", async () => {
    const linked = session("linked", { title: "无关名称", taskBinding: { has_artifacts: true, plan_id: planId, revision: 2 },
      workspaceScope: { ...scope, project_path: "d:\\TASKS\\CURRENT\\" } });
    const { props } = await renderWorkbench([
      linked,
      session("same-title", { title: "园区巡检", taskBinding: { has_artifacts: true, plan_id: "other-plan", revision: 8 } }),
      session("legacy", { title: "园区巡检", preview: planId, taskBinding: null }),
      session("ordinary", { title: "普通聊天标题", taskBinding: null }),
      session("other-workspace", { title: "外部同规划", workspaceScope: { ...scope, project_path: "D:/tasks/other" },
        taskBinding: { has_artifacts: true, plan_id: planId, revision: 9 } }),
    ]);
    const card = planCard();
    expect(card.queryByText(/关联会话|v2|v8|无关名称/)).not.toBeInTheDocument();
    expect(card.queryByRole("button", { name: "继续聊天" })).not.toBeInTheDocument();
    expect(card.queryByRole("button", { name: "查看想定" })).not.toBeInTheDocument();
    expect(screen.queryByText("外部同规划")).not.toBeInTheDocument();
    const sessions = within(screen.getByRole("region", { name: "已有会话任务" }));
    expect(sessions.queryByRole("button", { name: "无关名称" })).not.toBeInTheDocument();
    expect(sessions.getByRole("button", { name: "普通聊天标题" })).toBeInTheDocument();
    const titles = sessions.getAllByRole("button", { name: "园区巡检" });
    expect(titles).toHaveLength(3);
    const linkedCard = within(titles[0].closest("article")!);
    expect(linkedCard.getByText(/规划 v2/)).toBeInTheDocument();
    expect(within(titles[1].closest("article")!).getByText(/规划 v8/)).toBeInTheDocument();
    expect(within(titles[2].closest("article")!).queryByText(/规划 v/)).not.toBeInTheDocument();
    fireEvent.click(linkedCard.getByRole("button", { name: "查看任务与想定" }));
    await waitFor(() => expect(api.fetchSessionArtifacts).toHaveBeenCalledWith("test-token", linked.key, undefined));
    expect(props.onOpenChat).not.toHaveBeenCalled();
    expect(requests("handoff")).toHaveLength(0);
    fireEvent.click(linkedCard.getByRole("button", { name: "聊天历史 / 继续要求" }));
    expect(props.onOpenChat).toHaveBeenCalledWith(linked.key);
  });

  it("未绑定和活跃会话禁用生成；断线后所有派发禁用，仍能查看资料", async () => {
    await renderWorkbench([
      session("legacy", { taskBinding: null }), session("unbound", { taskBinding: { has_artifacts: false } }),
      session("active", { runStartedAt: 123 }), session(),
    ]);
    for (const id of ["legacy", "unbound", "active"]) {
      const card = sessionCard(`原会话 ${id}`);
      const button = card.getByRole("button", { name: "一键转成想定" });
      expect(button).toBeDisabled(); fireEvent.click(button);
      expect(card.getByRole("button", { name: "查看任务与想定" })).toBeEnabled();
    }
    expect(requests("session_scenario")).toHaveLength(0);
    act(() => { client.status = "closed"; for (const handler of statusHandlers) handler("closed"); });
    expect(sessionCard().getByRole("button", { name: "一键转成想定" })).toBeDisabled();
    expect(planCard().getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    expectReadOnly();
  });

  it("规划无版本或服务不可用不允许派发", async () => {
    rpc.mockImplementation((request) => request.action === "list" ? Promise.resolve({ plans: [plan(0)] }) : respond(request));
    const props = { scope, workspaces: null, sessions: [], loading: false, onNewPlan: vi.fn(), onOpenPlan: vi.fn(),
      onOpenChat: vi.fn(), onRegistered: vi.fn().mockResolvedValue(undefined), onScopeChange: vi.fn(), onToggleSidebar: vi.fn() };
    render(<TaskWorkbench {...props} />);
    await screen.findByRole("button", { name: "园区巡检" });
    expect(planCard().getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    rpc.mockImplementation((request) => request.action === "status"
      ? Promise.resolve({ enabled: true, available: false, error: { code: "offline", message: "服务不可用" } }) : respond(request));
    fireEvent.click(screen.getByRole("button", { name: "刷新规划" }));
    await screen.findByText(/服务不可用/);
    expect(planCard().getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    expect(planCard().getByRole("button", { name: "打开规划" })).toBeEnabled();
    expect(requests("handoff")).toHaveLength(0);
  });

  it("重复点击只派发一次，失败不自动重发，显式重试复用 session 幂等 ID", async () => {
    const pending = deferred<unknown>();
    rpc.mockImplementation((request) => request.action === "session_scenario" ? pending.promise : respond(request));
    const { props } = await renderWorkbench();
    const generate = sessionCard().getByRole("button", { name: "一键转成想定" });
    act(() => { fireEvent.click(generate); fireEvent.click(generate); });
    await waitFor(() => expect(requests("session_scenario")).toHaveLength(1));
    expect(planCard().getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    await act(async () => { pending.reject(new Error("派发超时，未确认")); });
    await screen.findByRole("alert");
    expect(requests("session_scenario")).toHaveLength(1);
    expect(props.onRegistered).not.toHaveBeenCalled();
    rpc.mockImplementation(respond);
    fireEvent.click(sessionCard().getByRole("button", { name: "一键转成想定" }));
    await screen.findByRole("region", { name: "想定产物工作区" });
    const calls = requests("session_scenario");
    expect(calls).toHaveLength(2);
    expect(calls[1].generation_request_id).toBe(calls[0].generation_request_id);
    expect(props.onOpenChat).not.toHaveBeenCalled();
  });

  it("规划双击不重复读取/派发；同快照显式重试复用 ID，latest 变化使用新 ID", async () => {
    const pending = deferred<PlanningDetail>();
    rpc.mockImplementation((request) => request.action === "get" ? pending.promise : respond(request));
    await renderWorkbench();
    const button = planCard().getByRole("button", { name: "一键生成想定" });
    act(() => { fireEvent.click(button); fireEvent.click(button); });
    expect(requests("get")).toHaveLength(1);
    expect(requests("handoff")).toHaveLength(0);
    rpc.mockImplementation((request) => request.action === "handoff" ? Promise.reject(new Error("交接超时")) : respond(request));
    await act(async () => { pending.resolve(detail()); });
    await screen.findByText("交接超时");
    expect(requests("handoff")).toHaveLength(1);
    rpc.mockImplementation(respond);
    fireEvent.click(planCard().getByRole("button", { name: "一键生成想定" }));
    await screen.findByRole("region", { name: "想定产物工作区" });
    expect(requests("handoff")[1].handoff_id).toBe(requests("handoff")[0].handoff_id);
    await waitFor(() => expect(planCard().getByRole("button", { name: "一键生成想定" })).toBeEnabled());
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(detail(6, "new-latest-hash")) : respond(request));
    fireEvent.click(planCard().getByRole("button", { name: "一键生成想定" }));
    await waitFor(() => expect(requests("handoff")).toHaveLength(3));
    expect(requests("handoff")[2]).toMatchObject({ revision: 6, content_hash: "new-latest-hash" });
    expect(requests("handoff")[2].handoff_id).not.toBe(requests("handoff")[1].handoff_id);
  });

  it("规划为单行短名与必要按钮，不显示长需求、状态版本或重复关联列表", async () => {
    await renderWorkbench([session("linked", { taskBinding: { has_artifacts: true, plan_id: planId, revision: 1 } })]);
    const saved = screen.getByRole("region", { name: "已保存任务规划" });
    const card = planCard();
    expect(card.getByRole("heading", { name: "园区巡检" })).toBeInTheDocument();
    expect(card.getByRole("button", { name: "园区巡检" })).toHaveClass("truncate");
    expect(saved).not.toHaveTextContent(plan().mission);
    expect(saved).not.toHaveTextContent(/规划已就绪|v1|关联会话|原会话 linked/);
    expect(card.getAllByRole("button").map((button) => button.textContent)).toEqual(["园区巡检", "打开规划", "一键生成想定"]);
    expect(card.queryByRole("paragraph")).not.toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "已有会话任务" })).getByRole("button", { name: "聊天历史 / 继续要求" })).toBeInTheDocument();
    expectReadOnly();
  });

  it("名字和 ID 搜索覆盖规划与绑定会话，普通聊天标题不改", async () => {
    await renderWorkbench([session("linked", { title: "原始长需求会话标题", taskBinding: { has_artifacts: true, plan_id: planId, revision: 1 } }),
      session("ordinary", { title: "普通聊天标题", taskBinding: null })]);
    const search = screen.getByRole("textbox", { name: "搜索任务" });
    expect(sessionCard("普通聊天标题").getByRole("button", { name: "普通聊天标题" })).toBeInTheDocument();
    for (const value of ["巡检", "park-inspection_01"]) {
      fireEvent.change(search, { target: { value } });
      expect(planCard().getByRole("button", { name: "园区巡检" })).toBeInTheDocument();
      expect(sessionCard("园区巡检").getByRole("button", { name: "园区巡检" })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "普通聊天标题" })).not.toBeInTheDocument();
    }
    fireEvent.change(search, { target: { value: "" } });
    expect(sessionCard("普通聊天标题").getByRole("button", { name: "普通聊天标题" })).toBeInTheDocument();
    expectReadOnly();
  });

  it("旧规划和绑定会话使用 UUID 派生名称与 ID 搜索，不拿长需求冒充名称", async () => {
    const id = "abcdef01-2345-4000-8000-123456789abc";
    const legacy: PlanningIndex = { plan_id: id, mission: plan().mission, revision: 1, status: "completed", created_at: "offline" };
    rpc.mockImplementation((request) => request.action === "list" ? Promise.resolve({ plans: [legacy] }) : respond(request));
    const onOpenPlan = vi.fn();
    render(<TaskWorkbench scope={scope} workspaces={null} sessions={[session("linked", { taskBinding: { has_artifacts: true, plan_id: id, revision: 1 } })]}
      loading={false} onNewPlan={vi.fn()} onOpenPlan={onOpenPlan} onOpenChat={vi.fn()} onRegistered={vi.fn().mockResolvedValue(undefined)}
      onScopeChange={vi.fn()} onToggleSidebar={vi.fn()} />);
    const saved = within(screen.getByRole("region", { name: "已保存任务规划" }));
    expect(await saved.findByRole("button", { name: "仿真任务 ABCDEF01" })).toHaveTextContent(/^仿真任务 ABCDEF01$/);
    expect(sessionCard("仿真任务 ABCDEF01").getByRole("button", { name: "仿真任务 ABCDEF01" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "已保存任务规划" })).not.toHaveTextContent(legacy.mission);
    fireEvent.change(screen.getByRole("textbox", { name: "搜索任务" }), { target: { value: "sim-abcdef01234540008000123456789abc" } });
    expect(saved.getByRole("button", { name: "仿真任务 ABCDEF01" })).toBeInTheDocument();
    expect(sessionCard("仿真任务 ABCDEF01").getByRole("button", { name: "仿真任务 ABCDEF01" })).toBeInTheDocument();
    fireEvent.click(saved.getByRole("button", { name: "打开规划" }));
    expect(onOpenPlan).toHaveBeenCalledWith(id);
    expectReadOnly();
  });

  it("搜索过滤规划与会话，显示空状态，清空后恢复原任务", async () => {
    const { props } = await renderWorkbench();
    const search = screen.getByRole("textbox", { name: "搜索任务" });
    fireEvent.change(search, { target: { value: "不存在的任务" } });
    expect(screen.getByText("没有匹配的规划。")).toBeInTheDocument();
    expect(screen.getByText(/没有匹配的会话/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "园区巡检" })).not.toBeInTheDocument();
    fireEvent.change(search, { target: { value: "原会话" } });
    expect(sessionCard().getByRole("button", { name: "原会话 existing" })).toBeInTheDocument();
    expect(screen.getByText("没有匹配的规划。")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "" } });
    fireEvent.click(planCard().getByRole("button", { name: "打开规划" }));
    expect(props.onOpenPlan).toHaveBeenCalledWith(planId);
    fireEvent.click(screen.getByRole("button", { name: "新建任务规划" }));
    expect(props.onNewPlan).toHaveBeenCalledTimes(1);
    expect(requests("handoff")).toHaveLength(0);
    expectReadOnly();
  });

  it("空工作区提示新建任务，不主动创建聊天", async () => {
    rpc.mockImplementation((request) => request.action === "list" ? Promise.resolve({ plans: [] }) : respond(request));
    render(<TaskWorkbench scope={scope} workspaces={null} sessions={[]} loading={false} onNewPlan={vi.fn()} onOpenPlan={vi.fn()}
      onOpenChat={vi.fn()} onRegistered={vi.fn().mockResolvedValue(undefined)} onScopeChange={vi.fn()} onToggleSidebar={vi.fn()} />);
    await screen.findByText(/当前工作区还没有任务规划/);
    expect(screen.getByText(/没有匹配的会话；新建任务不会清空已有聊天/)).toBeInTheDocument();
    expect(requests("create")).toHaveLength(0);
    expectReadOnly();
  });
});

describe("ScenarioWorkspace 只读与迟到响应隔离", () => {
  it("新入口自动替换占位预览，但刷新不覆盖用户手选文件", async () => {
    render(<ScenarioWorkspace sessionKey="websocket:existing" onContinueChat={vi.fn()} onClose={vi.fn()} />);
    expect(await screen.findByLabelText("想定文件内容")).toHaveTextContent("scenarios/existing/scenario.txt");
    const newer = "scenarios/existing/version_002/scenario.txt";
    vi.mocked(api.fetchSessionArtifacts).mockResolvedValue({ ...artifacts(), scenario_paths: [newer, ...artifacts().scenario_paths] });
    fireEvent.click(screen.getByRole("button", { name: "刷新想定产物" }));
    await waitFor(() => expect(screen.getByLabelText("想定文件内容")).toHaveTextContent(newer));
    expect(screen.getByRole("button", { name: "version_002/scenario.txt" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "任务文档" }));
    await waitFor(() => expect(screen.getByLabelText("想定文件内容")).toHaveTextContent("scenarios/existing/task.md"));
    fireEvent.click(screen.getByRole("button", { name: "刷新想定产物" }));
    await waitFor(() => expect(api.fetchFilePreview).toHaveBeenLastCalledWith("test-token", "websocket:existing", "scenarios/existing/task.md"));
    expect(screen.getByLabelText("想定文件内容")).toHaveTextContent("scenarios/existing/task.md");
    expectReadOnly();
  });

  it("同会话早发晚到的刷新不能覆盖更新后的产物", async () => {
    const old = deferred<SessionArtifactsPayload>();
    vi.mocked(api.fetchSessionArtifacts).mockReturnValueOnce(old.promise);
    render(<ScenarioWorkspace sessionKey="websocket:existing" onContinueChat={vi.fn()} onClose={vi.fn()} />);
    const newer = "scenarios/existing/version_002/scenario.txt";
    vi.mocked(api.fetchSessionArtifacts).mockResolvedValue({ ...artifacts(), scenario_paths: [newer] });
    fireEvent.click(screen.getByRole("button", { name: "刷新想定产物" }));
    expect(await screen.findByLabelText("想定文件内容")).toHaveTextContent(newer);
    await act(async () => { old.resolve(artifacts()); });
    expect(screen.getByLabelText("想定文件内容")).toHaveTextContent(newer);
    expect(screen.queryByRole("button", { name: "scenario.txt" })).not.toBeInTheDocument();
    expectReadOnly();
  });

  it("只读原会话产物、文件和非 trace 反馈，换历史版本不发送或创建聊天", async () => {
    const onContinueChat = vi.fn(); const onClose = vi.fn();
    const view = render(<ScenarioWorkspace sessionKey="websocket:existing" onContinueChat={onContinueChat} onClose={onClose} />);
    expect(await screen.findByLabelText("想定文件内容")).toHaveTextContent("scenarios/existing/scenario.txt");
    expect(api.fetchSessionArtifacts).toHaveBeenCalledWith("test-token", "websocket:existing", undefined);
    expect(api.fetchWebuiThread).toHaveBeenCalledWith("test-token", "websocket:existing", { limit: 30 });
    expect(api.fetchFilePreview).toHaveBeenCalledWith("test-token", "websocket:existing", "scenarios/existing/scenario.txt");
    fireEvent.click(screen.getByText("Agent 最近反馈"));
    expect(screen.getByText("当前反馈 websocket:existing")).toBeInTheDocument();
    expect(screen.queryByText("不应替代执行反馈的 trace")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("本会话规划历史 · 绑定 v1"));
    expect(screen.getByText("完整规划 v1")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("产物关联规划版本"), { target: { value: "5" } });
    await screen.findByText("完整规划 v5");
    expect(api.fetchSessionArtifacts).toHaveBeenLastCalledWith("test-token", "websocket:existing", 5);
    expect(screen.getByText(/仅查看历史，不修改生成来源/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "任务文档" }));
    await waitFor(() => expect(screen.getByLabelText("想定文件内容")).toHaveTextContent("scenarios/existing/task.md"));
    expect(onContinueChat).not.toHaveBeenCalled();
    expect(rpc).not.toHaveBeenCalled(); expectReadOnly();
    fireEvent.click(screen.getByRole("button", { name: "继续聊天 / 补充要求" }));
    expect(onContinueChat).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "关闭想定产物" }));
    expect(onClose).toHaveBeenCalledTimes(1);
    view.unmount();
    expect(sessionHandlers.size).toBe(0);
  });

  it("旧会话无绑定不展示其它任务，刷新及原会话更新也仅执行 read API", async () => {
    vi.mocked(api.fetchSessionArtifacts).mockResolvedValue({ ...artifacts(), task_path: null, output_dir: null, scenario_paths: [], planning: null });
    render(<ScenarioWorkspace sessionKey="websocket:legacy" dispatchState="interrupted" onContinueChat={vi.fn()} onClose={vi.fn()} />);
    await screen.findByText(/旧会话未绑定产物目录/);
    expect(screen.getByRole("status")).toHaveTextContent("派发未确认；未自动重发");
    expect(api.fetchFilePreview).not.toHaveBeenCalled();
    expect(screen.queryByLabelText("产物关联规划版本")).not.toBeInTheDocument();
    const initial = vi.mocked(api.fetchSessionArtifacts).mock.calls.length;
    act(() => { for (const handler of sessionHandlers) handler("other"); });
    expect(api.fetchSessionArtifacts).toHaveBeenCalledTimes(initial);
    await act(async () => { for (const handler of sessionHandlers) handler("legacy"); });
    expect(api.fetchSessionArtifacts).toHaveBeenCalledTimes(initial + 1);
    fireEvent.click(screen.getByRole("button", { name: "刷新想定产物" }));
    await waitFor(() => expect(api.fetchSessionArtifacts).toHaveBeenCalledTimes(initial + 2));
    expect(rpc).not.toHaveBeenCalled(); expectReadOnly();
  });

  it("换会话后旧 artifacts/thread 晚到不能覆盖当前文件和反馈", async () => {
    const lateArtifacts = deferred<SessionArtifactsPayload>();
    const lateThread = deferred<WebuiThreadPersistedPayload | null>();
    vi.mocked(api.fetchSessionArtifacts).mockImplementation(async (_token, key) => key === "websocket:old" ? lateArtifacts.promise : artifacts(key));
    vi.mocked(api.fetchWebuiThread).mockImplementation(async (_token, key) => key === "websocket:old" ? lateThread.promise : thread(key));
    const props = { onContinueChat: vi.fn(), onClose: vi.fn() };
    const view = render(<ScenarioWorkspace sessionKey="websocket:old" {...props} />);
    view.rerender(<ScenarioWorkspace sessionKey="websocket:new" {...props} />);
    expect(await screen.findByLabelText("想定文件内容")).toHaveTextContent("scenarios/new/scenario.txt");
    await act(async () => { lateArtifacts.resolve(artifacts("websocket:old")); lateThread.resolve(thread("websocket:old")); });
    expect(screen.getByLabelText("想定文件内容")).toHaveTextContent("scenarios/new/scenario.txt");
    fireEvent.click(screen.getByText("Agent 最近反馈"));
    expect(screen.getByText("当前反馈 websocket:new")).toBeInTheDocument();
    expect(screen.queryByText("当前反馈 websocket:old")).not.toBeInTheDocument();
    expect(api.fetchFilePreview).not.toHaveBeenCalledWith("test-token", "websocket:old", expect.any(String));
    expectReadOnly();
  });

  it("换会话后旧 file-preview 晚到不覆盖新会话文件", async () => {
    const lateFile = deferred<FilePreviewPayload>();
    vi.mocked(api.fetchFilePreview).mockImplementation(async (_token, key, path) => key === "websocket:old" ? lateFile.promise : file(path));
    const props = { onContinueChat: vi.fn(), onClose: vi.fn() };
    const view = render(<ScenarioWorkspace sessionKey="websocket:old" {...props} />);
    await waitFor(() => expect(api.fetchFilePreview).toHaveBeenCalledWith("test-token", "websocket:old", "scenarios/old/scenario.txt"));
    view.rerender(<ScenarioWorkspace sessionKey="websocket:new" {...props} />);
    expect(await screen.findByLabelText("想定文件内容")).toHaveTextContent("scenarios/new/scenario.txt");
    await act(async () => { lateFile.resolve(file("scenarios/old/scenario.txt", "旧会话迟到文件")); });
    expect(screen.getByLabelText("想定文件内容")).toHaveTextContent("scenarios/new/scenario.txt");
    expect(screen.queryByText("旧会话迟到文件")).not.toBeInTheDocument();
    expectReadOnly();
  });
});

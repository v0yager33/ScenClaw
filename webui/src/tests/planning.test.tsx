import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { PlanningView } from "@/components/planning/PlanningView";
import { usePlanning } from "@/hooks/usePlanning";
import { useSessions } from "@/hooks/useSessions";
import { listSessions } from "@/lib/api";
import { PlanningRpcError } from "@/lib/nanobot-client";
import type {
  ConnectionStatus, PlanningDetail, PlanningHandoff, PlanningPreview, PlanningRequest,
  WorkspaceScopePayload,
} from "@/lib/types";

type Request = Omit<PlanningRequest, "type" | "request_id">;
const rpc = vi.fn<(request: Request) => Promise<unknown>>();
const statusHandlers = new Set<(status: ConnectionStatus) => void>();
const scope: WorkspaceScopePayload = { project_path: "/tmp/planning-workspace", access_mode: "restricted" };
const planId = "00000000-0000-4000-8000-000000000001";
const markdown = "# 完整规划\n\n## 实体清单\n侦察单元\n\n## 地理参考\n区域 G1\n\n## 附加约束\n保留未知章节";
const client = {
  status: "open" as ConnectionStatus,
  planning: <T,>(request: Request) => rpc(request) as Promise<T>,
  onStatus: (handler: (status: ConnectionStatus) => void) => {
    statusHandlers.add(handler);
    return () => { statusHandlers.delete(handler); };
  },
  onSessionUpdate: () => () => {},
  newChat: vi.fn(),
};

vi.mock("@/providers/ClientProvider", () => ({ useClient: () => ({ client, token: "offline" }) }));
vi.mock("@/lib/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/api")>(),
  listSessions: vi.fn(),
}));
vi.mock("@/components/MarkdownText", () => ({ MarkdownText: ({ children }: { children: string }) => <pre>{children}</pre> }));
vi.mock("@/components/thread/WorkspaceControls", () => ({ WorkspaceProjectPicker: () => null }));
// 页面/hook 回归不读取 HTTP 产物；真实只读工作区另有聚焦测试。
vi.mock("@/components/planning/ScenarioWorkspace", () => ({
  ScenarioWorkspace: ({ sessionKey, onContinueChat }: { sessionKey: string; onContinueChat: () => void }) =>
    <section aria-label="想定产物工作区"><span>{sessionKey}</span><button onClick={onContinueChat}>继续聊天 / 补充要求</button></section>,
}));

function detail(revision = 1, text = markdown): PlanningDetail {
  return {
    plan: { plan_id: planId, mission: "离线规划任务", revision, status: "completed", created_at: "offline" },
    document: {
      plan_id: planId, revision, markdown: text, content_hash: `hash-${revision}`,
      coa: {}, validation: { structural_only: true },
      tasks: [
        { id: "P1:U1:0", phase_id: "P1", phase_name: "侦察阶段", unit_id: "U1", unit_name: "侦察单元", action_index: 0, text: "侦察区域 G1" },
        { id: "P1:U1:1", phase_id: "P1", phase_name: "侦察阶段", unit_id: "U1", unit_name: "侦察单元", action_index: 1, text: "报告目标" },
        { id: "P2:U1:0", phase_id: "P2", phase_name: "撤离阶段", unit_id: "U1", unit_name: "侦察单元", action_index: 0, text: "安全撤离" },
      ],
      ...(revision === 1 ? { generation: { final_score: 0.8 } } : { source_revision: 1 }),
    },
  };
}

const failedMarkdown = "# 未通过结构检查的原稿\n\n保留原始文本，不自动修复。";
function failedDetail(status: PlanningDetail["plan"]["status"] = "failed", withDraft = true): PlanningDetail {
  return {
    plan: {
      plan_id: planId, name: "软件恢复测试", task_id: "RECOVERY-01", mission: "  原始软件恢复需求\n请保留空白  ",
      revision: 0, status, created_at: "offline",
      error: { code: "invalid_references", message: "规划存在重复 ID 或悬空引用" },
      ...(withDraft ? { failed_draft: {
        markdown: failedMarkdown, content_hash: "failed-hash",
        validation: { valid: false, errors: [{ code: "invalid_matrix_reference", count: 2 }], warnings: [], scope: "structure_only" },
      } } : {}),
    }, document: null,
  };
}
function recoveredDetail(text: string): PlanningDetail {
  return {
    plan: { ...failedDetail().plan, revision: 1, status: "completed", failed_draft: undefined, error: null },
    document: {
      plan_id: planId, revision: 1, markdown: text, content_hash: "recovered-hash", coa: {},
      validation: { valid: true, scope: "structure_only" },
      tasks: [{ id: "P1:U1:0", phase_id: "P1", phase_name: "处理阶段", unit_id: "U1", unit_name: "检查项", action_index: 0, text: "记录结果" }],
    },
  };
}

function handoff(revision = 1): PlanningHandoff {
  return {
    plan_id: planId, revision, chat_id: "scenario-chat", handoff_id: "offline-handoff",
    status: "dispatched", coa_path: "scenarios/offline-handoff/coa.md", output_dir: "scenarios/offline-handoff",
  };
}

function respond(request: Request): Promise<unknown> {
  if (request.action === "status") return Promise.resolve({ enabled: true, available: true, poll_interval_s: 2 });
  if (request.action === "list") return Promise.resolve({ plans: [detail().plan] });
  if (request.action === "get" || request.action === "create") return Promise.resolve(detail(request.revision));
  if (request.action === "save") return Promise.resolve(detail((request.base_revision ?? 1) + 1, request.markdown));
  if (request.action === "handoff" && request.preview) {
    const preview: PlanningPreview = {
      snapshot_markdown: "固定选中快照：实体清单、地理参考、所选行动", snapshot_hash: "snapshot-hash",
      selected_task_ids: request.selected_task_ids ?? detail().document!.tasks.map((task) => task.id),
      selection_note: "未选择的依赖请在原聊天澄清",
    };
    return Promise.resolve(preview);
  }
  if (request.action === "handoff") return Promise.resolve(handoff(request.revision));
  return Promise.resolve({ ...detail(), plan: { ...detail().plan, status: "cancelled" } });
}

function emitStatus(status: ConnectionStatus) {
  act(() => {
    client.status = status;
    for (const handler of statusHandlers) handler(status);
  });
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function renderPage(id: string | null = planId) {
  const props = {
    planId: id, scope, workspaces: null, onSelectPlan: vi.fn(), onHandoff: vi.fn().mockResolvedValue(undefined),
    onScopeChange: vi.fn(), onToggleSidebar: vi.fn(), onLeaveGuardChange: vi.fn(),
  };
  return { ...render(<PlanningView {...props} />), props };
}

beforeEach(() => {
  client.status = "open";
  statusHandlers.clear();
  rpc.mockReset().mockImplementation(respond);
  client.newChat.mockReset();
  vi.mocked(listSessions).mockReset().mockResolvedValue([]);
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("规划页面与固定版本选择", () => {
  it("填写独立名称与 ID，trim 身份但保留原始需求，只导航到服务返回的规划", async () => {
    const { props } = renderPage(null);
    const submit = await screen.findByRole("button", { name: "生成任务规划" });
    const input = screen.getByLabelText("用自然语言描述任务");
    const name = screen.getByRole("textbox", { name: "任务名称" });
    const taskId = screen.getByRole("textbox", { name: "任务 ID" });
    expect(input).toHaveAccessibleDescription(/预期效果/);
    expect(input).toHaveAttribute("placeholder", expect.stringContaining("AFSIM"));
    expect(name).toHaveAttribute("maxlength", "80");
    expect(taskId).toHaveAttribute("maxlength", "64");
    expect(taskId).toHaveAttribute("pattern", "[A-Za-z0-9][A-Za-z0-9_\\-]{0,63}");
    expect(name).toHaveAccessibleDescription(/留空自动分配/);
    expect(taskId).toHaveAccessibleDescription(/留空自动分配/);
    const mission = "  在 AFSIM 中模拟园区巡检车，30 分钟内完成全部巡检点。\n保留原始需求空白。  ";
    fireEvent.change(name, { target: { value: "  园区巡检  " } });
    fireEvent.change(taskId, { target: { value: "PARK-Inspection_01" } });
    fireEvent.change(input, { target: { value: mission } });
    await waitFor(() => expect(submit).toBeEnabled());
    fireEvent.click(submit);
    await waitFor(() => expect(props.onSelectPlan).toHaveBeenCalledWith(planId));
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "create", mission, name: "园区巡检", task_id: "PARK-Inspection_01", generation_request_id: expect.any(String), workspace_scope: scope }));
  });

  it("身份留空提交自动分配；旧响应使用稳定名称和 ID，而非需求截断", async () => {
    const { props, rerender } = renderPage(null);
    const submit = await screen.findByRole("button", { name: "生成任务规划" });
    expect(screen.getByLabelText("任务名称")).not.toBeRequired();
    expect(screen.getByLabelText("任务 ID")).not.toBeRequired();
    fireEvent.change(screen.getByLabelText("任务名称"), { target: { value: "   " } });
    fireEvent.change(screen.getByLabelText("用自然语言描述任务"), { target: { value: "园区非作战仿真需求" } });
    await waitFor(() => expect(submit).toBeEnabled());
    fireEvent.click(submit);
    await waitFor(() => expect(props.onSelectPlan).toHaveBeenCalledWith(planId));
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "create", name: "", task_id: "" }));
    rerender(<PlanningView {...props} planId={planId} />);
    expect(await screen.findByRole("heading", { name: "仿真任务 00000000" })).toBeInTheDocument();
    expect(screen.getByText("任务 ID：SIM-00000000000040008000000000000001")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "仿真任务 00000000" })).toHaveTextContent(/^仿真任务 00000000$/);
    expect(screen.getByRole("region", { name: "原始任务需求" })).toHaveTextContent(detail().plan.mission);
  });

  it.each([true, false])("已保存列表仅短名，详情显示 ID 并完整保留长需求（有名称：%s）", async (named) => {
    const id = "abcdef01-2345-4000-8000-123456789abc";
    const mission = "  园区巡检仿真需求，保留全部说明。\n".repeat(30);
    const saved: PlanningDetail = { ...detail(), plan: { ...detail().plan, plan_id: id, mission,
      ...(named ? { name: "园区巡检", task_id: "PARK_01" } : {}) } };
    rpc.mockImplementation((request) => request.action === "list" ? Promise.resolve({ plans: [saved.plan] })
      : request.action === "get" ? Promise.resolve(saved) : respond(request));
    renderPage(id);
    const name = named ? "园区巡检" : "仿真任务 ABCDEF01";
    const title = await screen.findByRole("button", { name });
    expect(title).toHaveTextContent(new RegExp(`^${name}$`));
    expect(title).not.toHaveTextContent(/园区巡检仿真需求|已完成|第 1 版/);
    expect(title.querySelector("span")).toHaveClass("truncate");
    expect(screen.getByRole("heading", { name })).toBeInTheDocument();
    expect(screen.getByText(`任务 ID：${named ? "PARK_01" : "SIM-ABCDEF01234540008000123456789ABC"}`)).toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "原始任务需求" })).getByText(mission, { normalizer: (text) => text })).toHaveTextContent(/保留全部说明/);
    expect(rpc.mock.calls.some(([request]) => ["create", "save"].includes(request.action))).toBe(false);
  });

  it("生成失败后修改名称再次提交，相同需求不会沿用原 request ID", async () => {
    rpc.mockImplementation((request) => request.action === "create"
      ? Promise.reject(new PlanningRpcError("timeout", "生成超时")) : respond(request));
    const { props } = renderPage(null);
    const submit = await screen.findByRole("button", { name: "生成任务规划" });
    const mission = "相同的园区巡检仿真需求";
    fireEvent.change(screen.getByLabelText("用自然语言描述任务"), { target: { value: mission } });
    fireEvent.change(screen.getByLabelText("任务名称"), { target: { value: "巡检一" } });
    await waitFor(() => expect(submit).toBeEnabled());
    fireEvent.click(submit);
    await screen.findByText(/生成超时/);
    expect(props.onSelectPlan).not.toHaveBeenCalled();
    const creates = () => rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "create");
    expect(creates()).toHaveLength(1);
    rpc.mockImplementation(respond);
    fireEvent.change(screen.getByLabelText("任务名称"), { target: { value: "巡检二" } });
    fireEvent.click(screen.getByRole("button", { name: "生成任务规划" }));
    await waitFor(() => expect(props.onSelectPlan).toHaveBeenCalledWith(planId));
    expect(creates()).toHaveLength(2);
    expect(creates()[1]).toMatchObject({ mission, name: "巡检二", task_id: "" });
    expect(creates()[1].generation_request_id).not.toBe(creates()[0].generation_request_id);
  });

  it("阶段联动与逐行动取消产生绑定版本的预览和交接", async () => {
    const { props } = renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    const preview = screen.getByRole("region", { name: "方案预览" });
    expect(preview).toHaveTextContent(/不是仿真结果/);
    fireEvent.click(screen.getByRole("tab", { name: "任务选择" }));
    fireEvent.click(screen.getByRole("radio", { name: "仅所选任务" }));
    expect(screen.getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    fireEvent.click(screen.getByLabelText("选择阶段 侦察阶段"));
    expect(screen.getByText(/已选 2 \/ 3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: "侦察单元：报告目标" }));
    expect(screen.getByText(/已选 1 \/ 3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "交接预览" }));
    await screen.findByText(/固定选中快照/);
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "handoff", preview: true, revision: 1, content_hash: "hash-1", selected_task_ids: ["P1:U1:0"] }));
    await waitFor(() => expect(screen.getByRole("button", { name: "一键生成想定" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "一键生成想定" }));
    expect(await screen.findByRole("region", { name: "想定产物工作区" })).toHaveTextContent("websocket:scenario-chat");
    expect(props.onHandoff).not.toHaveBeenCalled();
    expect(client.newChat).not.toHaveBeenCalled();
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "handoff", revision: 1, selected_task_ids: ["P1:U1:0"], handoff_id: expect.any(String) }));
    fireEvent.click(screen.getByRole("button", { name: "继续聊天 / 补充要求" }));
    await waitFor(() => expect(props.onHandoff).toHaveBeenCalledWith("scenario-chat", scope));
    expect(rpc.mock.calls.filter(([request]) => request.action === "handoff" && !request.preview)).toHaveLength(1);
  });

  it("保存并继续交接整份新版本，保留完整 Markdown 并移除旧评分", async () => {
    const { props } = renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    fireEvent.click(screen.getByRole("tab", { name: "编辑 Markdown" }));
    const edited = `${markdown}\n人工补充实体与地理约束`;
    fireEvent.change(screen.getByRole("textbox", { name: "完整规划 Markdown" }), { target: { value: edited } });
    expect(screen.getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "交接预览" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "保存并继续" }));
    expect(await screen.findByRole("region", { name: "想定产物工作区" })).toHaveTextContent("websocket:scenario-chat");
    expect(props.onHandoff).not.toHaveBeenCalled();
    expect(client.newChat).not.toHaveBeenCalled();
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "save", base_revision: 1, markdown: edited }));
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "handoff", revision: 2, content_hash: "hash-2", selected_task_ids: null }));
    expect(screen.getByRole("combobox", { name: "规划版本" })).toHaveValue("2");
    expect(screen.getByText(/人工编辑版；来源评分不作为本版评分/)).toBeInTheDocument();
  });

  it("部分模式保存后清空旧行动索引，必须重新选择", async () => {
    renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    fireEvent.click(screen.getByRole("tab", { name: "任务选择" }));
    fireEvent.click(screen.getByRole("radio", { name: "仅所选任务" }));
    fireEvent.click(screen.getByLabelText("选择阶段 侦察阶段"));
    fireEvent.click(screen.getByRole("tab", { name: "编辑 Markdown" }));
    fireEvent.change(screen.getByRole("textbox", { name: "完整规划 Markdown" }), { target: { value: `${markdown}\n修改行动` } });
    fireEvent.click(screen.getByRole("button", { name: "保存并继续" }));
    await screen.findByText(/已选 0 \/ 3/);
    expect(screen.getByRole("button", { name: "一键生成想定" })).toBeDisabled();
    expect(rpc.mock.calls.some(([request]) => request.action === "handoff")).toBe(false);
  });

  it("冲突保留草稿；取消离开与版本切换都不丢失编辑", async () => {
    rpc.mockImplementation((request) => request.action === "save"
      ? Promise.reject(new PlanningRpcError("version_conflict", "已有更新版本")) : respond(request));
    const { props } = renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    fireEvent.click(screen.getByRole("tab", { name: "编辑 Markdown" }));
    const input = screen.getByRole("textbox", { name: "完整规划 Markdown" });
    fireEvent.change(input, { target: { value: `${markdown}\n保留用户草稿` } });
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const guard = props.onLeaveGuardChange.mock.calls.at(-1)?.[0] as () => boolean;
    expect(guard()).toBe(false);
    fireEvent.change(screen.getByRole("combobox", { name: "规划版本" }), { target: { value: "1" } });
    fireEvent.click(screen.getByRole("button", { name: "保存新版本" }));
    await screen.findByText(/version_conflict/);
    expect(input).toHaveValue(`${markdown}\n保留用户草稿`);
    expect(confirm).toHaveBeenCalledTimes(2);
    expect(rpc.mock.calls.filter(([request]) => request.action === "get")).toHaveLength(1);
  });

  it("中断来源可打开已有会话，跳转失败不自动重放", async () => {
    rpc.mockImplementation((request) => request.action === "handoff" ? Promise.resolve({ ...handoff(), status: "interrupted" }) : respond(request));
    const { props } = renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    fireEvent.click(screen.getByRole("button", { name: "一键生成想定" }));
    await screen.findByRole("button", { name: "打开已有会话确认" });
    expect(props.onHandoff).not.toHaveBeenCalled();
    props.onHandoff.mockRejectedValueOnce(new Error("聊天暂不可达"));
    fireEvent.click(screen.getByRole("button", { name: "打开已有会话确认" }));
    await screen.findByText("聊天暂不可达");
    expect(rpc.mock.calls.filter(([request]) => request.action === "handoff")).toHaveLength(1);
  });

  it("服务不可用仍能查看已保存规划，交接显示禁用", async () => {
    rpc.mockImplementation((request) => request.action === "status" ? Promise.resolve({ enabled: true, available: false, poll_interval_s: 2, error: { code: "authentication_failed", message: "令牌校验失败" } }) : respond(request));
    renderPage();
    await screen.findByText(markdown, { normalizer: (text) => text });
    expect(await screen.findByText(/authentication_failed/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "一键生成想定" })).toBeDisabled();
  });
});

describe("失败规划的显式恢复", () => {
  it.each(["failed", "cancelled", "timed_out", "interrupted"] as const)("旧 %s 规划无原稿时仅提供显式重新生成，不伪造文档", async (status) => {
    const failed = failedDetail(status, false);
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failed) : respond(request));
    renderPage();
    const retry = await screen.findByRole("button", { name: "重新生成规划" });
    await waitFor(() => expect(retry).toBeEnabled());
    expect(screen.getByText("此前失败未保留模型原稿，可重新生成")).toBeInTheDocument();
    expect(screen.getByText(/重新调用当前模型.*任务名称.*任务 ID.*原始需求/)).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "未通过结构检查的原稿 Markdown" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "校验并保存草稿" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "一键生成想定" })).not.toBeInTheDocument();
    emitStatus("closed");
    expect(retry).toBeDisabled();
    emitStatus("open");
    await waitFor(() => expect(retry).toBeEnabled());
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "save", "handoff"].includes(request.action))).toBe(false);
  });

  it("失败原稿只显示有限中文诊断与计数，未知 code 不泄漏引用", async () => {
    const failed = failedDetail();
    const categories = [
      ["duplicate_unit_id", "实体 ID 重复"], ["duplicate_phase_id", "阶段 ID 重复"],
      ["duplicate_effect_id", "效果 ID 重复"], ["duplicate_decision_id", "决策 ID 重复"],
      ["unknown_effect_unit", "效果引用的实体不存在"], ["unknown_decision_phase", "决策引用的阶段不存在"],
      ["duplicate_matrix_cell", "行动矩阵单元格重复"], ["invalid_matrix_reference", "行动矩阵引用无效"],
      ["empty_action", "行动为空"], ["ambiguous_alias", "别名不明确"],
      ["sensitive://internal-reference", "其他结构检查问题"], ["constructor", "其他结构检查问题"],
    ];
    failed.plan.failed_draft!.validation.errors = categories.map(([code], i) => ({ code, count: i + 1 }));
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failed) : respond(request));
    renderPage();
    expect(await screen.findByRole("textbox", { name: "未通过结构检查的原稿 Markdown" })).toHaveValue(failedMarkdown);
    for (const [, label] of categories) expect(screen.getAllByText(new RegExp(label)).length).toBeGreaterThan(0);
    expect(screen.getByText("其他结构检查问题：11 项")).toBeInTheDocument();
    expect(screen.getByText("其他结构检查问题：12 项")).toBeInTheDocument();
    expect(screen.queryByText(/sensitive:\/\/internal-reference|constructor|duplicate_unit_id/)).not.toBeInTheDocument();
    expect(screen.getByText(/尚未保存为正式规划，不可交接/)).toBeInTheDocument();
    expect(screen.queryByText("已完成")).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "规划版本" })).not.toBeInTheDocument();
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "save", "handoff"].includes(request.action))).toBe(false);
  });

  it("base0 保存验证失败保留编辑，成功后才显示正式文档及交接且不带生成评分", async () => {
    const edited = `${failedMarkdown}\n用户编辑的软件结构草稿`;
    let rejectSave = true;
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "save" ? rejectSave
        ? Promise.reject(new PlanningRpcError("invalid_references", "结构检查未通过"))
        : Promise.resolve(recoveredDetail(request.markdown!)) : respond(request));
    const { props } = renderPage();
    const input = await screen.findByRole("textbox", { name: "未通过结构检查的原稿 Markdown" });
    fireEvent.change(input, { target: { value: edited } });
    expect(screen.getByRole("button", { name: "重新生成规划" })).toBeDisabled();
    expect(screen.getByText(/请先保存草稿或还原原稿/)).toBeInTheDocument();
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const guard = props.onLeaveGuardChange.mock.calls.at(-1)?.[0] as () => boolean;
    expect(guard()).toBe(false);
    expect(confirm).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "校验并保存草稿" }));
    await screen.findByText(/结构检查未通过/);
    expect(input).toHaveValue(edited);
    expect(screen.queryByText("已完成")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "一键生成想定" })).not.toBeInTheDocument();
    expect(rpc).toHaveBeenCalledWith(expect.objectContaining({ action: "save", plan_id: planId, base_revision: 0, markdown: edited }));
    rejectSave = false;
    fireEvent.click(screen.getByRole("button", { name: "校验并保存草稿" }));
    expect(await screen.findByRole("button", { name: "一键生成想定" })).toBeEnabled();
    expect(screen.getByRole("combobox", { name: "规划版本" })).toHaveValue("1");
    expect(screen.getByText("已完成")).toBeInTheDocument();
    expect(screen.getByText(/人工编辑版；来源评分不作为本版评分/)).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "未通过结构检查的原稿 Markdown" })).not.toBeInTheDocument();
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "handoff"].includes(request.action))).toBe(false);
  });

  it("保存响应 valid:false 不能消耗用户草稿或成为已完成文档", async () => {
    const edited = `${failedMarkdown}\n仍需校验的用户编辑`;
    const invalid = recoveredDetail(edited);
    invalid.document!.validation.valid = false;
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "save" ? Promise.resolve(invalid) : respond(request));
    renderPage();
    const input = await screen.findByRole("textbox", { name: "未通过结构检查的原稿 Markdown" });
    fireEvent.change(input, { target: { value: edited } });
    fireEvent.click(screen.getByRole("button", { name: "校验并保存草稿" }));
    await screen.findByText(/草稿未通过结构检查，未保存/);
    expect(input).toHaveValue(edited);
    expect(screen.queryByText("已完成")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "一键生成想定" })).not.toBeInTheDocument();
  });

  it("读取到无效 document 时也不显示完成或交接", async () => {
    const invalid = recoveredDetail(failedMarkdown);
    invalid.document!.validation.valid = false;
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(invalid) : respond(request));
    renderPage();
    expect(await screen.findByText("未通过结构检查")).toBeInTheDocument();
    expect(screen.queryByText("已完成")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "一键生成想定" })).not.toBeInTheDocument();
  });

  it("重试接受后保持原身份与需求，busy 与运行状态禁止并发点击", async () => {
    const pending = deferred<PlanningDetail>();
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "retry" ? pending.promise : respond(request));
    const { props } = renderPage();
    const button = await screen.findByRole("button", { name: "重新生成规划" });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    expect(button).toBeDisabled();
    fireEvent.click(button);
    const retries = rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "retry");
    expect(retries).toHaveLength(1);
    expect(retries[0]).toEqual({ action: "retry", plan_id: planId, generation_request_id: expect.any(String), workspace_scope: scope });
    await act(async () => { pending.resolve(failedDetail("queued")); });
    expect(screen.queryByRole("button", { name: "重新生成规划" })).not.toBeInTheDocument();
    expect(screen.getByText("排队中")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "校验并保存草稿" })).toBeDisabled();
    expect(screen.getByRole("heading", { name: "软件恢复测试" })).toBeInTheDocument();
    expect(screen.getByText("任务 ID：RECOVERY-01")).toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "原始任务需求" })).getByText(failedDetail().plan.mission, { normalizer: (text) => text })).toBeInTheDocument();
    expect(props.onSelectPlan).not.toHaveBeenCalled();
    expect(rpc.mock.calls.some(([request]) => ["create", "save", "handoff"].includes(request.action))).toBe(false);
  });

  it("scope 服务不可用时失败原稿仍可看，恢复操作禁用", async () => {
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "status" ? Promise.resolve({ enabled: true, available: false, poll_interval_s: 2 }) : respond(request));
    renderPage();
    expect(await screen.findByRole("textbox", { name: "未通过结构检查的原稿 Markdown" })).toHaveValue(failedMarkdown);
    expect(screen.getByRole("button", { name: "重新生成规划" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "校验并保存草稿" })).toBeDisabled();
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "save", "handoff"].includes(request.action))).toBe(false);
  });

  it("兼容 embedded 与旧 HTTP 日志，过滤未知 message 并避免 undefined 和空点", async () => {
    const failed = failedDetail();
    failed.plan.logs = [
      { at: "embedded-time", message: "failed" },
      { ts: "http-time", stage: "prepare", type: "start" },
      { at: "preferred-time", ts: "ignored-time", message: "queued", stage: "ignored-stage", type: "ignored-type" },
      { at: "fallback-time", message: "sensitive://log-reference", stage: "validate", type: "error" },
      { message: "constructor" }, {}, { ts: "time-only" }, { type: "type-only" },
    ];
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failed) : respond(request));
    renderPage();
    const summary = await screen.findByText("阶段日志");
    const items = within(summary.closest("details")!).getAllByRole("listitem").map((item) => item.textContent);
    expect(items).toEqual(["embedded-time · 失败", "http-time · prepare · start", "preferred-time · 排队中",
      "fallback-time · validate · error", "暂无日志详情", "暂无日志详情", "time-only", "type-only"]);
    expect(summary.closest("details")).not.toHaveTextContent(/undefined|sensitive:\/\/|constructor|ignored/);
    expect(items.every((item) => item && !/^\s*·|·\s*$/.test(item))).toBe(true);
  });
});

describe("规划 hook 生命周期", () => {
  it("apply 接收迟到失败原稿，刷新或重连不覆盖 dirty 编辑", async () => {
    let current = failedDetail("failed", false);
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(current) : respond(request));
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.plan.status).toBe("failed"));
    expect(result.current.draft).toBe("");
    expect(result.current.dirty).toBe(false);
    current = failedDetail();
    await act(async () => { await result.current.reload(); });
    expect(result.current.draft).toBe(failedMarkdown);
    expect(result.current.dirty).toBe(false);
    const edited = `${failedMarkdown}\n离线用户编辑`;
    act(() => result.current.setDraft(edited));
    expect(result.current.isDirty()).toBe(true);
    current = failedDetail();
    current.plan.failed_draft!.content_hash = "changed-hash";
    current.plan.failed_draft!.markdown = "服务端的新失败原稿";
    emitStatus("closed");
    expect(result.current.draft).toBe(edited);
    emitStatus("open");
    await waitFor(() => expect(result.current.detail?.plan.failed_draft?.content_hash).toBe("changed-hash"));
    expect(result.current.draft).toBe(edited);
    expect(result.current.dirty).toBe(true);
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "save", "handoff"].includes(request.action))).toBe(false);
  });

  it("retry 网络失败复用 UUID，接受后清缓存；查询和重连不自动重试", async () => {
    let attempts = 0;
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "retry" ? ++attempts === 1
        ? Promise.reject(new PlanningRpcError("timeout", "网络未确认"))
        : Promise.resolve(failedDetail()) : respond(request));
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.plan.status).toBe("failed"));
    await act(async () => { await result.current.retry(); });
    expect(result.current.error).toContain("网络未确认");
    await act(async () => { await result.current.reload(); });
    emitStatus("closed");
    emitStatus("open");
    await waitFor(() => expect(result.current.service?.available).toBe(true));
    expect(attempts).toBe(1);
    await act(async () => { await result.current.retry(); });
    await act(async () => { await result.current.retry(); });
    const retries = rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "retry");
    expect(retries).toHaveLength(3);
    expect(retries[0].generation_request_id).toMatch(/^[0-9a-f]{8}-[0-9a-f-]{27}$/i);
    expect(retries[1].generation_request_id).toBe(retries[0].generation_request_id);
    expect(retries[2].generation_request_id).not.toBe(retries[1].generation_request_id);
    expect(retries.every((request) => request.plan_id === planId && !request.mission && !request.name && !request.task_id)).toBe(true);
  });

  it.each(["queued", "running", "completed"] as const)("%s 状态 hook 也拒绝 retry；active failed_draft 不允许 base0 保存", async (status) => {
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail(status)) : respond(request));
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.plan.status).toBe(status));
    await act(async () => { await result.current.retry(); });
    await act(async () => { await result.current.save(); });
    expect(rpc.mock.calls.some(([request]) => ["retry", "save"].includes(request.action))).toBe(false);
  });

  it("dirty 或服务不可用时 hook 拒绝重新生成，失败原稿不可交接", async () => {
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail()) : respond(request));
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.plan.status).toBe("failed"));
    act(() => result.current.setDraft(`${failedMarkdown}\n用户编辑`));
    await act(async () => { await result.current.retry(); });
    expect(result.current.error).toContain("未保存的修改");
    await act(async () => { await result.current.transfer(); });
    expect(result.current.error).toContain("请先校验并保存规划");
    act(() => result.current.setDraft(failedMarkdown));
    emitStatus("closed");
    await act(async () => { await result.current.retry(); });
    expect(result.current.error).toContain("当前不可用");
    expect(rpc.mock.calls.some(([request]) => ["retry", "handoff"].includes(request.action))).toBe(false);
  });

  it.each(["plan", "workspace"] as const)("切换 %s 清空草稿与 retry 缓存，UUID 不跨绑定复用", async (switchBy) => {
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve({ ...failedDetail(), plan: { ...failedDetail().plan, plan_id: request.plan_id! } })
      : request.action === "retry" ? Promise.reject(new PlanningRpcError("timeout", "网络未确认")) : respond(request));
    const original = { workspace: scope, id: planId };
    const { result, rerender } = renderHook(({ workspace, id }) => usePlanning(workspace, id), { initialProps: original });
    await waitFor(() => expect(result.current.detail?.plan.status).toBe("failed"));
    await act(async () => { await result.current.retry(); });
    act(() => result.current.setDraft("未保存的用户草稿"));
    const next = switchBy === "plan" ? { ...original, id: "00000000-0000-4000-8000-000000000002" }
      : { ...original, workspace: { ...scope, project_path: "/tmp/recovery-other" } };
    rerender(next);
    await waitFor(() => expect(result.current.detail?.plan.plan_id).toBe(next.id));
    expect(result.current.draft).toBe(failedMarkdown);
    expect(result.current.dirty).toBe(false);
    expect(result.current.error).toBeNull();
    await act(async () => { await result.current.retry(); });
    rerender(original);
    await waitFor(() => expect(result.current.service?.available).toBe(true));
    await act(async () => { await result.current.retry(); });
    const retries = rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "retry");
    expect(retries).toHaveLength(3);
    expect(new Set(retries.map((request) => request.generation_request_id)).size).toBe(3);
    expect(retries[1]).toMatchObject({ plan_id: next.id, workspace_scope: next.workspace });
  });

  it("断连使迟到保存过期，保留失败原稿编辑且不自动重发", async () => {
    const pendingSave = deferred<PlanningDetail>();
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(failedDetail())
      : request.action === "save" ? pendingSave.promise : respond(request));
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.plan.status).toBe("failed"));
    const edited = `${failedMarkdown}\n断连时保留编辑`;
    act(() => result.current.setDraft(edited));
    let saving!: Promise<PlanningDetail | null>;
    act(() => { saving = result.current.save(); });
    expect(result.current.busy).toBe("保存");
    emitStatus("closed");
    expect(result.current.busy).toBeNull();
    emitStatus("open");
    await act(async () => {});
    await act(async () => { pendingSave.resolve(recoveredDetail(edited)); expect(await saving).toBeNull(); });
    expect(result.current.detail?.document).toBeNull();
    expect(result.current.draft).toBe(edited);
    expect(result.current.dirty).toBe(true);
    expect(result.current.error).toBeNull();
    expect(rpc.mock.calls.filter(([request]) => request.action === "save")).toHaveLength(1);
    expect(rpc.mock.calls.some(([request]) => ["create", "retry", "handoff"].includes(request.action))).toBe(false);
  });

  it("切计划后旧 retry 的迟到结果不能覆盖新计划或清除新 busy", async () => {
    const oldRetry = deferred<PlanningDetail>();
    const newRetry = deferred<PlanningDetail>();
    const nextId = "00000000-0000-4000-8000-000000000002";
    const forId = (id: string) => ({ ...failedDetail(), plan: { ...failedDetail().plan, plan_id: id } });
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(forId(request.plan_id!))
      : request.action === "retry" ? request.plan_id === planId ? oldRetry.promise : newRetry.promise : respond(request));
    const { result, rerender } = renderHook(({ id }) => usePlanning(scope, id), { initialProps: { id: planId } });
    await waitFor(() => expect(result.current.detail?.plan.plan_id).toBe(planId));
    let oldOperation!: Promise<PlanningDetail | null>;
    act(() => { oldOperation = result.current.retry(); });
    rerender({ id: nextId });
    await waitFor(() => expect(result.current.detail?.plan.plan_id).toBe(nextId));
    let newOperation!: Promise<PlanningDetail | null>;
    act(() => { newOperation = result.current.retry(); });
    await act(async () => { oldRetry.resolve(recoveredDetail("迟到响应")); expect(await oldOperation).toBeNull(); });
    expect(result.current.detail?.plan.plan_id).toBe(nextId);
    expect(result.current.busy).toBe("重新生成");
    expect(result.current.error).toBeNull();
    await act(async () => { newRetry.resolve(forId(nextId)); await newOperation; });
    expect(result.current.busy).toBeNull();
    expect(result.current.draft).toBe(failedMarkdown);
  });

  it("断线保留草稿，重连只查询原规划及版本", async () => {
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.document?.revision).toBe(1));
    act(() => result.current.setDraft(`${markdown}\n离线编辑`));
    emitStatus("closed");
    expect(result.current.dirty).toBe(true);
    const before = rpc.mock.calls.length;
    emitStatus("open");
    await waitFor(() => expect(rpc.mock.calls.slice(before).some(([request]) => request.action === "get")).toBe(true));
    expect(result.current.draft).toBe(`${markdown}\n离线编辑`);
    expect(rpc).toHaveBeenLastCalledWith(expect.objectContaining({ action: "get", plan_id: planId, revision: 1 }));
    expect(rpc.mock.calls.some(([request]) => request.action === "create")).toBe(false);
  });

  it("显式生成重试和重复交接复用各自幂等 ID，不自动重发", async () => {
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.document?.revision).toBe(1));
    rpc.mockImplementationOnce(() => Promise.reject(new PlanningRpcError("timeout", "超时")));
    await act(async () => { await result.current.generate("相同任务"); });
    await act(async () => { await result.current.generate("相同任务"); });
    const creates = rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "create");
    expect(creates).toHaveLength(2);
    expect(creates[0].generation_request_id).toBe(creates[1].generation_request_id);
    await act(async () => { await result.current.transfer(); });
    await act(async () => { await result.current.transfer(); });
    const transfers = rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "handoff");
    expect(transfers).toHaveLength(2);
    expect(transfers[0].handoff_id).toBe(transfers[1].handoff_id);
  });

  it.each(["name", "task_id", "mission"] as const)("生成失败后仅改变 %s 会使用新的幂等 ID，身份 trim 不影响重试", async (field) => {
    const { result } = renderHook(() => usePlanning(scope, null));
    await waitFor(() => expect(result.current.service?.available).toBe(true));
    rpc.mockImplementation((request) => request.action === "create"
      ? Promise.reject(new PlanningRpcError("timeout", "生成超时")) : respond(request));
    const mission = "  相同巡检需求\n  ";
    await act(async () => { await result.current.generate(mission, { name: "  巡检一  ", task_id: "  PARK-01  " }); });
    await act(async () => { await result.current.generate(mission, { name: "巡检一", task_id: "PARK-01" }); });
    const creates = () => rpc.mock.calls.map(([request]) => request).filter((request) => request.action === "create");
    expect(creates()).toHaveLength(2);
    expect(creates()[0]).toMatchObject({ mission, name: "巡检一", task_id: "PARK-01" });
    expect(creates()[1].generation_request_id).toBe(creates()[0].generation_request_id);
    rpc.mockImplementation(respond);
    await act(async () => { await result.current.generate(field === "mission" ? `${mission}新需求` : mission,
      { name: field === "name" ? "巡检二" : "巡检一", task_id: field === "task_id" ? "PARK-02" : "PARK-01" }); });
    expect(creates()).toHaveLength(3);
    expect(creates()[2].generation_request_id).not.toBe(creates()[0].generation_request_id);
    expect(creates()[2].mission).toBe(field === "mission" ? `${mission}新需求` : mission);
  });

  it("版本切换清空选项与预览", async () => {
    const { result } = renderHook(() => usePlanning(scope, planId));
    await waitFor(() => expect(result.current.detail?.document?.revision).toBe(1));
    act(() => { result.current.setMode("selected"); result.current.setSelected(["P1:U1:0"]); });
    await act(async () => { await result.current.transfer(undefined, true); });
    expect(result.current.preview).not.toBeNull();
    await act(async () => { await result.current.loadRevision(2); });
    expect(result.current.selected).toEqual([]);
    expect(result.current.preview).toBeNull();
  });

  it("作业进行时轮询，断线和卸载停止，完成后不再轮询", async () => {
    vi.useFakeTimers();
    let running = true;
    rpc.mockImplementation((request) => request.action === "get" ? Promise.resolve(running
      ? { ...detail(), plan: { ...detail().plan, revision: 0, status: "running" }, document: null }
      : detail()) : respond(request));
    const { result, unmount } = renderHook(() => usePlanning(scope, planId));
    await act(async () => {});
    expect(result.current.detail?.plan.status).toBe("running");
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    const gets = () => rpc.mock.calls.filter(([request]) => request.action === "get").length;
    expect(gets()).toBe(2);
    emitStatus("closed");
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(gets()).toBe(2);
    emitStatus("open");
    await act(async () => {});
    running = false;
    await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
    expect(result.current.detail?.plan.status).toBe("completed");
    const completedGets = gets();
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(gets()).toBe(completedGets);
    unmount();
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(gets()).toBe(completedGets);
  });

  it("旧工作区的迟到结果或错误都不污染新工作区", async () => {
    const lateGet = deferred<PlanningDetail>();
    const lateList = deferred<{ plans: [] }>();
    rpc.mockImplementation((request) => request.workspace_scope?.project_path === scope.project_path
      ? request.action === "get" ? lateGet.promise : request.action === "list" ? lateList.promise : respond(request)
      : respond(request));
    const { result, rerender } = renderHook(({ workspace }) => usePlanning(workspace, planId), { initialProps: { workspace: scope } });
    rerender({ workspace: { ...scope, project_path: "/tmp/other-workspace" } });
    await waitFor(() => expect(result.current.detail?.document?.revision).toBe(1));
    await act(async () => { lateGet.resolve(detail(9, "过期内容")); lateList.reject(new Error("旧工作区错误")); });
    expect(result.current.detail?.document?.markdown).toBe(markdown);
    expect(result.current.error).toBeNull();
  });
});

describe("原会话列表的交接恢复", () => {
  it("刷新失败与迟到空列表不移除已确认会话，服务返回后使用权威行", async () => {
    const { result } = renderHook(() => useSessions());
    await waitFor(() => expect(result.current.loading).toBe(false));
    act(() => result.current.rememberChat("scenario-chat", scope));
    vi.mocked(listSessions).mockRejectedValueOnce(new Error("列表暂不可达"));
    await act(async () => { await result.current.refresh(); });
    expect(result.current.error).toBe("列表暂不可达");
    expect(result.current.sessions[0]).toMatchObject({ chatId: "scenario-chat", workspaceScope: scope });
    await act(async () => { await result.current.refresh(); });
    expect(result.current.sessions).toHaveLength(1);
    const row = { ...result.current.sessions[0], title: "已生成想定", preview: "首轮错误与反馈" };
    vi.mocked(listSessions).mockResolvedValueOnce([row]);
    await act(async () => { await result.current.refresh(); });
    expect(result.current.sessions).toEqual([row]);
    expect(client.newChat).not.toHaveBeenCalled();
  });
});

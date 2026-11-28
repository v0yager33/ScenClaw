import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SessionArtifactsPanel } from "@/components/thread/SessionArtifactsPanel";
import { fetchSessionArtifacts } from "@/lib/api";
import type { SessionArtifactsPayload } from "@/lib/types";

vi.mock("@/lib/api", () => ({ fetchSessionArtifacts: vi.fn() }));
vi.mock("@/components/MarkdownText", () => ({ MarkdownText: ({ children }: { children: string }) => <pre>{children}</pre> }));

function data(revision = 1): SessionArtifactsPayload {
  return { schema_version: 1, session_key: "websocket:one", task_path: "scenarios/sessions/one/task.md", output_dir: "scenarios/sessions/one", scenario_paths: ["scenarios/sessions/one/scenario.txt"], planning: {
    plan_id: "plan-one", bound_revision: 1, latest_revision: 2, mission: "社区签到任务", versions: [{ revision: 1, content_hash: "hash1" }, { revision: 2, content_hash: "hash2" }], document: { plan_id: "plan-one", revision, content_hash: `hash${revision}`, markdown: `社区规划v${revision}`, tasks: [], coa: {}, validation: {} },
  } };
}
beforeEach(() => { vi.mocked(fetchSessionArtifacts).mockReset().mockImplementation(async (_token, _key, revision) => data(revision)); });
afterEach(cleanup);

describe("会话资料侧板", () => {
  it("保持对话挂载，按当前会话读取历史，不改变会话", async () => {
    const close = vi.fn(); const open = vi.fn();
    render(<><textarea aria-label="聊天输入" defaultValue="未发送的文字" /><SessionArtifactsPanel token="test-token" sessionKey="websocket:one" onClose={close} onOpenFile={open} /></>);
    await screen.findByText("社区规划v1");
    fireEvent.change(screen.getByLabelText("规划版本"), { target: { value: "2" } });
    await screen.findByText("社区规划v2");
    expect(fetchSessionArtifacts).toHaveBeenLastCalledWith("test-token", "websocket:one", 2);
    expect(screen.getByLabelText("聊天输入")).toHaveValue("未发送的文字");
    fireEvent.click(screen.getByRole("button", { name: "scenario.txt" }));
    expect(open).toHaveBeenCalledWith("scenarios/sessions/one/scenario.txt");
    expect(close).not.toHaveBeenCalled();
  });
  it("旧会话无绑定不会用其它会话的历史代替", async () => {
    vi.mocked(fetchSessionArtifacts).mockResolvedValue({ ...data(), task_path: null, output_dir: null, scenario_paths: [], planning: null });
    render(<SessionArtifactsPanel token="test-token" sessionKey="websocket:legacy" onClose={vi.fn()} onOpenFile={vi.fn()} />);
    await screen.findByText("此旧会话尚未绑定任务资料。");
    expect(screen.queryByLabelText("规划版本")).not.toBeInTheDocument();
    expect(fetchSessionArtifacts).toHaveBeenCalledWith("test-token", "websocket:legacy", undefined);
  });
  it("切换会话时丢弃旧会话的晚到响应", async () => {
    let resolveOld!: (value: SessionArtifactsPayload) => void;
    vi.mocked(fetchSessionArtifacts).mockImplementation((_token, key) => key === "websocket:old" ? new Promise((resolve) => { resolveOld = resolve; }) : Promise.resolve({ ...data(), planning: null }));
    const view = render(<SessionArtifactsPanel token="t" sessionKey="websocket:old" onClose={vi.fn()} onOpenFile={vi.fn()} />);
    view.rerender(<SessionArtifactsPanel token="t" sessionKey="websocket:new" onClose={vi.fn()} onOpenFile={vi.fn()} />);
    await screen.findByText(/此会话还没有关联任务规划/);
    resolveOld(data());
    await waitFor(() => expect(screen.queryByText("社区规划v1")).not.toBeInTheDocument());
  });
});

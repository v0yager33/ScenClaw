import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SimulationSettings } from "@/components/settings/SimulationSettings";
import * as api from "@/lib/api";
import type { SettingsPayload } from "@/lib/types";
vi.mock("@/lib/api", () => ({ checkAfsimSettings: vi.fn(), checkPlanningSettings: vi.fn(), fetchAfsimCheck: vi.fn(), saveAfsimSettings: vi.fn(), savePlanningSettings: vi.fn(), startAfsimCheck: vi.fn() }));
const afsim = { mission_exe: "D:/afsim/bin/mission.exe", timeout_s: 15, configured: true, path_exists: true, path_valid: true };
const settings = { afsim, planning: { backend: "http", enabled: false, api_base: "http://127.0.0.1:8502", token_configured: true, poll_interval_s: 2 } } as SettingsPayload;
beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(api.saveAfsimSettings).mockResolvedValue(settings);
  vi.mocked(api.savePlanningSettings).mockResolvedValue({ ...settings, requires_restart: true });
  vi.mocked(api.checkPlanningSettings).mockResolvedValue({ enabled: true, available: false, poll_interval_s: 2, error: "规划服务不可达" });
  vi.mocked(api.startAfsimCheck).mockResolvedValue({ run_id: "a".repeat(32), state: "exited", exit_code: 0, simulation_complete_marker: true, has_errors: false, passed: true, elapsed_wall_s: 1, source_sha256: "test-hash" });
});
afterEach(cleanup);
describe("本机仿真配置", () => {
  it.each(["embedded", undefined] as const)("%s 模式无需填写令牌，检查明确不调用模型", async (backend) => {
    const embeddedSettings = { ...settings, planning: { ...settings.planning!, backend, enabled: true } };
    vi.mocked(api.checkPlanningSettings).mockResolvedValue({ enabled: true, available: true });
    render(<SimulationSettings token="t" settings={embeddedSettings} />);
    expect(screen.getByLabelText("运行方式")).toHaveValue("embedded");
    expect(screen.queryByLabelText("服务令牌（留空保留已有配置）")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("服务地址")).not.toBeInTheDocument();
    expect(screen.getByText(/不需要另启 HTTP 服务或填写专用令牌/)).toBeInTheDocument();
    expect(screen.getByText(/检查使用已保存的配置，不会生成方案或调用模型/)).toBeInTheDocument();
    expect(api.checkPlanningSettings).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "检查规划模块" }));
    await screen.findByText("任务规划服务可连接。");
    expect(api.checkPlanningSettings).toHaveBeenCalledTimes(1);
    expect(api.checkPlanningSettings).toHaveBeenCalledWith("t");
    expect(api.startAfsimCheck).not.toHaveBeenCalled();
    expect(api.savePlanningSettings).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "保存规划设置" }));
    await waitFor(() => expect(api.savePlanningSettings).toHaveBeenCalledWith("t", true, "http://127.0.0.1:8502", undefined, "embedded"));
  });

  it("从 HTTP 切到内置后隐藏并不提交此前输入的专用令牌", async () => {
    render(<SimulationSettings token="t" settings={settings} />);
    fireEvent.change(screen.getByLabelText("服务令牌（留空保留已有配置）"), { target: { value: "test-stale-token" } });
    fireEvent.change(screen.getByLabelText("运行方式"), { target: { value: "embedded" } });
    expect(screen.queryByLabelText("服务令牌（留空保留已有配置）")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "保存规划设置" }));
    await waitFor(() => expect(api.savePlanningSettings).toHaveBeenCalledWith("t", false, "http://127.0.0.1:8502", undefined, "embedded"));
    expect(screen.queryByDisplayValue("test-stale-token")).not.toBeInTheDocument();
  });
  it("新路径保存之前禁用试跑，不沿用旧成功", async () => {
    render(<SimulationSettings token="t" settings={settings} />);
    fireEvent.click(screen.getByRole("button", { name: "运行内置简单想定" }));
    await screen.findByText("试跑通过");
    fireEvent.change(screen.getByLabelText("mission.exe 或安装目录"), { target: { value: "D:/new/bin/mission.exe" } });
    expect(screen.queryByText("试跑通过")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "运行内置简单想定" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "检查路径" })).toBeDisabled();
  });
  it("规划保存令牌不回显，启用和可达分别提示", async () => {
    render(<SimulationSettings token="t" settings={settings} />);
    fireEvent.click(screen.getByLabelText("启用任务规划"));
    fireEvent.change(screen.getByLabelText("服务令牌（留空保留已有配置）"), { target: { value: "test-secret" } });
    fireEvent.click(screen.getByRole("button", { name: "保存规划设置" }));
    await waitFor(() => expect(api.savePlanningSettings).toHaveBeenCalledWith("t", true, "http://127.0.0.1:8502", "test-secret", "http"));
    await waitFor(() => expect(screen.getByLabelText("服务令牌（留空保留已有配置）")).toHaveValue(""));
    fireEvent.click(screen.getByRole("button", { name: "检查服务连接" }));
    await screen.findByText("已启用，但服务不可用：规划服务不可达");
    expect(screen.queryByText("任务规划服务可连接。")).not.toBeInTheDocument();
  });
});

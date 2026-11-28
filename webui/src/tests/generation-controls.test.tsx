import { act, cleanup, fireEvent, render, renderHook, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  AGENT_STRATEGIES,
  GENERATION_MODES,
  GenerationControls,
  useScenarioGenerationOptions,
} from "@/components/planning/GenerationControls";
import type { ScenarioGenerationOptions } from "@/lib/types";

const STORAGE_KEY = "scenclaw.scenario-generation";
const defaults: ScenarioGenerationOptions = {
  generation_mode: "ir_compile", codegen_strategy: "react", runtime_validate: false,
};
const modes = ["ir_compile", "llm_direct", "llm_from_ir"] as const;
const strategies = ["react", "self-ask", "step-back", "verify", "breadth"] as const;

function Controls({ initial = defaults, runtimeAvailable = true, disabled = false, onChange = vi.fn() }: {
  initial?: ScenarioGenerationOptions;
  runtimeAvailable?: boolean;
  disabled?: boolean;
  onChange?: (next: ScenarioGenerationOptions) => void;
}) {
  const [value, setValue] = useState(initial);
  return <GenerationControls value={value} runtimeAvailable={runtimeAvailable} disabled={disabled}
    onChange={(next) => { onChange(next); setValue(next); }} />;
}

beforeEach(() => { localStorage.removeItem(STORAGE_KEY); });
afterEach(() => { cleanup(); localStorage.removeItem(STORAGE_KEY); vi.restoreAllMocks(); });

describe("GenerationControls", () => {
  it("暴露准确的三种生成模式和五种策略，默认 IR/ReAct 且不授权实跑", () => {
    expect(GENERATION_MODES.map((item) => item.id)).toEqual(modes);
    expect(AGENT_STRATEGIES.map((item) => item.id)).toEqual(strategies);
    render(<Controls />);
    const mode = screen.getByRole("combobox", { name: "想定生成模式" });
    const strategy = screen.getByRole("combobox", { name: "智能体模式" });
    expect(within(mode).getAllByRole("option").map((item) => (item as HTMLOptionElement).value)).toEqual(modes);
    expect(within(strategy).getAllByRole("option").map((item) => (item as HTMLOptionElement).value)).toEqual(strategies);
    expect(mode).toHaveValue("ir_compile");
    expect(strategy).toHaveValue("react");
    expect(screen.getByRole("checkbox")).not.toBeChecked();
    expect(screen.getByRole("checkbox")).toBeDisabled();
  });

  it.each(modes)("可以选择生成模式 %s", (generation_mode) => {
    const onChange = vi.fn();
    render(<Controls onChange={onChange} />);
    fireEvent.change(screen.getByLabelText("想定生成模式"), { target: { value: generation_mode } });
    expect(onChange).toHaveBeenLastCalledWith({ ...defaults, generation_mode });
    expect(screen.getByLabelText("想定生成模式")).toHaveValue(generation_mode);
  });

  it.each(modes.flatMap((generation_mode) => strategies.slice(1).map((codegen_strategy) => ({ generation_mode, codegen_strategy }))))(
    "$generation_mode 选择 $codegen_strategy 自动切为 llm_direct",
    ({ generation_mode, codegen_strategy }) => {
      const onChange = vi.fn();
      render(<Controls initial={{ ...defaults, generation_mode }} onChange={onChange} />);
      fireEvent.change(screen.getByLabelText("智能体模式"), { target: { value: codegen_strategy } });
      expect(onChange).toHaveBeenLastCalledWith({ generation_mode: "llm_direct", codegen_strategy, runtime_validate: false });
      expect(screen.getByLabelText("想定生成模式")).toHaveValue("llm_direct");
      expect(screen.getByLabelText("智能体模式")).toHaveValue(codegen_strategy);
      expect(screen.getByText(/非作战单文件想定/)).toBeInTheDocument();
    },
  );

  it.each(["ir_compile", "llm_from_ir"] as const)("从非 ReAct 策略切到 %s 重置 react", (generation_mode) => {
    const onChange = vi.fn();
    render(<Controls initial={{ generation_mode: "llm_direct", codegen_strategy: "breadth", runtime_validate: true }} onChange={onChange} />);
    fireEvent.change(screen.getByLabelText("想定生成模式"), { target: { value: generation_mode } });
    expect(onChange).toHaveBeenLastCalledWith({ generation_mode, codegen_strategy: "react", runtime_validate: generation_mode !== "ir_compile" });
    expect(screen.getByLabelText("智能体模式")).toHaveValue("react");
    if (generation_mode === "ir_compile") {
      expect(screen.getByRole("checkbox")).not.toBeChecked();
      expect(screen.getByRole("checkbox")).toBeDisabled();
    }
  });

  it.each(modes)("选择 react 保持当前模式 %s", (generation_mode) => {
    const onChange = vi.fn();
    render(<Controls initial={{ ...defaults, generation_mode }} onChange={onChange} />);
    fireEvent.change(screen.getByLabelText("智能体模式"), { target: { value: "react" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...defaults, generation_mode });
  });

  it("切到 llm_direct 保留已选策略，实跑必须显式勾选", () => {
    const onChange = vi.fn();
    render(<Controls initial={{ generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: false }} onChange={onChange} />);
    fireEvent.change(screen.getByLabelText("想定生成模式"), { target: { value: "llm_direct" } });
    expect(onChange).toHaveBeenLastCalledWith({ generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: false });
    const runtime = screen.getByRole("checkbox");
    expect(runtime).toBeEnabled();
    fireEvent.click(runtime);
    expect(onChange).toHaveBeenLastCalledWith({ generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: true });
    fireEvent.click(runtime);
    expect(runtime).not.toBeChecked();
  });

  it.each(["llm_direct", "llm_from_ir"] as const)("无有效 AFSIM 时 %s 禁止授权实跑，但仍可选择模式策略", async (generation_mode) => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<Controls initial={{ ...defaults, generation_mode }} runtimeAvailable={false} onChange={onChange} />);
    expect(screen.getByRole("checkbox")).toBeDisabled();
    expect(screen.getByText(/先在设置中配置有效的 mission.exe/)).toBeInTheDocument();
    await user.click(screen.getByRole("checkbox"));
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole("checkbox")).not.toBeChecked();
    expect(screen.getByLabelText("想定生成模式")).toBeEnabled();
    expect(screen.getByLabelText("智能体模式")).toBeEnabled();
  });

  it("disabled 禁止修改两个 select 和 runtime 授权", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<Controls initial={{ ...defaults, generation_mode: "llm_direct" }} disabled onChange={onChange} />);
    expect(screen.getByLabelText("想定生成模式")).toBeDisabled();
    expect(screen.getByLabelText("智能体模式")).toBeDisabled();
    expect(screen.getByRole("checkbox")).toBeDisabled();
    await user.selectOptions(screen.getByLabelText("想定生成模式"), "llm_from_ir");
    await user.selectOptions(screen.getByLabelText("智能体模式"), "breadth");
    await user.click(screen.getByRole("checkbox"));
    expect(onChange).not.toHaveBeenCalled();
  });
});

describe("useScenarioGenerationOptions 偏好与一次性授权", () => {
  it("无存储时使用 IR/ReAct/runtime=false", () => {
    const { result } = renderHook(useScenarioGenerationOptions);
    expect(result.current.options).toEqual(defaults);
  });

  it("仅保存 mode/strategy，重挂载不恢复本次 runtime 授权", () => {
    const { result, unmount } = renderHook(useScenarioGenerationOptions);
    act(() => { result.current.setOptions({ generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: true }); });
    expect(result.current.options.runtime_validate).toBe(true);
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)!);
    expect(saved).toEqual({ generation_mode: "llm_direct", codegen_strategy: "verify" });
    expect(saved).not.toHaveProperty("runtime_validate");
    unmount();
    const restored = renderHook(useScenarioGenerationOptions);
    expect(restored.result.current.options).toEqual({ generation_mode: "llm_direct", codegen_strategy: "verify", runtime_validate: false });
  });

  it.each([
    { generation_mode: "ir_compile", codegen_strategy: "react" },
    { generation_mode: "llm_from_ir", codegen_strategy: "react" },
    ...strategies.map((codegen_strategy) => ({ generation_mode: "llm_direct", codegen_strategy })),
  ])("兼容已保存的 $generation_mode/$codegen_strategy，但忽略 runtime=true", (saved) => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...saved, runtime_validate: true }));
    const { result } = renderHook(useScenarioGenerationOptions);
    expect(result.current.options).toEqual({ ...saved, runtime_validate: false });
  });

  it.each([
    ["损坏 JSON", "{broken"],
    ["旧/未知模式", JSON.stringify({ generation_mode: "legacy", codegen_strategy: "react" })],
    ["未知策略", JSON.stringify({ generation_mode: "llm_direct", codegen_strategy: "unknown" })],
    ["IR 与非 react 不兼容", JSON.stringify({ generation_mode: "ir_compile", codegen_strategy: "verify" })],
    ["IR+AI 与非 react 不兼容", JSON.stringify({ generation_mode: "llm_from_ir", codegen_strategy: "breadth" })],
  ])("%s 回退安全默认值", (_label, saved) => {
    localStorage.setItem(STORAGE_KEY, saved);
    const { result } = renderHook(useScenarioGenerationOptions);
    expect(result.current.options).toEqual(defaults);
  });

  it("存储不可用不会阻止读取默认配置或更新本次配置", () => {
    vi.spyOn(localStorage, "getItem").mockImplementation(() => { throw new Error("storage unavailable"); });
    vi.spyOn(localStorage, "setItem").mockImplementation(() => { throw new Error("storage unavailable"); });
    const { result } = renderHook(useScenarioGenerationOptions);
    expect(result.current.options).toEqual(defaults);
    act(() => { result.current.setOptions({ generation_mode: "llm_direct", codegen_strategy: "self-ask", runtime_validate: true }); });
    expect(result.current.options).toEqual({ generation_mode: "llm_direct", codegen_strategy: "self-ask", runtime_validate: true });
  });
});

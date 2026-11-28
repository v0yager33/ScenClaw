import { useCallback, useState } from "react";
import { Bot, Braces, Cpu } from "lucide-react";
import type { ScenarioGenerationOptions } from "@/lib/types";

const STORAGE_KEY = "scenclaw.scenario-generation";
export const GENERATION_MODES = [
  { id: "ir_compile", name: "结构化编译", description: "自然语言 → 大模型生成 ScenarioIR → 确定性 AFSIM 编译" },
  { id: "llm_direct", name: "AI 直接写想定", description: "自然语言 → Agent 编写 AFSIM → 静态检查与代码修复" },
  { id: "llm_from_ir", name: "结构化 + AI 写想定", description: "自然语言 → 大模型生成 ScenarioIR → Agent 编写 AFSIM" },
] as const;
export const AGENT_STRATEGIES = [
  { id: "react", name: "ReAct", description: "行动—观察—修复" },
  { id: "self-ask", name: "Self-Ask", description: "拆解问题后生成" },
  { id: "step-back", name: "Step-Back", description: "先提炼约束再生成" },
  { id: "verify", name: "Verify", description: "生成后独立审查" },
  { id: "breadth", name: "Breadth", description: "多候选探索与校验选择" },
] as const;

export function useScenarioGenerationOptions() {
  const [options, setOptions] = useState<ScenarioGenerationOptions>(() => {
    const defaults: ScenarioGenerationOptions = { generation_mode: "ir_compile", codegen_strategy: "react", runtime_validate: false };
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
      if (saved && GENERATION_MODES.some((item) => item.id === saved.generation_mode) && AGENT_STRATEGIES.some((item) => item.id === saved.codegen_strategy)
        && (saved.codegen_strategy === "react" || saved.generation_mode === "llm_direct")) {
        return { generation_mode: saved.generation_mode, codegen_strategy: saved.codegen_strategy, runtime_validate: false };
      }
    } catch { /* Missing storage does not block scenario generation. */ }
    return defaults;
  });
  const update = useCallback((next: ScenarioGenerationOptions) => {
    setOptions(next);
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify({ generation_mode: next.generation_mode, codegen_strategy: next.codegen_strategy })); } catch { /* Optional preference storage. */ }
  }, []);
  return { options, setOptions: update };
}

export function GenerationControls({ value, onChange, disabled, runtimeAvailable = true }: {
  value: ScenarioGenerationOptions; onChange: (value: ScenarioGenerationOptions) => void;
  disabled?: boolean; runtimeAvailable?: boolean;
}) {
  const mode = GENERATION_MODES.find((item) => item.id === value.generation_mode)!;
  const strategy = AGENT_STRATEGIES.find((item) => item.id === value.codegen_strategy)!;
  return <fieldset disabled={disabled} className="space-y-3 rounded-xl border border-border bg-muted/20 p-4" aria-label="AFSIM 想定生成配置">
    <legend className="sr-only">AFSIM 想定生成配置</legend>
    <div className="flex items-center gap-2 text-sm font-semibold"><Cpu className="h-4 w-4 text-primary" />想定生成配置<span className="ml-auto font-mono text-[10px] font-normal tracking-wider text-muted-foreground">AFSIM 2.9</span></div>
    <div className="grid gap-4 sm:grid-cols-2">
      <label className="space-y-1 text-sm"><span className="flex items-center gap-1.5 text-xs text-muted-foreground"><Braces className="h-3.5 w-3.5" />想定生成模式</span>
        <select aria-label="想定生成模式" className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm" value={value.generation_mode} onChange={(event) => {
          const generation_mode = event.target.value as ScenarioGenerationOptions["generation_mode"];
          onChange({ ...value, generation_mode, codegen_strategy: generation_mode === "llm_direct" ? value.codegen_strategy : "react", runtime_validate: generation_mode === "ir_compile" ? false : value.runtime_validate });
        }}>{GENERATION_MODES.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select>
      </label>
      <label className="space-y-1 text-sm"><span className="flex items-center gap-1.5 text-xs text-muted-foreground"><Bot className="h-3.5 w-3.5" />智能体模式</span>
        <select aria-label="智能体模式" className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm" value={value.codegen_strategy} onChange={(event) => {
          const codegen_strategy = event.target.value as ScenarioGenerationOptions["codegen_strategy"];
          onChange({ ...value, codegen_strategy, generation_mode: codegen_strategy === "react" ? value.generation_mode : "llm_direct" });
        }}>{AGENT_STRATEGIES.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.description}</option>)}</select>
      </label>
    </div>
    <p className="text-xs leading-relaxed text-muted-foreground">{mode.description}。{value.generation_mode === "llm_direct" ? `${strategy.name}：${strategy.description}。` : "当前模式使用原有 IR 提取/编译链路；五种代码级策略用于 AI 直接写想定。"}</p>
    {value.codegen_strategy !== "react" && <p className="text-xs text-amber-700 dark:text-amber-400">此策略当前仅支持 AI 直接生成的非作战单文件想定；不承诺其它任务与多文件项目可用。</p>}
    <label className="flex items-start gap-2 text-xs"><input className="mt-0.5" type="checkbox" checked={value.runtime_validate} disabled={disabled || !runtimeAvailable || value.generation_mode === "ir_compile"} onChange={(event) => onChange({ ...value, runtime_validate: event.target.checked })} /><span>本次生成允许 Agent 调用本机 AFSIM 实跑并依据报错修复。{!runtimeAvailable ? "先在设置中配置有效的 mission.exe。" : value.generation_mode === "ir_compile" ? "结构化编译模式仅做静态检查，可生成后另行验证。" : "默认关闭；不会把上次授权自动沿用到新任务。"}</span></label>
  </fieldset>;
}

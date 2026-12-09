export interface PlanResult {
  model: string;
  name: string;
  verdict: "verified" | "fits" | "fits_offload" | "fits_partial" | "cpu_only" | "ruled_out" | "failed_probe" | "failed_to_load" | "not_runnable" | string;
  reasons: string[];
  measured: Record<string, unknown>;
  estimated: Record<string, unknown>;
  launch?: { base_url: string; model: string; command?: string[]; how?: string };
  [key: string]: unknown;
}

export interface Pick {
  schema: string;
  task: string;
  winner: PlanResult | null;
  ranked: PlanResult[];
  ruled_out: PlanResult[];
  downloads?: unknown[];
  hardware: { gpu: string | null; vram_total_gb: number; vram_usable_gb: number; ram_gb: number; os: string };
  [key: string]: unknown;
}

export interface Endpoint {
  ok: boolean;
  reason: string;
  baseUrl: string | null;
  model: string | null;
  pick: unknown;
  command?: string[];
  stop(): Promise<void>;
}

/** Runs `homeplate <args> --json` without a shell. Throws TypeError unless args is an array of strings. */
export function homeplate(args: string[], options?: { timeoutMs?: number }): Promise<any>;
/** Throws TypeError before anything runs if task is not a lower-case task name or a number is out of range (top 1-10, budgetS 5-3600). */
export function pickModel(options?: { task?: string; mode?: "scan" | "logic" | "check"; top?: number; budgetS?: number; timeoutMs?: number }): Promise<Pick>;
/** Never throws for "nothing suitable" or "not installed"; throws TypeError only for invalid arguments (port 0-65535, budgetS 5-3600). */
export function ensureModel(options?: { task?: string; install?: boolean; start?: boolean; port?: number; budgetS?: number; timeoutMs?: number }): Promise<Endpoint>;
declare const _default: { homeplate: typeof homeplate; pickModel: typeof pickModel; ensureModel: typeof ensureModel };
export default _default;

import type {
  ArchitectureConfig,
  DatasetSamples,
  DatasetSummary,
  Experiment,
  ExperimentCreate,
  LegacyStatus,
  Model,
  Overview,
  Preset,
  SavedArchitecture,
  ValidationResult,
} from "../types";

export class ApiError extends Error {
  status: number;
  payload: any;
  constructor(message: string, status: number, payload: any) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init.headers || {}),
    },
  });
  const text = await response.text();
  let payload: any = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }
  if (!response.ok) {
    const detail = payload?.detail ?? payload ?? response.statusText;
    const message =
      typeof detail === "string"
        ? detail
        : detail?.errors?.join("; ") || detail?.message || `Request failed (${response.status})`;
    throw new ApiError(message, response.status, payload);
  }
  return payload as T;
}

export const api = {
  health: () => request<Record<string, any>>("/api/health"),
  legacyStatus: () => request<LegacyStatus>("/api/legacy/status"),
  system: () => request<Record<string, any>>("/api/system"),

  datasets: () => request<{ datasets: any[] }>("/api/datasets"),
  mnistSummary: () => request<DatasetSummary>("/api/datasets/mnist/summary"),
  mnistSamples: (split: string, offset: number, limit: number) =>
    request<DatasetSamples>(
      `/api/datasets/mnist/samples?split=${encodeURIComponent(split)}&offset=${offset}&limit=${limit}`,
    ),

  presets: () => request<{ presets: Preset[] }>("/api/architectures/presets"),
  validate: (payload: ExperimentCreate) =>
    request<ValidationResult>("/api/architectures/validate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  savedArchitectures: () =>
    request<{ architectures: SavedArchitecture[] }>("/api/architectures"),
  saveArchitecture: (name: string, architecture: ArchitectureConfig) =>
    request<{ architecture: SavedArchitecture; validation: ValidationResult }>(
      "/api/architectures",
      { method: "POST", body: JSON.stringify({ name, architecture }) },
    ),
  deleteArchitecture: (id: string) =>
    request<{ deleted: string }>(`/api/architectures/${id}`, { method: "DELETE" }),

  createExperiment: (payload: ExperimentCreate) =>
    request<{ experiment: Experiment; validation: ValidationResult }>("/api/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listExperiments: (limit = 100) =>
    request<{ experiments: Experiment[] }>(`/api/experiments?limit=${limit}`),
  getExperiment: (id: string) =>
    request<{ experiment: Experiment }>(`/api/experiments/${id}`),
  cancelExperiment: (id: string) =>
    request<{ experiment: Experiment; cancelled: boolean }>(
      `/api/experiments/${id}/cancel`,
      { method: "POST" },
    ),
  deleteExperiment: (id: string) =>
    request<{ deleted: string }>(`/api/experiments/${id}`, { method: "DELETE" }),
  compareExperiments: (ids: string[]) =>
    request<{ experiments: Experiment[] }>(
      `/api/experiments/compare?ids=${encodeURIComponent(ids.join(","))}`,
    ),
  exportExperimentUrl: (id: string, format: "json" | "csv") =>
    `/api/experiments/${id}/export?format=${format}`,
  experimentEvents: (id: string, after = 0) =>
    request<{ events: Array<{ seq: number; type: string; payload: any; created_at: string }> }>(
      `/api/experiments/${id}/history?after=${after}`,
    ),

  listModels: (implementation?: string) =>
    request<{ models: Model[] }>(
      `/api/models${implementation ? `?implementation=${encodeURIComponent(implementation)}` : ""}`,
    ),
  getModel: (id: string) => request<{ model: Model }>(`/api/models/${id}`),
  modelOverview: (id: string, layer?: number | null, includeValues = true) => {
    const params = new URLSearchParams({ include_values: String(includeValues) });
    if (layer !== null && layer !== undefined) params.set("layer", String(layer));
    return request<{ model: Model; overview: Overview }>(
      `/api/models/${id}/overview?${params.toString()}`,
    );
  },
  inspectModel: (
    id: string,
    opts: {
      split?: string;
      index?: number;
      layer?: number | null;
      includeValues?: boolean;
      includeGradients?: boolean;
      includeActivations?: boolean;
    } = {},
  ) => {
    const params = new URLSearchParams({
      split: opts.split ?? "test",
      index: String(opts.index ?? 0),
      include_values: String(opts.includeValues ?? true),
      include_gradients: String(opts.includeGradients ?? true),
      include_activations: String(opts.includeActivations ?? true),
    });
    if (opts.layer !== null && opts.layer !== undefined) params.set("layer", String(opts.layer));
    return request<{ model: Model; inspection: any }>(
      `/api/models/${id}/inspect?${params.toString()}`,
    );
  },
  predict: (id: string, split = "test", index = 0) =>
    request<{ model: Model; result: any }>(
      `/api/models/${id}/predict?split=${split}&index=${index}`,
    ),
  compareModels: (ids: string[]) =>
    request<{ models: Model[]; overviews: any[]; comparisons: any[] }>(
      `/api/models/compare?ids=${encodeURIComponent(ids.join(","))}`,
    ),
  deleteModel: (id: string) =>
    request<{ deleted: string }>(`/api/models/${id}`, { method: "DELETE" }),
  importModel: (payload: {
    name: string;
    implementation: string;
    architecture: ArchitectureConfig;
    artifact: Record<string, any>;
    metadata?: Record<string, any>;
  }) =>
    request<{ model: Model; validation: ValidationResult }>("/api/models/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  modelDownloadUrl: (id: string) => `/api/models/${id}/download`,

  cnnStatus: () => request<Record<string, any>>("/api/cnn/status"),
  cnnModels: () => request<{ models: Model[] }>("/api/cnn/models"),
};

export interface StreamEvent {
  seq: number;
  type: string;
  payload: any;
  created_at?: string;
}

const STREAM_EVENTS = [
  "status",
  "meta",
  "epoch",
  "checkpoint",
  "checkpoint_registered",
  "done",
  "error",
  "failed",
  "cancelled",
  "snapshot",
  "metric",
  "progress",
  "log",
  "model_registered",
  "worker_output",
  "worker_error",
];

export function subscribeExperiment(
  id: string,
  onEvent: (event: StreamEvent) => void,
  onError?: (error: Event) => void,
): () => void {
  const source = new EventSource(`/api/experiments/${id}/events?after=0`);
  let closed = false;

  const handle = (type: string) => (message: MessageEvent) => {
    if (closed) return;
    try {
      const parsed = JSON.parse(message.data);
      onEvent({
        seq: parsed.seq ?? 0,
        type: parsed.type ?? type,
        payload: parsed.payload ?? parsed,
      });
    } catch {
      onEvent({ seq: 0, type, payload: message.data });
    }
    if (["snapshot", "done", "failed", "cancelled", "error"].includes(type)) {
      closed = true;
      source.close();
    }
  };

  for (const type of STREAM_EVENTS) {
    source.addEventListener(type, handle(type) as EventListener);
  }
  source.onerror = (event) => {
    onError?.(event);
    if (closed) source.close();
  };
  return () => {
    closed = true;
    source.close();
  };
}

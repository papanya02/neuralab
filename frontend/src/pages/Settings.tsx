import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Gauge,
  Github,
  HardDrive,
  RefreshCw,
  ShieldCheck,
  Terminal,
  TriangleAlert,
  Wifi,
  WifiOff,
} from "lucide-react";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { downloadText, relativeTime } from "../lib/format";
import {
  Card,
  ErrorState,
  KeyValue,
  Loading,
  MetricCard,
  Notice,
  PageHeader,
  StatusBadge,
} from "../components/ui";

const PROJECT_URL = "https://github.com/papanya02/neuralab";

const LIMITATIONS = [
  {
    title: "Pure-Python Theano VM",
    tone: "warning" as const,
    text: "network3.py runs on Theano 0.7 with device=cpu and cxx= (no C compiler). Full-MNIST CNN training is impractically slow; the UI defaults to small subsets and labels estimates as estimates.",
  },
  {
    title: "No CNN training loss",
    tone: "warning" as const,
    text: "network3.SGD prints validation/test accuracy only. Neural Lab does not invent a training cost or training accuracy for CNN runs.",
  },
  {
    title: "network.py cost is instrumented",
    tone: "warning" as const,
    text: "network.py has no cost monitor. The backend derives a quadratic cost from the same network state and labels every such metric row as derived.",
  },
  {
    title: "No GPU execution",
    tone: "info" as const,
    text: "The bundled runtime forces Theano's CPU device. The original GPU code path is preserved in source but is not exercised by this environment.",
  },
  {
    title: "No training resume",
    tone: "info" as const,
    text: "The original implementations train from scratch. Checkpoints are saved as separate model artifacts but cannot resume an interrupted SGD loop.",
  },
  {
    title: "Fixed feedforward activation",
    tone: "info" as const,
    text: "network.py and network2.py hard-code sigmoid activations. The editor exposes only what the original modules accept; it does not patch the source.",
  },
];

const NOT_IMPLEMENTED = [
  "Custom datasets other than the bundled MNIST loader",
  "Editing parameters or layer values in place",
  "Resuming an interrupted run",
  "GPU / CUDA execution",
  "Arbitrary feedforward activations (the original source is fixed to sigmoid)",
  "Synthetic or generated training data",
];

export function SettingsPage() {
  const status = useApi(api.legacyStatus, []);
  const system = useApi(api.system, []);
  const health = useApi(api.health, []);
  const [copied, setCopied] = useState(false);

  const exportDiagnostics = () => {
    const payload = {
      generated_at: new Date().toISOString(),
      health: health.data,
      legacy_status: status.data,
      system: system.data,
    };
    downloadText("neural-lab-diagnostics.json", JSON.stringify(payload, null, 2));
  };

  const copyDiagnostics = async () => {
    try {
      await navigator.clipboard.writeText(
        JSON.stringify(
          { health: health.data, legacy_status: status.data, system: system.data },
          null,
          2,
        ),
      );
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  const runtime = status.data?.runtime ?? {};

  return (
    <>
      <PageHeader
        eyebrow="Settings"
        title="Runtime & integration status"
        description="Diagnostics for the Python 2.7 Legacy runtime, the original modules and the adapter service. Read-only by design: Neural Lab does not modify the Legacy source."
        actions={
          <>
            <button className="btn" onClick={() => { status.reload(); system.reload(); health.reload(); }}>
              <RefreshCw size={14} /> Re-probe runtime
            </button>
            <button className="btn" onClick={exportDiagnostics}>
              <Download size={14} /> Download diagnostics
            </button>
          </>
        }
      />

      {status.error && <ErrorState message={status.error} onRetry={status.reload} />}

      <div className="grid grid-4 mb-4">
        <MetricCard
          label="Legacy service"
          value={
            status.data?.service_available ? (
              <span className="row" style={{ gap: 7 }}>
                <Wifi size={18} className="green" /> Online
              </span>
            ) : (
              <span className="row" style={{ gap: 7 }}>
                <WifiOff size={18} className="red" /> Offline
              </span>
            )
          }
          hint={status.data?.service?.python ? `Python ${status.data.service.python}` : "Python 2.7 worker"}
          icon={<Cpu size={13} />}
          accent="var(--cyan)"
        />
        <MetricCard
          label="CNN engine"
          value={status.data?.cnn?.available ? "Ready" : "Unavailable"}
          hint={
            status.data?.cnn?.theano_version
              ? `Theano ${status.data.cnn.theano_version} · ${status.data.cnn.device}`
              : "network3.py"
          }
          icon={<Gauge size={13} />}
          accent="var(--violet)"
        />
        <MetricCard
          label="MNIST"
          value={runtime.mnist_available ? "Available" : "Missing"}
          hint={runtime.mnist_path ? String(runtime.mnist_path).split(/[\\/]/).slice(-2).join("/") : "data/mnist.pkl.gz"}
          icon={<Database size={13} />}
          accent="var(--blue)"
        />
        <MetricCard
          label="Host backend"
          value={runtime.host_python ? `Python ${runtime.host_python}` : "—"}
          hint="FastAPI + Uvicorn process"
          icon={<Terminal size={13} />}
          accent="var(--amber)"
        />
      </div>

      {status.loading ? (
        <Loading label="Probing the Legacy service" />
      ) : status.data ? (
        <div className="stack">
          {!status.data.service_available && (
            <Notice tone="danger">
              The Legacy service is not running. Training and inspection require the native Python
              2.7 runtime. Check the paths below and run the setup script.
            </Notice>
          )}

          <div className="grid grid-2">
            <Card title="Runtime paths" subtitle="Resolved from the backend configuration.">
              <KeyValue
                items={[
                  ["Python 2.7", <span className="mono">{runtime.python27 ?? "—"}</span>],
                  ["Python 2.7 available", runtime.python27_available ? "yes" : "no"],
                  ["Legacy source", <span className="mono">{runtime.legacy_src ?? "—"}</span>],
                  ["MNIST file", <span className="mono">{runtime.mnist_path ?? "—"}</span>],
                  ["Data directory", <span className="mono">{runtime.data_dir ?? "—"}</span>],
                  ["Theano flags", <span className="mono" style={{ fontSize: 10 }}>{runtime.theano_flags ?? "—"}</span>],
                ]}
              />
            </Card>

            <Card
              title="Legacy service handshake"
              subtitle="A real ping to the persistent Python 2.7 process."
              actions={<StatusBadge status={status.data.service_available ? "available" : "unavailable"} />}
            >
              {status.data.service_available ? (
                <KeyValue
                  items={[
                    ["PID", <span className="mono">{status.data.service.pid}</span>],
                    ["Python", <span className="mono">{status.data.service.python}</span>],
                    ["NumPy", <span className="mono">{status.data.service.numpy}</span>],
                    ["network.py", <span className="mono">{status.data.service.network}</span>],
                    ["network2.py", <span className="mono">{status.data.service.network2}</span>],
                    ["mnist_loader.py", <span className="mono">{status.data.service.mnist_loader}</span>],
                  ]}
                />
              ) : (
                <Notice tone="danger">
                  No handshake. The service is spawned on demand by the backend; check the
                  Python 2.7 path and the worker stderr.
                </Notice>
              )}
            </Card>
          </div>

          <Card title="Original modules" subtitle="Imported directly by the Python 2.7 worker." padded={false}>
            <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
              <table className="table">
                <thead>
                  <tr>
                    <th>Module</th>
                    <th>Status</th>
                    <th>Path</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(status.data.modules).map(([name, module]) => (
                    <tr key={name}>
                      <td className="strong mono">{name}.py</td>
                      <td>
                        <StatusBadge status={module.available ? "available" : "unavailable"} />
                      </td>
                      <td className="mono muted" style={{ fontSize: 10 }}>{module.path}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="grid grid-2">
            <Card title="CNN engine" subtitle="Original network3.py under Theano 0.7.">
              {status.data.cnn?.available ? (
                <div className="stack-sm">
                  <div className="grid grid-2" style={{ gap: 8 }}>
                    <div className="row-between">
                      <span className="field-hint">Device</span>
                      <span className="mono">{status.data.cnn.device}</span>
                    </div>
                    <div className="row-between">
                      <span className="field-hint">floatX</span>
                      <span className="mono">{status.data.cnn.floatX}</span>
                    </div>
                    <div className="row-between">
                      <span className="field-hint">C compiler</span>
                      <span className="mono">{status.data.cnn.cxx || "disabled"}</span>
                    </div>
                    <div className="row-between">
                      <span className="field-hint">Theano</span>
                      <span className="mono">{status.data.cnn.theano_version}</span>
                    </div>
                  </div>
                  <div className="hr" />
                  <div className="row wrap" style={{ gap: 5 }}>
                    {(status.data.cnn.layers ?? []).map((layer: string) => (
                      <span key={layer} className="badge badge-violet">{layer}</span>
                    ))}
                    {(status.data.cnn.activations ?? []).map((activation: string) => (
                      <span key={activation} className="badge">{activation}</span>
                    ))}
                  </div>
                  <div className="field-hint">{status.data.cnn.notes}</div>
                </div>
              ) : (
                <Notice tone="danger">
                  CNN engine unavailable: {status.data.cnn?.error ?? "unknown error"}
                </Notice>
              )}
            </Card>

            <Card title="Adapter health" subtitle="Backend and API status.">
              <div className="stack-sm">
                <div className="row-between">
                  <span className="field-hint">API</span>
                  <span className="badge badge-success">{health.data?.ok ? "healthy" : "unknown"}</span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Service</span>
                  <span className="mono">{health.data?.service ?? "neural-lab"}</span>
                </div>
                <div className="hr" />
                <div className="row wrap" style={{ gap: 6 }}>
                  <a className="btn btn-sm" href={PROJECT_URL} target="_blank" rel="noreferrer">
                    <Github size={13} /> GitHub repository
                  </a>
                  <a className="btn btn-sm" href="/docs" target="_blank" rel="noreferrer">
                    <ExternalLink size={13} /> API docs
                  </a>
                  <a className="btn btn-sm" href="/openapi.json" target="_blank" rel="noreferrer">
                    OpenAPI schema
                  </a>
                  <button className="btn btn-sm" onClick={copyDiagnostics}>
                    {copied ? <CheckCircle2 size={13} /> : <Download size={13} />}
                    {copied ? "Copied" : "Copy diagnostics"}
                  </button>
                </div>
                {system.data?.runtime?.data_dir && (
                  <div className="field-hint">
                    Workspace data: <span className="mono">{system.data.runtime.data_dir}</span>
                  </div>
                )}
              </div>
            </Card>
          </div>

          <Card title="About" subtitle="Project, author and license.">
            <div className="grid grid-3">
              <div>
                <div className="field-label">Repository</div>
                <a className="mono" href={PROJECT_URL} target="_blank" rel="noreferrer">
                  papanya02/neuralab
                </a>
              </div>
              <div>
                <div className="field-label">Author</div>
                <div className="field-hint">Andrii Tyshkevych</div>
              </div>
              <div>
                <div className="field-label">License</div>
                <div className="field-hint">MIT</div>
              </div>
            </div>
          </Card>

          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <ShieldCheck size={15} className="cyan" /> Integration principles
              </span>
            }
            subtitle="What Neural Lab guarantees, and what it refuses to fake."
          >
            <div className="grid grid-2">
              <div className="stack-sm">
                <div className="card-title">Guaranteed</div>
                {[
                  "Original source files remain unmodified.",
                  "Training executes the original SGD loops in Python 2.7.",
                  "Predictions, gradients and CNN tensors come from the original modules.",
                  "Metric provenance is labelled when a value is instrumented.",
                  "Unsupported capabilities are rejected or marked unavailable.",
                ].map((item) => (
                  <div key={item} className="row" style={{ gap: 7, alignItems: "flex-start" }}>
                    <CheckCircle2 size={13} className="green" style={{ marginTop: 2 }} />
                    <span className="soft" style={{ fontSize: 11.5 }}>{item}</span>
                  </div>
                ))}
              </div>
              <div className="stack-sm">
                <div className="card-title">Not implemented</div>
                {NOT_IMPLEMENTED.map((item) => (
                  <div key={item} className="row" style={{ gap: 7, alignItems: "flex-start" }}>
                    <TriangleAlert size={13} className="amber" style={{ marginTop: 2 }} />
                    <span className="soft" style={{ fontSize: 11.5 }}>{item}</span>
                  </div>
                ))}
              </div>
            </div>
          </Card>

          <Card title="Known limitations" subtitle="Read this before interpreting metrics.">
            <div className="grid grid-2">
              {LIMITATIONS.map((limitation) => (
                <Notice key={limitation.title} tone={limitation.tone}>
                  <div className="stack-sm">
                    <strong className="row" style={{ gap: 6 }}>
                      <AlertTriangle size={13} /> {limitation.title}
                    </strong>
                    <span>{limitation.text}</span>
                  </div>
                </Notice>
              ))}
            </div>
          </Card>

          <Card title="Workspace storage" subtitle="Where experiments, models and artifacts live.">
            <div className="grid grid-3">
              <div className="row" style={{ gap: 9 }}>
                <HardDrive size={16} className="cyan" />
                <div>
                  <div className="field-label">SQLite</div>
                  <div className="field-hint mono">
                    {runtime.data_dir ? `${runtime.data_dir}\\neuralab.db` : "—"}
                  </div>
                </div>
              </div>
              <div className="row" style={{ gap: 9 }}>
                <Database size={16} className="blue" />
                <div>
                  <div className="field-label">Artifacts</div>
                  <div className="field-hint mono">
                    {runtime.data_dir ? `${runtime.data_dir}\\artifacts` : "—"}
                  </div>
                </div>
              </div>
              <div className="row" style={{ gap: 9 }}>
                <Cpu size={16} className="violet" />
                <div>
                  <div className="field-label">Legacy runtime</div>
                  <div className="field-hint mono">{runtime.python27 ?? "—"}</div>
                </div>
              </div>
            </div>
            <div className="hr" />
            <div className="row-between">
              <span className="field-hint">Last probe</span>
              <span className="mono" style={{ fontSize: 10 }}>
                {status.data?.service_available ? "live handshake" : "no handshake"} ·{" "}
                {relativeTime(new Date().toISOString())}
              </span>
            </div>
          </Card>
        </div>
      ) : null}
    </>
  );
}

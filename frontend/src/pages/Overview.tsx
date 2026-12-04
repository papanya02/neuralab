import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  Boxes,
  CheckCircle2,
  Cpu,
  Database,
  FlaskConical,
  Grid3X3,
  Layers,
  Network,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { Card, ErrorState, Loading, MetricCard, Notice, StatusBadge } from "../components/ui";
import { Sparkline } from "../components/charts";
import { int, num, pct, relativeTime } from "../lib/format";

const READINESS = [
  {
    feature: "Feedforward engine",
    source: "network.py",
    status: "verified",
    detail: "Native Python 2.7 execution, real gradients and predictions.",
  },
  {
    feature: "Improved feedforward",
    source: "network2.py",
    status: "verified",
    detail: "Cross-entropy, L2, initialization, original JSON persistence.",
  },
  {
    feature: "CNN engine",
    source: "network3.py",
    status: "integrated",
    detail: "Theano 0.7 pure-Python VM; real training and intermediate tensors.",
  },
  {
    feature: "MNIST loader",
    source: "mnist_loader.py",
    status: "verified",
    detail: "The original loader is used for every dataset read.",
  },
  {
    feature: "Training dashboard",
    source: "SSE + SQLite",
    status: "integrated",
    detail: "Live metrics stream from the Legacy worker; history persists.",
  },
  {
    feature: "Weights & biases inspector",
    source: "original parameters",
    status: "integrated",
    detail: "Heatmaps, histograms, gradients and activations from real passes.",
  },
];

export function OverviewPage() {
  const status = useApi(api.legacyStatus, []);
  const experiments = useApi(() => api.listExperiments(8), []);
  const models = useApi(() => api.listModels(), []);
  const dataset = useApi(api.mnistSummary, []);

  const recent = experiments.data?.experiments ?? [];
  const modelList = models.data?.models ?? [];
  const bestTest = Math.max(
    0,
    ...recent.map((experiment) => Number(experiment.summary?.test_accuracy ?? 0)),
    ...modelList.map((model) => Number(model.metadata?.summary?.test_accuracy ?? 0)),
  );
  const totalImages = dataset.data
    ? Object.values(dataset.data.splits).reduce((sum, split) => sum + split.count, 0)
    : null;

  return (
    <>
      <section className="hero">
        <div className="eyebrow">Interactive laboratory · Legacy engine</div>
        <h1 className="hero-title">
          A serious interface for <span className="gradient">Michael Nielsen's</span> neural networks.
        </h1>
        <p className="hero-copy">
          Configure architectures, execute the original Python implementations, watch real
          training metrics, inspect actual weights and gradients, and follow an image through
          the original Theano CNN. Neural Lab orchestrates the Legacy engine; it never replaces
          its algorithms.
        </p>
        <div className="hero-actions">
          <Link to="/playground" className="btn btn-primary">
            <FlaskConical size={15} />
            Open Playground
          </Link>
          <Link to="/network-editor" className="btn">
            <Network size={15} />
            Build an architecture
          </Link>
          <Link to="/cnn-explorer" className="btn">
            <Layers size={15} />
            Explore a CNN
          </Link>
        </div>
        <div className="hero-meta">
          <span className="hero-meta-item">
            <ShieldCheck size={13} /> <strong>Source preserved</strong> in src/
          </span>
          <span className="hero-meta-item">
            <Cpu size={13} /> <strong>Python 2.7</strong> isolated runtime
          </span>
          <span className="hero-meta-item">
            <Activity size={13} /> <strong>SSE</strong> live progress
          </span>
          <span className="hero-meta-item">
            <Database size={13} /> <strong>SQLite</strong> experiment history
          </span>
        </div>
      </section>

      {status.error && <ErrorState message={status.error} onRetry={status.reload} />}
      {status.data && !status.data.service_available && (
        <Notice tone="danger">
          The Legacy service is not available. Check Settings → Runtime for the Python 2.7
          environment and the original source paths.
        </Notice>
      )}

      <div className="grid grid-4 mt-4">
        <MetricCard
          label="Experiments"
          value={experiments.loading ? "…" : int(recent.length)}
          hint="Persisted runs in this workspace"
          icon={<Activity size={13} />}
          accent="var(--cyan)"
        />
        <MetricCard
          label="Models"
          value={models.loading ? "…" : int(modelList.length)}
          hint="Final artifacts and checkpoints"
          icon={<Boxes size={13} />}
          accent="var(--blue)"
        />
        <MetricCard
          label="Best test accuracy"
          value={bestTest > 0 ? pct(bestTest) : "—"}
          hint="Across recorded experiment summaries"
          icon={<Sparkles size={13} />}
          accent="var(--violet)"
        />
        <MetricCard
          label="MNIST images"
          value={totalImages ? int(totalImages) : "—"}
          hint="Loaded by the original mnist_loader"
          icon={<Database size={13} />}
          accent="var(--amber)"
        />
      </div>

      <div className="grid grid-2 mt-4">
        <Card
          title="Legacy runtime"
          subtitle="Every computational call is routed to the original modules."
          actions={
            <Link to="/settings" className="btn btn-sm">
              Details
            </Link>
          }
        >
          {status.loading ? (
            <Loading label="Probing Legacy service" />
          ) : (
            <div className="stack-sm">
              {status.data &&
                Object.entries(status.data.modules).map(([name, module]) => (
                  <div className="row-between" key={name}>
                    <div className="row">
                      <span className={`status-dot ${module.available ? "live" : "error"}`} />
                      <span className="mono" style={{ fontSize: 11 }}>
                        {name}.py
                      </span>
                    </div>
                    <div className="row" style={{ gap: 10 }}>
                      <span className="muted mono" style={{ fontSize: 9.5 }}>
                        {module.path.replace(/^.*[\\/]src[\\/]/, "src/")}
                      </span>
                      <StatusBadge status={module.available ? "available" : "unavailable"} />
                    </div>
                  </div>
                ))}
              <div className="hr" />
              <div className="row-between">
                <div className="row">
                  <span
                    className={`status-dot ${status.data?.cnn?.available ? "live" : "error"}`}
                  />
                  <span className="mono" style={{ fontSize: 11 }}>
                    network3.py · Theano CNN
                  </span>
                </div>
                <div className="row" style={{ gap: 8 }}>
                  <span className="muted mono" style={{ fontSize: 9.5 }}>
                    Theano {status.data?.cnn?.theano_version ?? "—"} · {status.data?.cnn?.device ?? "—"}
                  </span>
                  <StatusBadge
                    status={status.data?.cnn?.available ? "available" : "unavailable"}
                  />
                </div>
              </div>
              <div className="notice info mt-2">
                <ShieldCheck size={14} />
                <span>
                  Original source files are never edited. The Python 2.7 worker imports
                  <span className="mono"> src/network.py</span>,
                  <span className="mono"> src/network2.py</span> and
                  <span className="mono"> src/network3.py</span> directly.
                </span>
              </div>
            </div>
          )}
        </Card>

        <Card
          title="Recent experiments"
          subtitle="Actual runs, persisted with their metrics and artifacts."
          actions={
            <Link to="/experiments" className="btn btn-sm">
              All experiments <ArrowRight size={13} />
            </Link>
          }
          padded={false}
        >
          {experiments.loading ? (
            <Loading />
          ) : recent.length === 0 ? (
            <div className="empty">
              <div className="empty-icon">
                <FlaskConical size={20} />
              </div>
              <div className="empty-title">No experiments yet</div>
              <div className="empty-copy">
                Start with a feedforward baseline or a small CNN in the Playground.
              </div>
              <Link to="/playground" className="btn btn-primary btn-sm mt-2">
                Run the first experiment
              </Link>
            </div>
          ) : (
            <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
              <table className="table">
                <thead>
                  <tr>
                    <th>Experiment</th>
                    <th>Engine</th>
                    <th>Status</th>
                    <th>Test</th>
                    <th>Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((experiment) => (
                    <tr key={experiment.id}>
                      <td>
                        <Link to={`/experiments?open=${experiment.id}`} className="strong">
                          {experiment.name}
                        </Link>
                        <div className="muted mono" style={{ fontSize: 9 }}>
                          {experiment.id}
                        </div>
                      </td>
                      <td>
                        <StatusBadge status={experiment.implementation} />
                      </td>
                      <td>
                        <StatusBadge status={experiment.status} />
                      </td>
                      <td className="mono">
                        {experiment.summary?.test_accuracy !== undefined
                          ? pct(experiment.summary.test_accuracy)
                          : "—"}
                      </td>
                      <td className="muted nowrap">{relativeTime(experiment.updated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>

      <div className="grid grid-3 mt-4">
        <Card
          title="Feedforward baseline"
          subtitle="network2.py · cross-entropy · 30 hidden neurons"
          actions={<Network size={16} className="cyan" />}
        >
          <p className="muted" style={{ fontSize: 11.5, lineHeight: 1.6 }}>
            The book's canonical MNIST baseline. Configure a subset, run the original
            mini-batch SGD loop, and inspect real weights, biases and gradients.
          </p>
          <Link to="/playground?preset=network2-30" className="btn btn-sm mt-3">
            Launch baseline <ArrowRight size={13} />
          </Link>
        </Card>
        <Card
          title="CNN starter"
          subtitle="network3.py · conv + pool + softmax"
          actions={<Layers size={16} className="violet" />}
        >
          <p className="muted" style={{ fontSize: 11.5, lineHeight: 1.6 }}>
            Train a small convolutional network on a real MNIST subset, then inspect filters,
            feature maps, pooling outputs and the final softmax.
          </p>
          <Link to="/playground?preset=cnn-basic" className="btn btn-sm mt-3">
            Launch CNN run <ArrowRight size={13} />
          </Link>
        </Card>
        <Card
          title="Parameter inspector"
          subtitle="weights · biases · gradients · activations"
          actions={<Grid3X3 size={16} className="amber" />}
        >
          <p className="muted" style={{ fontSize: 11.5, lineHeight: 1.6 }}>
            Open any saved model, select a layer, and inspect the exact arrays returned by the
            original implementation. Compare checkpoints and layers.
          </p>
          <Link to="/inspector" className="btn btn-sm mt-3">
            Inspect a model <ArrowRight size={13} />
          </Link>
        </Card>
      </div>

      <Card
        title="Integration readiness"
        subtitle="What is actually wired to the Legacy engine — and what is still being verified."
        className="mt-4"
        padded={false}
      >
        <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
          <table className="table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Legacy source</th>
                <th>Status</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              {READINESS.map((row) => (
                <tr key={row.feature}>
                  <td className="strong">{row.feature}</td>
                  <td className="mono muted">{row.source}</td>
                  <td>
                    <StatusBadge status={row.status} />
                  </td>
                  <td className="muted">{row.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card
        title="Execution lifecycle"
        subtitle="The interface never simulates training. This is the path of every run."
        className="mt-4"
      >
        <div className="pipeline">
          {[
            ["01", "Configure", "Architecture, dataset subset, SGD parameters, seed."],
            ["02", "Validate", "Metadata checks against the selected Legacy implementation."],
            ["03", "Spawn worker", "Isolated Python 2.7 process imports the original source."],
            ["04", "Train", "Original update_mini_batch / network3.SGD executes."],
            ["05", "Stream", "Epoch metrics and logs flow through SSE."],
            ["06", "Persist", "Artifact, metadata and experiment history in SQLite."],
          ].map(([num, title, copy]) => (
            <div className="pipeline-step" key={num}>
              <div className="pipeline-num">STEP {num}</div>
              <div className="pipeline-title">{title}</div>
              <div className="pipeline-copy">{copy}</div>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}

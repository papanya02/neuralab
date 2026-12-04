import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
  CircleStop,
  Clock3,
  Cpu,
  Download,
  FileJson,
  Gauge,
  RotateCcw,
  ScrollText,
  Target,
  Terminal,
  Timer,
} from "lucide-react";
import type { Experiment, MetricRow } from "../types";
import type { StreamEvent } from "../api/client";
import { api } from "../api/client";
import { duration, int, metricAccent, num, pct, relativeTime, titleCase } from "../lib/format";
import { MetricLineChart } from "./charts";
import { Card, EmptyState, KeyValue, Notice, StatusBadge, Tabs } from "./ui";

const COST_KEYS = ["training_cost", "evaluation_cost"];
const ACCURACY_KEYS = ["training_accuracy", "evaluation_accuracy", "test_accuracy"];

function hasAny(rows: MetricRow[], keys: string[]): boolean {
  return rows.some((row) => keys.some((key) => typeof row[key] === "number"));
}

function bestOf(rows: MetricRow[], key: string): number | null {
  const values = rows
    .map((row) => row[key])
    .filter((value): value is number => typeof value === "number");
  return values.length ? Math.max(...values) : null;
}

function ProgressBar({ value }: { value: number }) {
  const pctValue = Math.max(0, Math.min(100, value * 100));
  return (
    <div className="softmax-track" style={{ height: 7, borderRadius: 999 }}>
      <div
        className="softmax-fill"
        style={{
          width: `${pctValue}%`,
          background: "linear-gradient(90deg, var(--cyan), var(--blue))",
        }}
      />
    </div>
  );
}

function eventMessage(event: StreamEvent): string {
  const payload = event.payload ?? {};
  return (
    payload.message ??
    payload.status ??
    payload.note ??
    (payload.epoch !== undefined ? `Epoch ${payload.epoch} complete` : null) ??
    (payload.model_id ? `Model registered: ${payload.model_id}` : null) ??
    event.type
  );
}

export function TrainingDashboard({
  experiment,
  metrics,
  events,
  onCancel,
  onNewRun,
  compact = false,
}: {
  experiment: Experiment;
  metrics: MetricRow[];
  events: StreamEvent[];
  onCancel?: () => void;
  onNewRun?: () => void;
  compact?: boolean;
}) {
  const [tab, setTab] = useState<"metrics" | "logs" | "config">("metrics");
  const [history, setHistory] = useState<StreamEvent[]>([]);

  useEffect(() => {
    let active = true;
    api
      .experimentEvents(experiment.id)
      .then((response) => {
        if (!active) return;
        setHistory(
          response.events.map((event) => ({
            seq: event.seq,
            type: event.type,
            payload: event.payload,
            created_at: event.created_at,
          })) as StreamEvent[],
        );
      })
      .catch(() => {
        if (active) setHistory([]);
      });
    return () => {
      active = false;
    };
  }, [experiment.id, experiment.status]);

  const rows = useMemo(
    () => [...metrics].sort((a, b) => a.epoch - b.epoch),
    [metrics],
  );

  const combinedEvents = useMemo(() => {
    const all = [...history, ...events];
    const seen = new Set<string>();
    return all
      .filter((event) => {
        const key = `${event.seq}-${event.type}-${eventMessage(event)}`;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      })
      .slice(-300);
  }, [history, events]);

  const bestValidation = bestOf(rows, "evaluation_accuracy");
  const finalTest = experiment.summary?.test_accuracy ?? null;
  const totalDuration =
    experiment.summary?.duration ??
    (experiment.started_at && experiment.finished_at
      ? (new Date(experiment.finished_at).getTime() - new Date(experiment.started_at).getTime()) / 1000
      : null);
  const lastEpoch = rows.length ? rows[rows.length - 1] : null;
  const running = experiment.status === "running" || experiment.status === "queued";

  return (
    <div className="stack">
      <Card
        padded={false}
        title={
          <span className="row" style={{ gap: 8 }}>
            <Activity size={15} className="cyan" /> {experiment.name}
          </span>
        }
        subtitle={
          <span className="row wrap" style={{ gap: 7 }}>
            <StatusBadge status={experiment.implementation} />
            <StatusBadge status={experiment.status} />
            <span className="mono" style={{ fontSize: 9.5 }}>{experiment.id}</span>
            <span>· updated {relativeTime(experiment.updated_at)}</span>
          </span>
        }
        actions={
          <div className="row wrap" style={{ gap: 6 }}>
            {experiment.model_id && (
              <Link to={`/inspector?model=${experiment.model_id}`} className="btn btn-sm">
                <ArrowUpRight size={13} /> Inspect model
              </Link>
            )}
            {running && onCancel && (
              <button className="btn btn-sm btn-danger" onClick={onCancel}>
                <CircleStop size={13} /> Cancel
              </button>
            )}
            {!running && onNewRun && (
              <button className="btn btn-sm" onClick={onNewRun}>
                <RotateCcw size={13} /> New run
              </button>
            )}
          </div>
        }
      >
        <div style={{ padding: "0 18px 16px" }}>
          <div className="row-between" style={{ marginBottom: 7 }}>
            <span className="mono muted" style={{ fontSize: 10 }}>
              EPOCH {experiment.current_epoch} / {experiment.total_epochs || "?"}
            </span>
            <span className="mono" style={{ fontSize: 10, color: "var(--cyan)" }}>
              {pct(experiment.progress, 0)}
            </span>
          </div>
          <ProgressBar value={experiment.progress} />
        </div>
      </Card>

      {experiment.status === "failed" && experiment.error && (
        <Notice tone="danger">
          <div className="stack-sm">
            <strong>Legacy worker failed</strong>
            <pre className="mono" style={{ margin: 0, whiteSpace: "pre-wrap", fontSize: 10.5 }}>
              {experiment.error}
            </pre>
          </div>
        </Notice>
      )}
      {experiment.status === "cancelled" && (
        <Notice tone="warning">This run was cancelled. Partial metrics are preserved.</Notice>
      )}

      <div className={compact ? "grid grid-4" : "grid grid-4"}>
        <div className="card stat">
          <div className="stat-label"><Gauge size={13} /> Current epoch</div>
          <div className="stat-value">{experiment.current_epoch || "—"}</div>
          <div className="stat-hint">{experiment.total_epochs} configured epochs</div>
        </div>
        <div className="card stat">
          <div className="stat-label"><Target size={13} /> Best validation</div>
          <div className="stat-value" style={{ color: "var(--cyan)" }}>
            {bestValidation === null ? "—" : pct(bestValidation)}
          </div>
          <div className="stat-hint">From real validation passes</div>
        </div>
        <div className="card stat">
          <div className="stat-label"><Cpu size={13} /> Test accuracy</div>
          <div className="stat-value" style={{ color: "var(--violet)" }}>
            {finalTest === null || finalTest === undefined ? "—" : pct(Number(finalTest))}
          </div>
          <div className="stat-hint">
            {experiment.summary?.test_correct !== undefined
              ? `${experiment.summary.test_correct} / ${experiment.summary.test_total} correct`
              : "Reported at the end of the run"}
          </div>
        </div>
        <div className="card stat">
          <div className="stat-label"><Timer size={13} /> Duration</div>
          <div className="stat-value">{duration(totalDuration)}</div>
          <div className="stat-hint">
            {lastEpoch?.duration !== undefined ? `Last epoch ${duration(lastEpoch.duration)}` : "Wall clock"}
          </div>
        </div>
      </div>

      <Card padded={false}>
        <div style={{ padding: "0 18px" }}>
          <Tabs
            value={tab}
            onChange={setTab}
            tabs={[
              { value: "metrics", label: "Metrics" },
              { value: "logs", label: `Logs (${combinedEvents.length})` },
              { value: "config", label: "Configuration" },
            ]}
          />
        </div>
        <div style={{ padding: 18 }}>
          {tab === "metrics" && (
            <div className="stack">
              {rows.length === 0 ? (
                <EmptyState icon={<Activity size={20} />} title="Waiting for the first epoch">
                  The Legacy worker is running. Metrics appear here as soon as the original
                  implementation reports them.
                </EmptyState>
              ) : (
                <>
                  <div className="grid grid-2">
                    <Card title="Cost" subtitle="Derived from the original implementation.">
                      {hasAny(rows, COST_KEYS) ? (
                        <MetricLineChart
                          data={rows}
                          series={[
                            { key: "training_cost", label: "Training cost", color: "#a78bfa" },
                            { key: "evaluation_cost", label: "Validation cost", color: "#f472b6" },
                          ]}
                          yUnit=""
                        />
                      ) : (
                        <Notice tone="info">
                          This implementation does not expose a per-epoch cost. The original
                          network3.SGD reports validation/test accuracy only.
                        </Notice>
                      )}
                    </Card>
                    <Card title="Accuracy" subtitle="Every value comes from a real evaluation pass.">
                      {hasAny(rows, ACCURACY_KEYS) ? (
                        <MetricLineChart
                          data={rows}
                          series={[
                            { key: "training_accuracy", label: "Training", color: "#60a5fa" },
                            { key: "evaluation_accuracy", label: "Validation", color: "#5eead4" },
                            { key: "test_accuracy", label: "Test", color: "#fbbf24", dashed: true },
                          ]}
                        />
                      ) : (
                        <Notice tone="info">No accuracy values have been reported yet.</Notice>
                      )}
                    </Card>
                  </div>

                  <div className="table-wrap">
                    <table className="table">
                      <thead>
                        <tr>
                          <th>Epoch</th>
                          <th>Training cost</th>
                          <th>Validation cost</th>
                          <th>Training acc.</th>
                          <th>Validation acc.</th>
                          <th>Test acc.</th>
                          <th>Duration</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rows.map((row) => (
                          <tr key={row.epoch}>
                            <td className="strong mono">{row.epoch}</td>
                            <td className="mono">{num(row.training_cost)}</td>
                            <td className="mono">{num(row.evaluation_cost)}</td>
                            <td className="mono">{pct(row.training_accuracy)}</td>
                            <td className="mono cyan">{pct(row.evaluation_accuracy)}</td>
                            <td className="mono violet">{pct(row.test_accuracy)}</td>
                            <td className="mono muted">{duration(row.duration)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {rows.some((row) => row.training_cost_source) && (
                    <Notice tone="warning">
                      network.py has no cost monitor. The displayed training and validation cost is
                      an instrumented quadratic cost derived from the same network state. It is
                      labelled per metric row and is not printed by the original code.
                    </Notice>
                  )}
                </>
              )}
            </div>
          )}

          {tab === "logs" && (
            <div className="stack-sm">
              <div className="row-between">
                <span className="field-hint">
                  Events persisted by the supervisor and streamed over SSE.
                </span>
                <span className="badge">{combinedEvents.length} events</span>
              </div>
              <div className="log">
                {combinedEvents.length === 0 && (
                  <div className="log-line">No log events recorded yet.</div>
                )}
                {combinedEvents.map((event, index) => {
                  const message = eventMessage(event);
                  const tone =
                    event.type === "error" || event.type === "failed"
                      ? "error"
                      : event.type === "done" || event.type === "model_registered"
                        ? "success"
                        : "";
                  return (
                    <div className={`log-line ${tone}`} key={`${event.seq}-${index}`}>
                      <span className="time">
                        {event.created_at
                          ? new Date(event.created_at).toLocaleTimeString()
                          : `#${event.seq}`}
                      </span>
                      <span className="mono" style={{ color: "var(--faint)" }}>
                        {event.type}
                      </span>
                      <span>{String(message)}</span>
                    </div>
                  );
                })}
              </div>
              <div className="row wrap" style={{ gap: 8 }}>
                <a className="btn btn-sm" href={api.exportExperimentUrl(experiment.id, "json")}>
                  <FileJson size={13} /> Export JSON
                </a>
                <a className="btn btn-sm" href={api.exportExperimentUrl(experiment.id, "csv")}>
                  <Download size={13} /> Export metrics CSV
                </a>
              </div>
            </div>
          )}

          {tab === "config" && (
            <div className="grid grid-2">
              <div className="stack">
                <div className="card-title row" style={{ gap: 7 }}>
                  <Terminal size={14} /> Experiment
                </div>
                <KeyValue
                  items={[
                    ["ID", <span className="mono">{experiment.id}</span>],
                    ["Implementation", <StatusBadge status={experiment.implementation} />],
                    ["Status", <StatusBadge status={experiment.status} />],
                    ["Seed", <span className="mono">{experiment.config.seed}</span>],
                    ["Created", relativeTime(experiment.created_at)],
                    ["Started", relativeTime(experiment.started_at)],
                    ["Finished", relativeTime(experiment.finished_at)],
                  ]}
                />
                <div className="hr" />
                <div className="card-title row" style={{ gap: 7 }}>
                  <Clock3 size={14} /> Training
                </div>
                <KeyValue
                  items={[
                    ["Epochs", experiment.config.training.epochs],
                    ["Mini-batch", experiment.config.training.mini_batch_size],
                    ["Learning rate η", experiment.config.training.eta],
                    ["L2 λ", experiment.config.training.lmbda],
                    ["Checkpoint every", experiment.config.training.checkpoint_every || "off"],
                  ]}
                />
              </div>
              <div className="stack">
                <div className="card-title row" style={{ gap: 7 }}>
                  <ScrollText size={14} /> Dataset subset
                </div>
                <KeyValue
                  items={[
                    ["Training", int(experiment.config.dataset.train_limit)],
                    ["Validation", int(experiment.config.dataset.validation_limit)],
                    ["Test", int(experiment.config.dataset.test_limit)],
                  ]}
                />
                <div className="hr" />
                <div className="card-title row" style={{ gap: 7 }}>
                  <Activity size={14} /> Architecture
                </div>
                <KeyValue
                  items={[
                    ["Kind", experiment.config.resolved?.kind ?? (experiment.implementation === "network3" ? "cnn" : "feedforward")],
                    ["Parameters", int(experiment.config.resolved?.parameter_count)],
                    [
                      "Layers",
                      experiment.implementation === "network3"
                        ? experiment.config.architecture.layers.map((layer) => titleCase(layer.type)).join(" → ")
                        : experiment.config.architecture.sizes.join(" → "),
                    ],
                  ]}
                />
                {experiment.config.resolved?.metrics_available && (
                  <>
                    <div className="hr" />
                    <div className="card-title">Metric availability</div>
                    <div className="row wrap" style={{ gap: 5 }}>
                      {Object.entries(experiment.config.resolved.metrics_available)
                        .filter(([, value]) => typeof value === "boolean")
                        .map(([key, value]) => (
                          <span
                            key={key}
                            className={`badge ${value ? "badge-success" : ""}`}
                            style={!value ? { color: "var(--faint)" } : undefined}
                          >
                            {value ? "✓" : "—"} {titleCase(key)}
                          </span>
                        ))}
                    </div>
                    {experiment.config.resolved.metrics_available.training_cost_note && (
                      <div className="field-hint">
                        {experiment.config.resolved.metrics_available.training_cost_note}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </Card>

      {lastEpoch && (
        <div className="row wrap" style={{ gap: 8 }}>
          {Object.entries(lastEpoch)
            .filter(([key, value]) => key !== "epoch" && typeof value === "number")
            .slice(0, 8)
            .map(([key, value]) => (
              <span
                key={key}
                className="badge"
                style={{ color: metricAccent(key), borderColor: "var(--border)" }}
              >
                {titleCase(key)} {num(Number(value))}
              </span>
            ))}
        </div>
      )}
    </div>
  );
}

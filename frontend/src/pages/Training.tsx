import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  CircleStop,
  Filter,
  FlaskConical,
  Gauge,
  ListFilter,
  Play,
  RefreshCw,
  Search,
  Target,
  Timer,
  Trophy,
} from "lucide-react";
import { api } from "../api/client";
import { useApi, useExperimentStream } from "../hooks";
import { duration, int, pct, relativeTime } from "../lib/format";
import { TrainingDashboard } from "../components/TrainingDashboard";
import {
  Card,
  EmptyState,
  ErrorState,
  Loading,
  MetricCard,
  Notice,
  PageHero,
  StatusBadge,
} from "../components/ui";

export function TrainingPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const experiments = useApi(() => api.listExperiments(200), []);
  const [implementation, setImplementation] = useState("all");
  const [status, setStatus] = useState("all");
  const [query, setQuery] = useState("");
  const selectedId = searchParams.get("id");

  useEffect(() => {
    const timer = window.setInterval(() => experiments.reload(), 5000);
    return () => window.clearInterval(timer);
  }, [experiments.reload]);

  const all = experiments.data?.experiments ?? [];
  const filtered = useMemo(
    () =>
      all.filter((experiment) => {
        if (implementation !== "all" && experiment.implementation !== implementation) return false;
        if (status !== "all" && experiment.status !== status) return false;
        if (query && !`${experiment.name} ${experiment.id}`.toLowerCase().includes(query.toLowerCase()))
          return false;
        return true;
      }),
    [all, implementation, status, query],
  );

  const stream = useExperimentStream(selectedId);

  const running = all.filter((experiment) => experiment.status === "running" || experiment.status === "queued");
  const completed = all.filter((experiment) => experiment.status === "completed");
  const best = completed.reduce<number | null>((current, experiment) => {
    const value = Number(experiment.summary?.test_accuracy);
    if (!Number.isFinite(value)) return current;
    return current === null ? value : Math.max(current, value);
  }, null);
  const totalDuration = all.reduce((sum, experiment) => {
    const value = Number(experiment.summary?.duration);
    return sum + (Number.isFinite(value) ? value : 0);
  }, 0);

  const select = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("id", id);
    setSearchParams(next);
  };

  return (
    <>
      <PageHero
        eyebrow="Training"
        title={
          <>
            Live runs and <span className="gradient">execution history</span>
          </>
        }
        description="Metrics stream from the original implementation through the supervisor. Nothing on this page is simulated or re-computed."
        actions={
          <>
            <button className="btn" onClick={experiments.reload}>
              <RefreshCw size={14} /> Refresh
            </button>
            <Link to="/playground" className="btn btn-primary">
              <Play size={14} /> New experiment
            </Link>
          </>
        }
      />

      {experiments.error && <ErrorState message={experiments.error} onRetry={experiments.reload} />}

      <div className="grid grid-4 mb-4">
        <MetricCard
          label="Total runs"
          value={experiments.loading ? "…" : int(all.length)}
          hint="Persisted experiments"
          icon={<Activity size={13} />}
          accent="var(--cyan)"
        />
        <MetricCard
          label="Active"
          value={int(running.length)}
          hint="Queued or running workers"
          icon={<Gauge size={13} />}
          accent="var(--amber)"
        />
        <MetricCard
          label="Best test accuracy"
          value={best === null ? "—" : pct(best)}
          hint="Across completed runs"
          icon={<Trophy size={13} />}
          accent="var(--violet)"
        />
        <MetricCard
          label="Compute time"
          value={duration(totalDuration)}
          hint="Sum of recorded run durations"
          icon={<Timer size={13} />}
          accent="var(--blue)"
        />
      </div>

      <div className="grid grid-sidebar">
        <div className="stack">
          <Card
            title="Runs"
            subtitle={`${filtered.length} of ${all.length} experiments`}
            padded={false}
            actions={
              <div className="row wrap" style={{ gap: 6 }}>
                <div className="row" style={{ gap: 5 }}>
                  <Search size={13} className="muted" />
                  <input
                    className="input"
                    placeholder="Search name or id"
                    value={query}
                    style={{ width: 150, height: 28, fontSize: 11 }}
                    onChange={(event) => setQuery(event.target.value)}
                  />
                </div>
                <select
                  className="select"
                  value={implementation}
                  style={{ width: 120, height: 28, fontSize: 11 }}
                  onChange={(event) => setImplementation(event.target.value)}
                >
                  <option value="all">All engines</option>
                  <option value="network">network.py</option>
                  <option value="network2">network2.py</option>
                  <option value="network3">network3.py</option>
                </select>
                <select
                  className="select"
                  value={status}
                  style={{ width: 112, height: 28, fontSize: 11 }}
                  onChange={(event) => setStatus(event.target.value)}
                >
                  <option value="all">All statuses</option>
                  <option value="queued">Queued</option>
                  <option value="running">Running</option>
                  <option value="completed">Completed</option>
                  <option value="failed">Failed</option>
                  <option value="cancelled">Cancelled</option>
                </select>
              </div>
            }
          >
            {experiments.loading ? (
              <Loading />
            ) : filtered.length === 0 ? (
              <EmptyState
                icon={<FlaskConical size={20} />}
                title={all.length === 0 ? "No experiments yet" : "No runs match the filters"}
                action={
                  all.length === 0 ? (
                    <Link to="/playground" className="btn btn-primary btn-sm">
                      Launch the first run
                    </Link>
                  ) : (
                    <button
                      className="btn btn-sm"
                      onClick={() => {
                        setImplementation("all");
                        setStatus("all");
                        setQuery("");
                      }}
                    >
                      Clear filters
                    </button>
                  )
                }
              >
                {all.length === 0
                  ? "Configure a feedforward network or a small CNN in the Playground."
                  : "Adjust the engine, status or search filters."}
              </EmptyState>
            ) : (
              <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Experiment</th>
                      <th>Engine</th>
                      <th>Status</th>
                      <th>Epoch</th>
                      <th>Validation</th>
                      <th>Test</th>
                      <th>Updated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((experiment) => (
                      <tr
                        key={experiment.id}
                        className="pointer"
                        style={{
                          background:
                            selectedId === experiment.id ? "rgba(94,234,212,.045)" : undefined,
                        }}
                        onClick={() => select(experiment.id)}
                      >
                        <td>
                          <div className="strong">{experiment.name}</div>
                          <div className="mono muted" style={{ fontSize: 9 }}>{experiment.id}</div>
                        </td>
                        <td><StatusBadge status={experiment.implementation} /></td>
                        <td><StatusBadge status={experiment.status} /></td>
                        <td className="mono">
                          {experiment.current_epoch}/{experiment.total_epochs}
                        </td>
                        <td className="mono cyan">
                          {experiment.metrics?.length
                            ? pct(
                                Math.max(
                                  ...experiment.metrics
                                    .map((row) => row.evaluation_accuracy)
                                    .filter((value): value is number => typeof value === "number"),
                                  0,
                                ),
                              )
                            : "—"}
                        </td>
                        <td className="mono violet">
                          {experiment.summary?.test_accuracy !== undefined
                            ? pct(Number(experiment.summary.test_accuracy))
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

          {stream.experiment ? (
            <TrainingDashboard
              experiment={stream.experiment}
              metrics={stream.experiment.metrics || []}
              events={stream.events}
              onCancel={stream.cancel}
            />
          ) : selectedId ? (
            stream.loading ? (
              <Loading label="Loading experiment" />
            ) : stream.error ? (
              <ErrorState message={stream.error} onRetry={() => stream.refresh(selectedId)} />
            ) : (
              <Card>
                <EmptyState icon={<Activity size={20} />} title="Experiment unavailable">
                  It may have been deleted. Select another run.
                </EmptyState>
              </Card>
            )
          ) : (
            <Card>
              <EmptyState
                icon={<Target size={20} />}
                title="Select a run"
                action={
                  <Link to="/playground" className="btn btn-sm btn-primary">
                    Or start a new experiment <ArrowRight size={13} />
                  </Link>
                }
              >
                Choose any experiment from the table to open its live dashboard, charts, event
                log and configuration.
              </EmptyState>
            </Card>
          )}
        </div>

        <div className="stack">
          <Card
            title="Active workers"
            subtitle="Runs currently attached to a Python 2.7 process."
            actions={<ListFilter size={15} className="muted" />}
          >
            {running.length === 0 ? (
              <div className="field-hint">No worker is currently running.</div>
            ) : (
              <div className="stack-sm">
                {running.map((experiment) => (
                  <button
                    key={experiment.id}
                    className="row-between pointer"
                    style={{
                      padding: "9px 10px",
                      border: "1px solid var(--border)",
                      borderRadius: 9,
                      background: "rgba(255,255,255,.012)",
                      textAlign: "left",
                    }}
                    onClick={() => select(experiment.id)}
                  >
                    <div>
                      <div className="strong" style={{ fontSize: 12 }}>{experiment.name}</div>
                      <div className="field-hint">
                        epoch {experiment.current_epoch}/{experiment.total_epochs} ·{" "}
                        {pct(experiment.progress, 0)}
                      </div>
                    </div>
                    <span className="status-dot live" />
                  </button>
                ))}
              </div>
            )}
          </Card>

          <Card title="About the metrics" subtitle="Provenance matters.">
            <div className="stack-sm">
              <Notice tone="info">
                Feedforward runs report training cost/accuracy and validation cost/accuracy. For
                network.py the cost is an instrumented quadratic metric, labelled in every row.
              </Notice>
              <Notice tone="warning">
                CNN runs report validation accuracy and the test accuracy printed by
                network3.SGD. Training loss is not available and is never invented.
              </Notice>
              <div className="hr" />
              <div className="row-between">
                <span className="field-hint">Total epoch rows</span>
                <span className="mono">{int(all.reduce((sum, e) => sum + (e.metrics?.length ?? 0), 0))}</span>
              </div>
              <div className="row-between">
                <span className="field-hint">Failed runs</span>
                <span className="mono">{int(all.filter((e) => e.status === "failed").length)}</span>
              </div>
              <div className="row-between">
                <span className="field-hint">Registered models</span>
                <span className="mono">
                  {int(all.filter((e) => Boolean(e.model_id)).length)}
                </span>
              </div>
              <Link to="/experiments" className="btn btn-sm mt-2">
                Open experiment archive <ArrowRight size={13} />
              </Link>
            </div>
          </Card>

          {stream.experiment && (
            <Card title="Quick actions" subtitle={stream.experiment.name}>
              <div className="stack-sm">
                {stream.experiment.model_id && (
                  <Link to={`/inspector?model=${stream.experiment.model_id}`} className="btn btn-sm">
                    Inspect weights & gradients
                  </Link>
                )}
                {stream.experiment.implementation === "network3" && stream.experiment.model_id && (
                  <Link to={`/cnn-explorer?model=${stream.experiment.model_id}`} className="btn btn-sm">
                    Open CNN Explorer
                  </Link>
                )}
                <a
                  className="btn btn-sm"
                  href={api.exportExperimentUrl(stream.experiment.id, "csv")}
                >
                  Export metrics CSV
                </a>
                <Link to={`/experiments?open=${stream.experiment.id}`} className="btn btn-sm">
                  Open in experiment archive
                </Link>
                {["running", "queued"].includes(stream.experiment.status) && (
                  <button className="btn btn-sm btn-danger" onClick={stream.cancel}>
                    <CircleStop size={13} /> Cancel this run
                  </button>
                )}
              </div>
            </Card>
          )}
        </div>
      </div>
    </>
  );
}

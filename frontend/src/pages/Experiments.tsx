import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Check,
  CircleStop,
  Columns3,
  Download,
  FileJson,
  FlaskConical,
  History,
  Play,
  Plus,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import type { Experiment } from "../types";
import { api } from "../api/client";
import { useApi, useExperimentStream } from "../hooks";
import { cn, duration, int, pct, relativeTime } from "../lib/format";
import { TrainingDashboard } from "../components/TrainingDashboard";
import {
  Card,
  EmptyState,
  ErrorState,
  Loading,
  MetricCard,
  Notice,
  PageHeader,
  StatusBadge,
} from "../components/ui";

function bestValidation(experiment: Experiment): number | null {
  const values = (experiment.metrics ?? [])
    .map((row) => row.evaluation_accuracy)
    .filter((value): value is number => typeof value === "number");
  return values.length ? Math.max(...values) : null;
}

export function ExperimentsPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const experiments = useApi(() => api.listExperiments(300), []);
  const [implementation, setImplementation] = useState("all");
  const [status, setStatus] = useState("all");
  const [query, setQuery] = useState("");
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<Experiment[] | null>(null);
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const selectedId = searchParams.get("open") ?? searchParams.get("id");
  const stream = useExperimentStream(selectedId);

  useEffect(() => {
    const timer = window.setInterval(() => experiments.reload(), 5000);
    return () => window.clearInterval(timer);
  }, [experiments.reload]);

  const list = experiments.data?.experiments ?? [];
  const filtered = useMemo(
    () =>
      list.filter((experiment) => {
        if (implementation !== "all" && experiment.implementation !== implementation) return false;
        if (status !== "all" && experiment.status !== status) return false;
        if (query && !`${experiment.name} ${experiment.id}`.toLowerCase().includes(query.toLowerCase()))
          return false;
        return true;
      }),
    [list, implementation, status, query],
  );

  const completed = list.filter((experiment) => experiment.status === "completed");
  const best = completed.reduce<number | null>((current, experiment) => {
    const value = Number(experiment.summary?.test_accuracy);
    if (!Number.isFinite(value)) return current;
    return current === null ? value : Math.max(current, value);
  }, null);

  const select = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("open", id);
    setSearchParams(next);
  };

  const toggleCompare = (id: string) =>
    setCompareIds((previous) =>
      previous.includes(id) ? previous.filter((item) => item !== id) : [...previous, id],
    );

  const runCompare = async () => {
    if (compareIds.length < 2) return;
    setComparing(true);
    setCompareError(null);
    try {
      const response = await api.compareExperiments(compareIds);
      setCompareResult(response.experiments);
    } catch (error) {
      setCompareError(error instanceof Error ? error.message : String(error));
    } finally {
      setComparing(false);
    }
  };

  const remove = async (experiment: Experiment) => {
    if (!window.confirm(`Delete experiment "${experiment.name}"? Metrics and events are removed; registered model artifacts stay in the library.`))
      return;
    await api.deleteExperiment(experiment.id);
    setCompareIds((previous) => previous.filter((id) => id !== experiment.id));
    if (selectedId === experiment.id) {
      const next = new URLSearchParams(searchParams);
      next.delete("open");
      next.delete("id");
      setSearchParams(next, { replace: true });
    }
    experiments.reload();
  };

  const cloneToPlayground = (experiment: Experiment) => {
    window.localStorage.setItem(
      "neuralab.architectureDraft",
      JSON.stringify({
        name: `${experiment.name} copy`,
        architecture: experiment.config.architecture,
      }),
    );
    navigate("/playground");
  };

  return (
    <>
      <PageHeader
        eyebrow="Experiments"
        title="The experiment archive"
        description="Every run, metric row, failure and artifact link is persisted locally. Select a run to inspect its real training history."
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
          label="Experiments"
          value={experiments.loading ? "…" : int(list.length)}
          hint="All persisted runs"
          icon={<History size={13} />}
          accent="var(--cyan)"
        />
        <MetricCard
          label="Completed"
          value={int(completed.length)}
          hint={`${list.filter((experiment) => experiment.status === "failed").length} failed`}
          icon={<FlaskConical size={13} />}
          accent="var(--green)"
        />
        <MetricCard
          label="Best test accuracy"
          value={best === null ? "—" : pct(best)}
          hint="Completed runs only"
          icon={<Check size={13} />}
          accent="var(--violet)"
        />
        <MetricCard
          label="Epoch rows"
          value={int(list.reduce((sum, experiment) => sum + (experiment.metrics?.length ?? 0), 0))}
          hint="Real metric records"
          icon={<Columns3 size={13} />}
          accent="var(--amber)"
        />
      </div>

      <div className="grid grid-sidebar">
        <div className="stack">
          <Card
            title="Runs"
            subtitle={`${filtered.length} of ${list.length}`}
            padded={false}
            actions={
              <div className="row wrap" style={{ gap: 6 }}>
                <div className="row" style={{ gap: 5 }}>
                  <Search size={13} className="muted" />
                  <input
                    className="input"
                    placeholder="Search"
                    value={query}
                    style={{ width: 130, height: 28, fontSize: 11 }}
                    onChange={(event) => setQuery(event.target.value)}
                  />
                </div>
                <select
                  className="select"
                  value={implementation}
                  style={{ width: 118, height: 28, fontSize: 11 }}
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
                icon={<History size={20} />}
                title={list.length === 0 ? "No experiments yet" : "No runs match"}
                action={
                  list.length === 0 ? (
                    <Link to="/playground" className="btn btn-primary btn-sm">
                      Launch the first run
                    </Link>
                  ) : (
                    <button
                      className="btn btn-sm"
                      onClick={() => { setImplementation("all"); setStatus("all"); setQuery(""); }}
                    >
                      Clear filters
                    </button>
                  )
                }
              >
                {list.length === 0
                  ? "The archive is populated by real Legacy executions."
                  : "Adjust the engine, status or search filter."}
              </EmptyState>
            ) : (
              <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Compare</th>
                      <th>Experiment</th>
                      <th>Engine</th>
                      <th>Status</th>
                      <th>Epochs</th>
                      <th>Test</th>
                      <th>Duration</th>
                      <th>Updated</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((experiment) => (
                      <tr
                        key={experiment.id}
                        className="pointer"
                        style={{
                          background: selectedId === experiment.id ? "rgba(94,234,212,.045)" : undefined,
                        }}
                        onClick={() => select(experiment.id)}
                      >
                        <td onClick={(event) => event.stopPropagation()}>
                          <button
                            className={cn("btn btn-sm btn-icon", compareIds.includes(experiment.id) && "btn-primary")}
                            aria-label="Select for comparison"
                            onClick={() => toggleCompare(experiment.id)}
                          >
                            {compareIds.includes(experiment.id) ? <Check size={12} /> : <Plus size={12} />}
                          </button>
                        </td>
                        <td>
                          <div className="strong">{experiment.name}</div>
                          <div className="mono muted" style={{ fontSize: 9 }}>{experiment.id}</div>
                        </td>
                        <td><StatusBadge status={experiment.implementation} /></td>
                        <td><StatusBadge status={experiment.status} /></td>
                        <td className="mono">{experiment.current_epoch}/{experiment.total_epochs}</td>
                        <td className="mono cyan">
                          {experiment.summary?.test_accuracy !== undefined
                            ? pct(Number(experiment.summary.test_accuracy))
                            : "—"}
                        </td>
                        <td className="mono muted">{duration(experiment.summary?.duration)}</td>
                        <td className="muted nowrap">{relativeTime(experiment.updated_at)}</td>
                        <td>
                          <div className="row" style={{ gap: 2 }}>
                            {["running", "queued"].includes(experiment.status) && (
                              <button
                                className="btn btn-ghost btn-sm btn-icon"
                                aria-label="Cancel experiment"
                                onClick={async (event) => {
                                  event.stopPropagation();
                                  await api.cancelExperiment(experiment.id);
                                  experiments.reload();
                                }}
                              >
                                <CircleStop size={13} />
                              </button>
                            )}
                            <button
                              className="btn btn-ghost btn-sm btn-icon"
                              aria-label="Delete experiment"
                              onClick={(event) => {
                                event.stopPropagation();
                                void remove(experiment);
                              }}
                            >
                              <Trash2 size={13} />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="card-footer">
              <span className="field-hint">{compareIds.length} selected</span>
              <div className="row" style={{ gap: 6 }}>
                <button className="btn btn-sm" onClick={() => { setCompareIds([]); setCompareResult(null); }}>
                  Clear
                </button>
                <button
                  className="btn btn-sm btn-primary"
                  disabled={compareIds.length < 2 || comparing}
                  onClick={runCompare}
                >
                  <Columns3 size={13} /> {comparing ? "Comparing…" : "Compare"}
                </button>
              </div>
            </div>
          </Card>

          {compareError && <ErrorState message={compareError} />}
          {compareResult && (
            <Card title="Experiment comparison" subtitle="Recorded outcomes, not re-evaluations." padded={false}>
              <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Experiment</th>
                      <th>Engine</th>
                      <th>Status</th>
                      <th>Epochs</th>
                      <th>Best validation</th>
                      <th>Test accuracy</th>
                      <th>Duration</th>
                    </tr>
                  </thead>
                  <tbody>
                    {compareResult.map((experiment) => (
                      <tr key={experiment.id}>
                        <td>
                          <div className="strong">{experiment.name}</div>
                          <div className="mono muted" style={{ fontSize: 9 }}>{experiment.id}</div>
                        </td>
                        <td><StatusBadge status={experiment.implementation} /></td>
                        <td><StatusBadge status={experiment.status} /></td>
                        <td className="mono">{experiment.metrics?.length ?? 0}</td>
                        <td className="mono cyan">{pct(bestValidation(experiment))}</td>
                        <td className="mono violet">{pct(experiment.summary?.test_accuracy)}</td>
                        <td className="mono muted">{duration(experiment.summary?.duration)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {stream.experiment ? (
            <TrainingDashboard
              experiment={stream.experiment}
              metrics={stream.experiment.metrics || []}
              events={stream.events}
              onCancel={stream.cancel}
              onNewRun={() => cloneToPlayground(stream.experiment!)}
            />
          ) : selectedId ? (
            stream.loading ? (
              <Loading label="Loading experiment" />
            ) : (
              <Card>
                <EmptyState icon={<History size={20} />} title="Experiment unavailable">
                  It may have been deleted. Select another run.
                </EmptyState>
              </Card>
            )
          ) : (
            <Card>
              <EmptyState
                icon={<History size={20} />}
                title="Select an experiment"
                action={
                  <Link to="/playground" className="btn btn-sm btn-primary">
                    Start a new run <ArrowRight size={13} />
                  </Link>
                }
              >
                Choose a run to open its full dashboard, event log, configuration and exports.
              </EmptyState>
            </Card>
          )}
        </div>

        <div className="stack">
          {stream.experiment ? (
            <>
              <Card title="Exports" subtitle="Raw persisted data.">
                <div className="stack-sm">
                  <a className="btn btn-sm" href={api.exportExperimentUrl(stream.experiment.id, "json")}>
                    <FileJson size={13} /> Full experiment JSON
                  </a>
                  <a className="btn btn-sm" href={api.exportExperimentUrl(stream.experiment.id, "csv")}>
                    <Download size={13} /> Metrics CSV
                  </a>
                  <button className="btn btn-sm" onClick={() => cloneToPlayground(stream.experiment!)}>
                    <FlaskConical size={13} /> Clone configuration
                  </button>
                  <button className="btn btn-sm btn-danger" onClick={() => void remove(stream.experiment!)}>
                    <Trash2 size={13} /> Delete experiment
                  </button>
                </div>
              </Card>
              {stream.experiment.model_id && (
                <Card title="Registered model" subtitle="The final artifact for this run.">
                  <div className="stack-sm">
                    <span className="mono" style={{ fontSize: 10.5 }}>{stream.experiment.model_id}</span>
                    <Link to={`/inspector?model=${stream.experiment.model_id}`} className="btn btn-sm">
                      Inspect parameters
                    </Link>
                    {stream.experiment.implementation === "network3" && (
                      <Link to={`/cnn-explorer?model=${stream.experiment.model_id}`} className="btn btn-sm">
                        Open CNN Explorer
                      </Link>
                    )}
                  </div>
                </Card>
              )}
            </>
          ) : (
            <Card title="Archive notes" subtitle="Persistence and provenance.">
              <div className="stack-sm">
                <Notice tone="info">
                  Experiments are stored in the local SQLite database. Metrics come from the
                  Legacy worker; the archive never re-runs or edits them.
                </Notice>
                <Notice tone="warning">
                  Deleting an experiment removes its metric and event history. Model artifacts
                  already registered in the library remain downloadable.
                </Notice>
                <div className="hr" />
                <div className="row-between">
                  <span className="field-hint">Failed runs</span>
                  <span className="mono">{int(list.filter((experiment) => experiment.status === "failed").length)}</span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Cancelled runs</span>
                  <span className="mono">{int(list.filter((experiment) => experiment.status === "cancelled").length)}</span>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>
    </>
  );
}

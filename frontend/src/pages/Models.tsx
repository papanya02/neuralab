import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  Boxes,
  Check,
  Columns3,
  Download,
  FileJson,
  Filter,
  Grid3X3,
  Layers,
  Plus,
  RefreshCw,
  ScanSearch,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import type { ArchitectureConfig, Implementation, Model, ValidationResult } from "../types";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { defaultArchitecture, parameterCount } from "../lib/config";
import { bytes, cn, int, num, pct, relativeTime, titleCase } from "../lib/format";
import { ArchitectureEditor } from "../components/ArchitectureEditor";
import {
  Card,
  EmptyState,
  ErrorState,
  KeyValue,
  Loading,
  MetricCard,
  Modal,
  Notice,
  PageHeader,
  StatusBadge,
} from "../components/ui";

function inferArchitecture(
  artifact: any,
  implementation: Implementation,
): ArchitectureConfig | null {
  if (implementation === "network3") {
    const layers = artifact?.architecture?.layers;
    if (Array.isArray(layers) && layers.length) {
      return {
        implementation: "network3",
        sizes: [],
        activation: artifact.architecture.activation ?? "sigmoid",
        cost: "cross_entropy",
        initialization: "default",
        layers: layers.map((layer: any) => ({
          type: layer.type,
          filters: layer.filters ?? null,
          in_channels: layer.in_channels ?? null,
          filter_size: layer.filter_size ?? null,
          pool_size: layer.pool_size ?? null,
          n_in: layer.n_in ?? null,
          n_out: layer.n_out ?? null,
          activation: layer.activation ?? "sigmoid",
          p_dropout: layer.p_dropout ?? 0,
        })),
      };
    }
  }
  if (Array.isArray(artifact?.sizes)) {
    return {
      ...defaultArchitecture(implementation),
      sizes: artifact.sizes.map((value: number) => Number(value)),
      cost: implementation === "network" ? "quadratic" : "cross_entropy",
    };
  }
  if (Array.isArray(artifact?.weights)) {
    const sizes = [artifact.weights[0]?.length, ...artifact.weights.map((w: any[]) => w.length)];
    return {
      ...defaultArchitecture(implementation),
      sizes,
      cost: implementation === "network" ? "quadratic" : "cross_entropy",
    };
  }
  return null;
}

export function ModelsPage() {
  const models = useApi(() => api.listModels(), []);
  const [searchParams, setSearchParams] = useSearchParams();
  const [implementation, setImplementation] = useState("all");
  const [query, setQuery] = useState("");
  const [importOpen, setImportOpen] = useState(false);
  const [importName, setImportName] = useState("Imported Legacy model");
  const [importImpl, setImportImpl] = useState<Implementation>("network2");
  const [importArch, setImportArch] = useState<ArchitectureConfig>(() => defaultArchitecture("network2"));
  const [importJson, setImportJson] = useState("");
  const [importError, setImportError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [importValidation, setImportValidation] = useState<ValidationResult | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<any>(null);
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const selectedId = searchParams.get("model");

  const list = models.data?.models ?? [];
  const selected = list.find((model) => model.id === selectedId) ?? null;
  const overview = useApi<{ model: Model; overview: any } | null>(
    () => (selectedId ? api.modelOverview(selectedId, null, false) : Promise.resolve(null)),
    [selectedId],
  );

  useEffect(() => {
    if (selectedId || !list.length) return;
    const next = new URLSearchParams(searchParams);
    next.set("model", list[0].id);
    setSearchParams(next, { replace: true });
  }, [selectedId, list, searchParams, setSearchParams]);

  const filtered = useMemo(
    () =>
      list.filter((model) => {
        if (implementation !== "all" && model.implementation !== implementation) return false;
        if (query && !`${model.name} ${model.id}`.toLowerCase().includes(query.toLowerCase())) return false;
        return true;
      }),
    [list, implementation, query],
  );

  const select = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("model", id);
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
      setCompareResult(await api.compareModels(compareIds));
    } catch (error) {
      setCompareError(error instanceof Error ? error.message : String(error));
    } finally {
      setComparing(false);
    }
  };

  const deleteModel = async (model: Model) => {
    if (!window.confirm(`Delete "${model.name}" and its artifact? This cannot be undone.`)) return;
    await api.deleteModel(model.id);
    if (selectedId === model.id) {
      const next = new URLSearchParams(searchParams);
      next.delete("model");
      setSearchParams(next, { replace: true });
    }
    setCompareIds((previous) => previous.filter((id) => id !== model.id));
    models.reload();
  };

  const loadImportFile = async (file: File) => {
    setImportError(null);
    try {
      const text = await file.text();
      setImportJson(text);
      const artifact = JSON.parse(text);
      const inferredImpl: Implementation =
        artifact?.implementation === "network3"
          ? "network3"
          : artifact?.cost && String(artifact.cost).toLowerCase().includes("cross")
            ? "network2"
            : artifact?.implementation === "network2"
              ? "network2"
              : "network";
      setImportImpl(inferredImpl);
      const architecture = inferArchitecture(artifact, inferredImpl);
      if (architecture) setImportArch(architecture);
      if (!importName || importName === "Imported Legacy model") {
        setImportName(file.name.replace(/\.json$/i, "") || "Imported Legacy model");
      }
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Could not read the JSON file.");
    }
  };

  const submitImport = async () => {
    setImportError(null);
    setImportValidation(null);
    let artifact: any;
    try {
      artifact = JSON.parse(importJson);
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Invalid JSON.");
      return;
    }
    setImporting(true);
    try {
      const response = await api.importModel({
        name: importName,
        implementation: importImpl,
        architecture: importArch,
        artifact,
        metadata: { imported: true, source: "user upload" },
      });
      setImportValidation(response.validation);
      models.reload();
      select(response.model.id);
      setImportOpen(false);
      setImportJson("");
      setImportName("Imported Legacy model");
    } catch (error: any) {
      const detail = error?.payload?.detail;
      setImportError(
        detail?.errors?.join("; ") ?? (error instanceof Error ? error.message : String(error)),
      );
    } finally {
      setImporting(false);
    }
  };

  return (
    <>
      <PageHeader
        eyebrow="Models"
        title="Artifact library"
        description="Final models and checkpoints produced by real Legacy runs, plus imported JSON artifacts. Downloads preserve the original serialization."
        actions={
          <>
            <button className="btn" onClick={models.reload}>
              <RefreshCw size={14} /> Refresh
            </button>
            <button className="btn btn-primary" onClick={() => setImportOpen(true)}>
              <Upload size={14} /> Import JSON
            </button>
          </>
        }
      />

      {models.error && <ErrorState message={models.error} onRetry={models.reload} />}

      <div className="grid grid-4 mb-4">
        <MetricCard
          label="Models"
          value={models.loading ? "…" : int(list.length)}
          hint="Final artifacts and checkpoints"
          icon={<Boxes size={13} />}
          accent="var(--cyan)"
        />
        <MetricCard
          label="Feedforward"
          value={int(list.filter((model) => model.implementation !== "network3").length)}
          hint="network.py + network2.py"
          icon={<Layers size={13} />}
          accent="var(--blue)"
        />
        <MetricCard
          label="CNN"
          value={int(list.filter((model) => model.implementation === "network3").length)}
          hint="network3.py artifacts"
          icon={<Grid3X3 size={13} />}
          accent="var(--violet)"
        />
        <MetricCard
          label="Artifact bytes"
          value={bytes(list.reduce((sum, model) => sum + (model.size_bytes || 0), 0))}
          hint="On disk in .neuralab/artifacts"
          icon={<FileJson size={13} />}
          accent="var(--amber)"
        />
      </div>

      <div className="grid grid-sidebar">
        <Card
          title="Models"
          subtitle={`${filtered.length} of ${list.length} artifacts`}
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
                style={{ width: 120, height: 28, fontSize: 11 }}
                onChange={(event) => setImplementation(event.target.value)}
              >
                <option value="all">All engines</option>
                <option value="network">network.py</option>
                <option value="network2">network2.py</option>
                <option value="network3">network3.py</option>
              </select>
            </div>
          }
        >
          {models.loading ? (
            <Loading />
          ) : filtered.length === 0 ? (
            <EmptyState
              icon={<Boxes size={20} />}
              title={list.length === 0 ? "No models yet" : "No models match"}
              action={
                list.length === 0 ? (
                  <Link to="/playground" className="btn btn-sm btn-primary">
                    Train a model
                  </Link>
                ) : (
                  <button
                    className="btn btn-sm"
                    onClick={() => { setImplementation("all"); setQuery(""); }}
                  >
                    Clear filters
                  </button>
                )
              }
            >
              {list.length === 0
                ? "Complete an experiment to register its final artifact."
                : "Adjust the engine or search filter."}
            </EmptyState>
          ) : (
            <div className="table-wrap" style={{ border: 0, borderRadius: 0 }}>
              <table className="table">
                <thead>
                  <tr>
                    <th>Compare</th>
                    <th>Model</th>
                    <th>Engine</th>
                    <th>Test</th>
                    <th>Size</th>
                    <th>Created</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((model) => (
                    <tr
                      key={model.id}
                      className="pointer"
                      style={{
                        background: selectedId === model.id ? "rgba(94,234,212,.045)" : undefined,
                      }}
                      onClick={() => select(model.id)}
                    >
                      <td onClick={(event) => event.stopPropagation()}>
                        <button
                          className={cn("btn btn-sm btn-icon", compareIds.includes(model.id) && "btn-primary")}
                          aria-label="Select for comparison"
                          onClick={() => toggleCompare(model.id)}
                        >
                          {compareIds.includes(model.id) ? <Check size={12} /> : <Plus size={12} />}
                        </button>
                      </td>
                      <td>
                        <div className="strong">{model.name}</div>
                        <div className="mono muted" style={{ fontSize: 9 }}>{model.id}</div>
                        {model.metadata?.checkpoint && (
                          <span className="badge badge-warning">checkpoint</span>
                        )}
                      </td>
                      <td><StatusBadge status={model.implementation} /></td>
                      <td className="mono cyan">{pct(model.metadata?.summary?.test_accuracy)}</td>
                      <td className="mono muted">{bytes(model.size_bytes)}</td>
                      <td className="muted nowrap">{relativeTime(model.created_at)}</td>
                      <td>
                        <div className="row" style={{ gap: 2 }}>
                          <Link
                            to={`/inspector?model=${model.id}`}
                            className="btn btn-ghost btn-sm btn-icon"
                            aria-label="Inspect model"
                            onClick={(event) => event.stopPropagation()}
                          >
                            <ScanSearch size={13} />
                          </Link>
                          <button
                            className="btn btn-ghost btn-sm btn-icon"
                            aria-label="Delete model"
                            onClick={(event) => {
                              event.stopPropagation();
                              void deleteModel(model);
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
            <span className="field-hint">
              {compareIds.length} selected for comparison
            </span>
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

        <div className="stack">
          {selected ? (
            <Card
              title={selected.name}
              subtitle={<span className="row wrap" style={{ gap: 6 }}><StatusBadge status={selected.implementation} /><span className="mono" style={{ fontSize: 9.5 }}>{selected.id}</span></span>}
              actions={
                <div className="row" style={{ gap: 5 }}>
                  <Link to={`/inspector?model=${selected.id}`} className="btn btn-sm">
                    <ScanSearch size={13} /> Inspect
                  </Link>
                  <a className="btn btn-sm" href={api.modelDownloadUrl(selected.id)}>
                    <Download size={13} />
                  </a>
                </div>
              }
            >
              <div className="stack">
                <div className="grid grid-2" style={{ gap: 8 }}>
                  <div className="row-between">
                    <span className="field-hint">Parameters</span>
                    <span className="mono" style={{ fontSize: 11 }}>
                      {int(overview.data?.overview?.parameter_count ?? parameterCount(selected.architecture))}
                    </span>
                  </div>
                  <div className="row-between">
                    <span className="field-hint">Format</span>
                    <span className="mono" style={{ fontSize: 10 }}>{selected.format}</span>
                  </div>
                  <div className="row-between">
                    <span className="field-hint">Size</span>
                    <span className="mono" style={{ fontSize: 11 }}>{bytes(selected.size_bytes)}</span>
                  </div>
                  <div className="row-between">
                    <span className="field-hint">Created</span>
                    <span className="mono" style={{ fontSize: 10 }}>{selected.created_at?.slice(0, 10)}</span>
                  </div>
                  <div className="row-between">
                    <span className="field-hint">Test accuracy</span>
                    <span className="mono cyan" style={{ fontSize: 11 }}>
                      {pct(selected.metadata?.summary?.test_accuracy)}
                    </span>
                  </div>
                  <div className="row-between">
                    <span className="field-hint">Source</span>
                    <span className="mono" style={{ fontSize: 10 }}>
                      {selected.source_experiment_id ?? "imported"}
                    </span>
                  </div>
                </div>
                <div className="hr" />
                <KeyValue
                  items={[
                    [
                      "Architecture",
                      selected.implementation === "network3"
                        ? selected.architecture.layers.map((layer) => titleCase(layer.type)).join(" → ")
                        : selected.architecture.sizes.join(" → "),
                    ],
                    ["Activation", selected.architecture.activation],
                    ["Cost", selected.architecture.cost],
                    ["Seed", String(selected.metadata?.seed ?? "—")],
                    ["Training epochs", String(selected.metadata?.training?.epochs ?? "—")],
                  ]}
                />
                <div className="row wrap" style={{ gap: 6 }}>
                  <Link to={`/inspector?model=${selected.id}`} className="btn btn-sm">
                    Weights & gradients <ArrowRight size={12} />
                  </Link>
                  {selected.implementation === "network3" && (
                    <Link to={`/cnn-explorer?model=${selected.id}`} className="btn btn-sm">
                      CNN Explorer <ArrowRight size={12} />
                    </Link>
                  )}
                  <button className="btn btn-sm btn-danger" onClick={() => void deleteModel(selected)}>
                    <Trash2 size={13} /> Delete
                  </button>
                </div>
                {selected.metadata?.metrics && (
                  <Notice tone="info">
                    This model has {selected.metadata.metrics.length} recorded epoch metric rows
                    in its metadata.
                  </Notice>
                )}
              </div>
            </Card>
          ) : (
            <Card>
              <EmptyState icon={<Boxes size={20} />} title="Select a model">
                Choose an artifact to see its metadata, download link and inspection shortcuts.
              </EmptyState>
            </Card>
          )}

          {compareError && <ErrorState message={compareError} />}
          {compareResult && (
            <Card title="Model comparison" subtitle="Layer-level parameter deltas.">
              <div className="stack-sm">
                <div className="row wrap" style={{ gap: 5 }}>
                  {(compareResult.models ?? []).map((model: Model, index: number) => (
                    <span key={model.id} className={cn("badge", index === 0 ? "badge-cyan" : "badge-blue")}>
                      {index === 0 ? "baseline · " : ""}{model.name}
                    </span>
                  ))}
                </div>
                <div className="table-wrap">
                  <table className="table" style={{ minWidth: 0 }}>
                    <thead>
                      <tr>
                        <th>Layer</th>
                        <th>Base mean</th>
                        <th>Base norm</th>
                        {(compareResult.models ?? []).slice(1).map((model: Model) => (
                          <th key={model.id}>{model.name} Δ</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {(compareResult.comparisons ?? []).map((row: any) => (
                        <tr key={row.layer}>
                          <td className="strong">Layer {row.layer + 1}</td>
                          <td className="mono">{num(row.baseline?.weight_stats?.mean)}</td>
                          <td className="mono">{num(row.baseline?.weight_stats?.norm)}</td>
                          {row.variants?.map((variant: any, index: number) => (
                            <td key={index} className="mono">
                              {variant.missing
                                ? "missing"
                                : `${num(variant.weight_mean_delta)} / ${num(variant.weight_norm_delta)}`}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </Card>
          )}

          <Card title="Artifact formats" subtitle="What can be imported.">
            <div className="stack-sm">
              <KeyValue
                items={[
                  ["network2.py", <span className="mono">network2.save() JSON</span>],
                  ["network.py", <span className="mono">Neural Lab JSON wrapper</span>],
                  ["network3.py", <span className="mono">Neural Lab CNN JSON</span>],
                ]}
              />
              <Notice tone="warning">
                Importing does not convert or rewrite parameters. The artifact must be loadable by
                the selected original module. Invalid architectures are rejected by the backend.
              </Notice>
            </div>
          </Card>
        </div>
      </div>

      {importOpen && (
        <Modal
          title="Import a Legacy artifact"
          onClose={() => setImportOpen(false)}
          footer={
            <>
              <button className="btn" onClick={() => setImportOpen(false)}>Cancel</button>
              <button className="btn btn-primary" onClick={submitImport} disabled={importing || !importJson}>
                {importing ? "Importing…" : "Import model"}
              </button>
            </>
          }
        >
          <div className="stack">
            <div className="grid grid-2">
              <label className="field">
                <span className="field-label">Model name</span>
                <input className="input" value={importName} onChange={(event) => setImportName(event.target.value)} />
              </label>
              <label className="field">
                <span className="field-label">Implementation</span>
                <select
                  className="select"
                  value={importImpl}
                  onChange={(event) => {
                    const next = event.target.value as Implementation;
                    setImportImpl(next);
                    setImportArch(defaultArchitecture(next));
                  }}
                >
                  <option value="network">network.py</option>
                  <option value="network2">network2.py</option>
                  <option value="network3">network3.py</option>
                </select>
              </label>
            </div>
            <label className="field">
              <span className="field-label">Artifact JSON</span>
              <input
                type="file"
                accept=".json,application/json"
                className="input"
                style={{ height: 34, paddingTop: 6 }}
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) void loadImportFile(file);
                }}
              />
              <textarea
                className="textarea"
                style={{ minHeight: 150 }}
                placeholder="Paste the original JSON artifact here, or choose a file above."
                value={importJson}
                onChange={(event) => setImportJson(event.target.value)}
              />
            </label>
            <div className="field">
              <span className="field-label">Architecture</span>
              <ArchitectureEditor value={importArch} onChange={setImportArch} showGraph={false} />
            </div>
            {importError && <Notice tone="danger">{importError}</Notice>}
            {importValidation && (
              <Notice tone={importValidation.valid ? "success" : "danger"}>
                {importValidation.valid
                  ? "Imported and validated."
                  : importValidation.errors.join("; ")}
              </Notice>
            )}
          </div>
        </Modal>
      )}
    </>
  );
}

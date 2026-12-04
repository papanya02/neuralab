import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Bookmark,
  CheckCircle2,
  Layers,
  Play,
  Save,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import type { ArchitectureConfig, SavedArchitecture, ValidationResult } from "../types";
import { api } from "../api/client";
import { useApi, useDebounced } from "../hooks";
import { defaultArchitecture, parameterCount } from "../lib/config";
import { int, relativeTime, titleCase } from "../lib/format";
import { ArchitectureEditor } from "../components/ArchitectureEditor";
import {
  Card,
  EmptyState,
  ErrorState,
  KeyValue,
  Loading,
  Notice,
  PageHero,
} from "../components/ui";

export function NetworkEditorPage() {
  const navigate = useNavigate();
  const presets = useApi(api.presets, []);
  const saved = useApi(api.savedArchitectures, []);
  const [name, setName] = useState("My architecture");
  const [architecture, setArchitecture] = useState<ArchitectureConfig>(() =>
    defaultArchitecture("network2"),
  );
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [saveError, setSaveError] = useState<string | null>(null);
  const debounced = useDebounced(architecture, 400);

  useEffect(() => {
    let active = true;
    setValidating(true);
    api
      .validate({
        name,
        architecture: debounced,
        dataset: { name: "mnist", train_limit: 1000, validation_limit: 500, test_limit: 500 },
        training: {
          epochs: 1,
          mini_batch_size: 10,
          eta: 0.5,
          lmbda: 0,
          monitor_training_cost: true,
          monitor_training_accuracy: true,
          monitor_evaluation_cost: true,
          monitor_evaluation_accuracy: true,
          checkpoint_every: 0,
        },
        seed: 42,
      })
      .then((result) => {
        if (!active) return;
        setValidation(result);
        setValidationError(null);
      })
      .catch((error) => {
        if (!active) return;
        setValidation(null);
        setValidationError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (active) setValidating(false);
      });
    return () => {
      active = false;
    };
  }, [debounced, name]);

  const resolvedRows = useMemo(() => validation?.resolved?.layers ?? [], [validation]);

  const save = async () => {
    setSaveState("saving");
    setSaveError(null);
    try {
      await api.saveArchitecture(name, architecture);
      setSaveState("saved");
      saved.reload();
      window.setTimeout(() => setSaveState("idle"), 2500);
    } catch (error) {
      setSaveState("error");
      setSaveError(error instanceof Error ? error.message : String(error));
    }
  };

  const loadSaved = (item: SavedArchitecture) => {
    setName(item.name);
    setArchitecture(JSON.parse(JSON.stringify(item.config)) as ArchitectureConfig);
  };

  const openInPlayground = () => {
    window.localStorage.setItem(
      "neuralab.architectureDraft",
      JSON.stringify({ name, architecture }),
    );
    navigate("/playground");
  };

  return (
    <>
      <PageHero
        eyebrow="Network editor"
        title={
          <>
            Design a <span className="gradient">Legacy-compatible</span> architecture
          </>
        }
        description="The editor computes dimensions and validates them against network.py, network2.py and network3.py. It does not execute neural-network code."
        actions={
          <>
            <button className="btn" onClick={save} disabled={!validation?.valid || saveState === "saving"}>
              {saveState === "saved" ? <CheckCircle2 size={14} /> : <Save size={14} />}
              {saveState === "saving" ? "Saving…" : saveState === "saved" ? "Saved" : "Save"}
            </button>
            <button className="btn btn-primary" onClick={openInPlayground}>
              <Play size={14} /> Open in Playground
            </button>
          </>
        }
      />

      {saveState === "error" && <ErrorState message={saveError ?? "Could not save."} />}

      <Card
        title="Presets"
        subtitle="Load a canonical architecture, then modify it."
        className="mb-4"
      >
        {presets.loading ? (
          <Loading />
        ) : presets.error ? (
          <ErrorState message={presets.error} onRetry={presets.reload} />
        ) : (
          <div className="grid grid-3">
            {presets.data?.presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="card pointer"
                style={{ padding: 13, textAlign: "left" }}
                onClick={() => {
                  setName(preset.name);
                  setArchitecture(JSON.parse(JSON.stringify(preset.architecture)) as ArchitectureConfig);
                }}
              >
                <div className="row-between">
                  <span className="card-title">{preset.name}</span>
                  <span className={`badge ${preset.implementation === "network3" ? "badge-violet" : "badge-blue"}`}>
                    {preset.implementation}
                  </span>
                </div>
                <div className="field-hint" style={{ marginTop: 7, lineHeight: 1.55 }}>
                  {preset.note}
                </div>
              </button>
            ))}
          </div>
        )}
      </Card>

      <div className="grid grid-editor">
        <Card
          title={
            <span className="row" style={{ gap: 7 }}>
              <Layers size={15} className="cyan" /> Architecture
            </span>
          }
          subtitle="Switch implementation, then edit the layers."
        >
          <div className="stack">
            <label className="field">
              <span className="field-label">Architecture name</span>
              <input
                className="input"
                value={name}
                maxLength={120}
                onChange={(event) => setName(event.target.value)}
              />
            </label>
            <ArchitectureEditor
              value={architecture}
              onChange={setArchitecture}
              validation={validation}
            />
          </div>
        </Card>

        <div className="stack">
          <Card
            title="Resolved architecture"
            subtitle="Dimensions produced by the backend validator."
          >
            {validationError ? (
              <ErrorState message={validationError} />
            ) : validating && !validation ? (
              <Loading label="Computing dimensions" />
            ) : validation ? (
              <div className="stack-sm">
                <div className="grid grid-2" style={{ gap: 8 }}>
                  <div className="card stat" style={{ padding: 12 }}>
                    <div className="stat-label">Parameters</div>
                    <div className="stat-value" style={{ fontSize: 20 }}>
                      {int(validation.resolved?.parameter_count)}
                    </div>
                  </div>
                  <div className="card stat" style={{ padding: 12 }}>
                    <div className="stat-label">Layers</div>
                    <div className="stat-value" style={{ fontSize: 20 }}>
                      {validation.resolved?.layers?.length ?? "—"}
                    </div>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="table" style={{ minWidth: 0 }}>
                    <thead>
                      <tr>
                        <th>Layer</th>
                        <th>Type</th>
                        <th>Shape</th>
                        <th>Params</th>
                      </tr>
                    </thead>
                    <tbody>
                      {resolvedRows.map((layer: any, index: number) => (
                        <tr key={index}>
                          <td className="strong">{layer.name ?? index}</td>
                          <td className="mono muted">{titleCase(layer.type)}</td>
                          <td className="mono" style={{ fontSize: 10.5 }}>
                            {layer.output_shape
                              ? layer.output_shape.join("×")
                              : layer.neurons !== undefined
                                ? `${layer.neurons}`
                                : "—"}
                          </td>
                          <td className="mono">{int(layer.parameters)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {validation.valid ? (
                  <Notice tone="success">Valid for the selected Legacy module.</Notice>
                ) : (
                  <Notice tone="danger">
                    <div className="stack-sm">
                      {validation.errors.map((error) => (
                        <span key={error}>{error}</span>
                      ))}
                    </div>
                  </Notice>
                )}
                {validation.warnings.length > 0 && (
                  <div className="stack-sm">
                    {validation.warnings.map((warning) => (
                      <Notice key={warning} tone="warning">
                        {warning}
                      </Notice>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <Notice tone="warning">No validation result.</Notice>
            )}
          </Card>

          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <Bookmark size={15} className="cyan" /> Saved architectures
              </span>
            }
            subtitle="Persisted in the local Neural Lab database."
            actions={
              <button className="btn btn-sm" onClick={saved.reload}>
                Refresh
              </button>
            }
          >
            {saved.loading ? (
              <Loading />
            ) : saved.error ? (
              <ErrorState message={saved.error} onRetry={saved.reload} />
            ) : (saved.data?.architectures.length ?? 0) === 0 ? (
              <EmptyState icon={<Bookmark size={19} />} title="Nothing saved yet">
                Save an architecture to reuse it across experiments.
              </EmptyState>
            ) : (
              <div className="stack-sm">
                {saved.data?.architectures.map((item) => (
                  <div
                    key={item.id}
                    className="row-between"
                    style={{
                      padding: "9px 10px",
                      border: "1px solid var(--border)",
                      borderRadius: 9,
                    }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 7 }}>
                        <span className="strong truncate" style={{ fontSize: 12 }}>{item.name}</span>
                        <span className="badge">{item.implementation}</span>
                      </div>
                      <div className="field-hint">
                        {int(parameterCount(item.config))} parameters · {relativeTime(item.updated_at)}
                      </div>
                    </div>
                    <div className="row" style={{ gap: 2 }}>
                      <button className="btn btn-sm" onClick={() => loadSaved(item)}>
                        Load
                      </button>
                      <button
                        className="btn btn-ghost btn-sm btn-icon"
                        aria-label="Delete saved architecture"
                        onClick={async () => {
                          await api.deleteArchitecture(item.id);
                          saved.reload();
                        }}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card title="Legacy constraints" subtitle="Things the editor cannot change.">
            <div className="stack-sm">
              <KeyValue
                items={[
                  ["Input", "784 values (28×28 MNIST image)"],
                  ["Output", "10 classes (digits 0–9)"],
                  ["Feedforward activation", "sigmoid (hard-coded in both modules)"],
                  ["CNN activation", "sigmoid / tanh / ReLU via network3"],
                  ["CNN final layer", "SoftmaxLayer required by network3.SGD"],
                ]}
              />
              <Notice tone="warning">
                <span className="row" style={{ gap: 6 }}>
                  <TriangleAlert size={14} /> Unsupported combinations are rejected rather than
                  emulated. The backend never rewrites the original algorithms.
                </span>
              </Notice>
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}

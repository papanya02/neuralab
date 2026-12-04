import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  CheckCircle2,
  Database,
  Gauge,
  Play,
  Save,
  Settings2,
  Sparkles,
  Timer,
  Wand2,
} from "lucide-react";
import type { ExperimentCreate, Preset, ValidationResult } from "../types";
import { api } from "../api/client";
import { useApi, useDebounced, useExperimentRunner } from "../hooks";
import {
  defaultDataset,
  defaultExperimentConfig,
  defaultTraining,
  estimateTrainingSeconds,
  subsetLabel,
} from "../lib/config";
import { duration, int } from "../lib/format";
import { ArchitectureEditor } from "../components/ArchitectureEditor";
import { TrainingDashboard } from "../components/TrainingDashboard";
import {
  Card,
  ErrorState,
  Loading,
  Notice,
  NumberField,
  PageHero,
  SelectField,
  Toggle,
} from "../components/ui";

function LimitField({
  label,
  value,
  onChange,
  hint,
}: {
  label: string;
  value: number | null;
  onChange: (value: number | null) => void;
  hint: string;
}) {
  return (
    <div className="field">
      <span className="field-label">
        {label}
        <label className="toggle" style={{ fontSize: 10 }}>
          <input
            type="checkbox"
            checked={value === null}
            onChange={(event) => onChange(event.target.checked ? null : 1000)}
          />
          Full
        </label>
      </span>
      <input
        className="input mono"
        type="number"
        min={1}
        max={50000}
        value={value ?? ""}
        placeholder="full split"
        disabled={value === null}
        onChange={(event) => onChange(Math.max(1, Number(event.target.value)))}
      />
      <span className="field-hint">{value === null ? "Uses the complete original split." : hint}</span>
    </div>
  );
}

export function PlaygroundPage() {
  const [searchParams] = useSearchParams();
  const presets = useApi(api.presets, []);
  const [config, setConfig] = useState<ExperimentCreate>(() => defaultExperimentConfig("network2"));
  const [selectedPreset, setSelectedPreset] = useState<string | null>(null);
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [saveError, setSaveError] = useState<string | null>(null);
  const appliedPreset = useRef<string | null>(null);
  const debounced = useDebounced(config, 450);
  const runner = useExperimentRunner();

  useEffect(() => {
    let active = true;
    setValidating(true);
    api
      .validate(debounced)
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
  }, [debounced]);

  const applyPreset = (preset: Preset) => {
    setSelectedPreset(preset.id);
    setConfig((previous) => ({
      ...previous,
      name: preset.name,
      architecture: JSON.parse(JSON.stringify(preset.architecture)),
      dataset:
        preset.implementation === "network3"
          ? { name: "mnist", train_limit: 200, validation_limit: 100, test_limit: 100 }
          : previous.dataset,
      training:
        preset.implementation === "network3"
          ? { ...defaultTraining(), epochs: 1, mini_batch_size: 10, eta: 0.5 }
          : previous.training,
    }));
  };

  useEffect(() => {
    const raw = window.localStorage.getItem("neuralab.architectureDraft");
    if (!raw) return;
    window.localStorage.removeItem("neuralab.architectureDraft");
    try {
      const draft = JSON.parse(raw) as { name?: string; architecture?: ExperimentCreate["architecture"] };
      if (!draft.architecture) return;
      appliedPreset.current = "__draft__";
      setConfig((previous) => ({
        ...previous,
        name: draft.name || previous.name,
        architecture: draft.architecture as ExperimentCreate["architecture"],
      }));
    } catch {
      // Ignore malformed drafts; the default configuration remains valid.
    }
  }, []);

  useEffect(() => {
    if (!presets.data || appliedPreset.current) return;
    const requested = searchParams.get("preset");
    if (!requested) return;
    const preset = presets.data.presets.find((item) => item.id === requested);
    if (preset) {
      appliedPreset.current = requested;
      applyPreset(preset);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presets.data, searchParams]);

  const updateArchitecture = (architecture: ExperimentCreate["architecture"]) =>
    setConfig((previous) => ({ ...previous, architecture }));

  const updateTraining = (patch: Partial<ExperimentCreate["training"]>) =>
    setConfig((previous) => ({ ...previous, training: { ...previous.training, ...patch } }));

  const updateDataset = (patch: Partial<ExperimentCreate["dataset"]>) =>
    setConfig((previous) => ({ ...previous, dataset: { ...previous.dataset, ...patch } }));

  const estimate = useMemo(() => estimateTrainingSeconds(config), [config]);
  const canStart = Boolean(validation?.valid) && !runner.starting;

  const start = async () => {
    const response = await runner.start(config);
    if (response) {
      window.setTimeout(() => {
        document.getElementById("live-run")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 80);
    }
  };

  const saveArchitecture = async () => {
    setSaveState("saving");
    setSaveError(null);
    try {
      await api.saveArchitecture(`${config.name} · architecture`, config.architecture);
      setSaveState("saved");
      window.setTimeout(() => setSaveState("idle"), 2500);
    } catch (error) {
      setSaveState("error");
      setSaveError(error instanceof Error ? error.message : String(error));
    }
  };

  return (
    <>
      <PageHero
        eyebrow="Experiment playground"
        title={
          <>
            Configure, validate and <span className="gradient">run</span>
          </>
        }
        description="Every run executes the original Python implementation. The playground only builds configuration and orchestrates the Legacy worker."
        actions={
          <>
            <button className="btn" onClick={saveArchitecture} disabled={saveState === "saving"}>
              {saveState === "saved" ? <CheckCircle2 size={14} /> : <Save size={14} />}
              {saveState === "saving" ? "Saving…" : saveState === "saved" ? "Saved" : "Save architecture"}
            </button>
            <button className="btn btn-primary" onClick={start} disabled={!canStart}>
              <Play size={14} /> {runner.starting ? "Starting…" : "Start training"}
            </button>
          </>
        }
      />

      {saveState === "error" && <ErrorState message={saveError ?? "Could not save the architecture."} />}
      {runner.error && !runner.experiment && <ErrorState message={runner.error} />}
      {runner.validationErrors.length > 0 && (
        <Notice tone="danger">
          <div className="stack-sm">
            {runner.validationErrors.map((error) => (
              <div key={error}>{error}</div>
            ))}
          </div>
        </Notice>
      )}

      <Card
        title="Presets"
        subtitle="Starting points that mirror the book's canonical architectures."
        className="mb-4"
      >
        {presets.loading ? (
          <Loading label="Loading presets" />
        ) : presets.error ? (
          <ErrorState message={presets.error} onRetry={presets.reload} />
        ) : (
          <div className="grid grid-3">
            {presets.data?.presets.map((preset) => (
              <button
                key={preset.id}
                className="card pointer"
                type="button"
                onClick={() => applyPreset(preset)}
                style={{
                  padding: 13,
                  textAlign: "left",
                  borderColor:
                    selectedPreset === preset.id ? "rgba(94,234,212,.4)" : "var(--border)",
                  background:
                    selectedPreset === preset.id
                      ? "linear-gradient(180deg, rgba(94,234,212,.08), rgba(96,165,250,.03))"
                      : undefined,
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
              <Wand2 size={15} className="cyan" /> Architecture
            </span>
          }
          subtitle="Switch implementations or edit the layer stack."
        >
          <div className="stack">
            <label className="field">
              <span className="field-label">Experiment name</span>
              <input
                className="input"
                value={config.name}
                maxLength={120}
                onChange={(event) =>
                  setConfig((previous) => ({ ...previous, name: event.target.value }))
                }
              />
            </label>
            <ArchitectureEditor value={config.architecture} onChange={updateArchitecture} />
          </div>
        </Card>

        <div className="stack">
          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <Gauge size={15} className="cyan" /> Validation
              </span>
            }
            subtitle="Checked against the capabilities of the selected original module."
          >
            {validationError ? (
              <ErrorState message={validationError} />
            ) : validating && !validation ? (
              <Loading label="Validating configuration" />
            ) : validation ? (
              <div className="stack-sm">
                <div className="row-between">
                  <span className="row" style={{ gap: 7 }}>
                    <span className={`status-dot ${validation.valid ? "live" : "error"}`} />
                    <span className="soft">{validation.valid ? "Valid" : "Needs attention"}</span>
                  </span>
                  <span className="badge">{validating ? "checking…" : "checked"}</span>
                </div>
                {validation.errors.map((error) => (
                  <Notice key={error} tone="danger">
                    {error}
                  </Notice>
                ))}
                {validation.warnings.map((warning) => (
                  <Notice key={warning} tone="warning">
                    {warning}
                  </Notice>
                ))}
                {validation.valid && validation.warnings.length === 0 && (
                  <Notice tone="success">Ready to execute.</Notice>
                )}
                <div className="hr" />
                <div className="row-between">
                  <span className="field-hint">Resolved parameters</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    {int(validation.resolved?.parameter_count)}
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Resolved layers</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    {validation.resolved?.layers?.length ?? "—"}
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Metric availability</span>
                  <span className="row wrap" style={{ gap: 4 }}>
                    {Object.entries(validation.resolved?.metrics_available ?? {})
                      .filter(([, value]) => typeof value === "boolean")
                      .map(([key, value]) => (
                        <span key={key} className={`badge ${value ? "badge-success" : ""}`}>
                          {value ? "✓" : "—"} {key.replace(/_/g, " ")}
                        </span>
                      ))}
                  </span>
                </div>
              </div>
            ) : (
              <Notice tone="warning">No validation result yet.</Notice>
            )}
          </Card>

          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <Database size={15} className="cyan" /> Dataset subset
              </span>
            }
            subtitle="The original mnist_loader is always the source."
          >
            <div className="stack">
              <div className="grid grid-3" style={{ gap: 9 }}>
                <LimitField
                  label="Training"
                  value={config.dataset.train_limit}
                  onChange={(train_limit) => updateDataset({ train_limit })}
                  hint="images"
                />
                <LimitField
                  label="Validation"
                  value={config.dataset.validation_limit}
                  onChange={(validation_limit) => updateDataset({ validation_limit })}
                  hint="images"
                />
                <LimitField
                  label="Test"
                  value={config.dataset.test_limit}
                  onChange={(test_limit) => updateDataset({ test_limit })}
                  hint="images"
                />
              </div>
              <div className="row wrap" style={{ gap: 6 }}>
                {[200, 500, 1000, 5000].map((count) => (
                  <button
                    key={count}
                    type="button"
                    className="btn btn-sm"
                    onClick={() =>
                      updateDataset({
                        train_limit: count,
                        validation_limit: Math.min(1000, count),
                        test_limit: Math.min(1000, count),
                      })
                    }
                  >
                    {count.toLocaleString()} train
                  </button>
                ))}
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => updateDataset(defaultDataset())}
                >
                  Default
                </button>
              </div>
              <Notice tone="info">
                Subsets are sliced after the original loader returns its standard
                50k/10k/10k split. The pure-Python Theano VM is slow on full MNIST; start small
                and verify the pipeline before scaling up.
              </Notice>
            </div>
          </Card>

          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <Settings2 size={15} className="cyan" /> Optimization
              </span>
            }
            subtitle="Passed directly to the original SGD loop."
          >
            <div className="stack">
              <div className="grid grid-2" style={{ gap: 9 }}>
                <NumberField
                  label="Epochs"
                  value={config.training.epochs}
                  min={1}
                  max={200}
                  onChange={(epochs) => updateTraining({ epochs })}
                />
                <NumberField
                  label="Mini-batch size"
                  value={config.training.mini_batch_size}
                  min={1}
                  max={1000}
                  onChange={(mini_batch_size) => updateTraining({ mini_batch_size })}
                />
                <NumberField
                  label="Learning rate η"
                  value={config.training.eta}
                  min={0.001}
                  max={10}
                  step={0.05}
                  onChange={(eta) => updateTraining({ eta })}
                />
                <NumberField
                  label="L2 λ"
                  value={config.training.lmbda}
                  min={0}
                  max={100}
                  step={0.1}
                  onChange={(lmbda) => updateTraining({ lmbda })}
                  hint="0 disables regularization"
                />
                <NumberField
                  label="Checkpoint every"
                  value={config.training.checkpoint_every}
                  min={0}
                  max={100}
                  onChange={(checkpoint_every) => updateTraining({ checkpoint_every })}
                  hint="0 = final model only"
                />
                <NumberField
                  label="Random seed"
                  value={config.seed}
                  min={0}
                  max={2 ** 31 - 1}
                  onChange={(seed) => setConfig((previous) => ({ ...previous, seed }))}
                />
              </div>

              <div className="grid grid-2" style={{ gap: 9 }}>
                <Toggle
                  label="Training cost"
                  checked={config.training.monitor_training_cost}
                  onChange={(monitor_training_cost) => updateTraining({ monitor_training_cost })}
                />
                <Toggle
                  label="Training accuracy"
                  checked={config.training.monitor_training_accuracy}
                  onChange={(monitor_training_accuracy) => updateTraining({ monitor_training_accuracy })}
                />
                <Toggle
                  label="Validation cost"
                  checked={config.training.monitor_evaluation_cost}
                  onChange={(monitor_evaluation_cost) => updateTraining({ monitor_evaluation_cost })}
                />
                <Toggle
                  label="Validation accuracy"
                  checked={config.training.monitor_evaluation_accuracy}
                  onChange={(monitor_evaluation_accuracy) =>
                    updateTraining({ monitor_evaluation_accuracy })
                  }
                />
              </div>

              {config.architecture.implementation === "network3" && (
                <Notice tone="warning">
                  network3.SGD reports validation and test accuracy only. Training cost and
                  training accuracy cannot be produced without changing the original code, so
                  they are not fabricated.
                </Notice>
              )}
            </div>
          </Card>

          <Card
            title={
              <span className="row" style={{ gap: 7 }}>
                <Timer size={15} className="cyan" /> Launch
              </span>
            }
          >
            <div className="stack">
              <div className="grid grid-2" style={{ gap: 8 }}>
                <div className="row-between">
                  <span className="field-hint">Training images</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    {subsetLabel(config.dataset.train_limit)}
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Estimated time</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    ≈ {duration(estimate)}
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Implementation</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    {config.architecture.implementation}.py
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Seed</span>
                  <span className="mono" style={{ fontSize: 11 }}>{config.seed}</span>
                </div>
              </div>
              <button className="btn btn-primary full" onClick={start} disabled={!canStart}>
                <Play size={14} /> {runner.starting ? "Starting worker…" : "Run original implementation"}
              </button>
              {!validation?.valid && (
                <span className="field-hint center">
                  Fix validation errors before starting a run.
                </span>
              )}
              <Notice tone="info">
                A separate Python 2.7 process imports the unmodified source from{" "}
                <span className="mono">src/</span>. Metrics are streamed from that process.
              </Notice>
            </div>
          </Card>
        </div>
      </div>

      {runner.experiment && (
        <div id="live-run" className="mt-4">
          <div className="row-between mb-3">
            <div>
              <div className="eyebrow">Live run</div>
              <div className="card-title" style={{ fontSize: 15 }}>
                Execution dashboard
              </div>
            </div>
            <button className="btn btn-sm" onClick={runner.reset}>
              <Sparkles size={13} /> Configure another run
            </button>
          </div>
          <TrainingDashboard
            experiment={runner.experiment}
            metrics={runner.metrics}
            events={runner.events}
            onCancel={runner.cancel}
            onNewRun={runner.reset}
          />
        </div>
      )}

      {!runner.experiment && (
        <Card className="mt-4" title="What happens when you run" subtitle="No simulated training.">
          <div className="pipeline">
            {[
              ["01", "Config", "Your architecture, subset and SGD settings are serialized."],
              ["02", "Validate", "Dimensions and Legacy constraints are checked."],
              ["03", "Worker", "Python 2.7 imports the original source and loads MNIST."],
              ["04", "Train", "The original SGD loop executes with your parameters."],
              ["05", "Stream", "Real epoch metrics arrive over SSE."],
              ["06", "Persist", "Metrics, artifact and model metadata are stored."],
            ].map(([step, title, copy]) => (
              <div className="pipeline-step" key={step}>
                <div className="pipeline-num">STEP {step}</div>
                <div className="pipeline-title">{title}</div>
                <div className="pipeline-copy">{copy}</div>
              </div>
            ))}
          </div>
        </Card>
      )}
    </>
  );
}

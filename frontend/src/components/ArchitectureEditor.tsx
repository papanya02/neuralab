import { useMemo } from "react";
import {
  ArrowDown,
  ArrowUp,
  Boxes,
  Layers,
  Plus,
  Trash2,
  Wand2,
} from "lucide-react";
import type {
  Activation,
  ArchitectureConfig,
  Implementation,
  LayerConfig,
  ValidationResult,
} from "../types";
import {
  CLASSES,
  INPUT_DIM,
  cloneArchitecture,
  defaultArchitecture,
  layerLabel,
  normalizeCnnLayers,
  parameterCount,
  resolveCnnLayers,
} from "../lib/config";
import { int } from "../lib/format";
import { cn } from "../lib/format";
import { NetworkGraph } from "./visuals";
import { Notice, NumberField, SelectField } from "./ui";

const ACTIVATIONS: Array<{ value: Activation; label: string }> = [
  { value: "sigmoid", label: "Sigmoid" },
  { value: "tanh", label: "Tanh" },
  { value: "relu", label: "ReLU" },
];

function ImplementationPicker({
  value,
  onChange,
}: {
  value: Implementation;
  onChange: (value: Implementation) => void;
}) {
  const options: Array<{ value: Implementation; label: string; detail: string }> = [
    { value: "network", label: "network.py", detail: "Chapter 1 · quadratic" },
    { value: "network2", label: "network2.py", detail: "Cross-entropy · L2" },
    { value: "network3", label: "network3.py", detail: "Theano CNN" },
  ];
  return (
    <div className="grid grid-3" style={{ gap: 8 }}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          className={cn("card", "pointer")}
          onClick={() => onChange(option.value)}
          style={{
            padding: "11px 12px",
            textAlign: "left",
            borderColor:
              value === option.value ? "rgba(94,234,212,.42)" : "var(--border)",
            background:
              value === option.value
                ? "linear-gradient(180deg, rgba(94,234,212,.08), rgba(96,165,250,.03))"
                : undefined,
          }}
        >
          <div className="row" style={{ gap: 7 }}>
            <span className={cn("status-dot", value === option.value && "live")} />
            <span className="mono" style={{ fontSize: 11, color: "var(--text)" }}>
              {option.label}
            </span>
          </div>
          <div className="field-hint" style={{ marginTop: 4 }}>
            {option.detail}
          </div>
        </button>
      ))}
    </div>
  );
}

function FeedforwardEditor({
  value,
  onChange,
}: {
  value: ArchitectureConfig;
  onChange: (next: ArchitectureConfig) => void;
}) {
  const hidden = value.sizes.slice(1, -1);
  const updateSizes = (sizes: number[]) =>
    onChange({ ...value, sizes: sizes.map((size) => Math.max(1, Math.round(size))) });

  const setHidden = (nextHidden: number[]) =>
    updateSizes([INPUT_DIM, ...nextHidden.map((size) => Math.max(1, Math.round(size))), CLASSES]);

  return (
    <div className="stack">
      <div className="row-between wrap">
        <div>
          <div className="field-label">Hidden layers</div>
          <div className="field-hint">
            Input is fixed to 784 (28×28) and output to 10 classes for MNIST.
          </div>
        </div>
        <button
          className="btn btn-sm"
          type="button"
          onClick={() => setHidden([...hidden, 30])}
          disabled={hidden.length >= 6}
        >
          <Plus size={13} /> Add hidden layer
        </button>
      </div>

      <div className="stack-sm">
        <div className="row-between" style={{ padding: "8px 10px", border: "1px solid var(--border)", borderRadius: 9 }}>
          <div className="row">
            <span className="badge">Input</span>
            <span className="mono muted" style={{ fontSize: 11 }}>784 neurons · 28×28 pixels</span>
          </div>
          <span className="badge badge-cyan">fixed</span>
        </div>
        {hidden.length === 0 && (
          <Notice tone="warning">
            A network with no hidden layer is a linear softmax/quadratic classifier. It is valid
            but will underfit MNIST badly.
          </Notice>
        )}
        {hidden.map((size, index) => (
          <div
            key={index}
            className="row"
            style={{
              padding: "9px 10px",
              border: "1px solid var(--border)",
              borderRadius: 9,
              background: "rgba(255,255,255,.012)",
            }}
          >
            <span className="badge badge-blue">Hidden {index + 1}</span>
            <input
              className="input mono"
              type="number"
              min={1}
              max={4096}
              value={size}
              style={{ width: 120 }}
              onChange={(event) => {
                const next = [...hidden];
                next[index] = Number(event.target.value);
                setHidden(next);
              }}
            />
            <span className="field-hint">neurons</span>
            <button
              className="btn btn-ghost btn-sm btn-icon"
              style={{ marginLeft: "auto" }}
              type="button"
              aria-label="Remove hidden layer"
              onClick={() => setHidden(hidden.filter((_, i) => i !== index))}
            >
              <Trash2 size={13} />
            </button>
          </div>
        ))}
        <div className="row-between" style={{ padding: "8px 10px", border: "1px solid var(--border)", borderRadius: 9 }}>
          <div className="row">
            <span className="badge badge-violet">Output</span>
            <span className="mono muted" style={{ fontSize: 11 }}>10 neurons · digit classes 0–9</span>
          </div>
          <span className="badge badge-cyan">fixed</span>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="field">
          <span className="field-label">Activation</span>
          <div className="input mono" style={{ display: "flex", alignItems: "center", color: "var(--muted)" }}>
            sigmoid
          </div>
          <span className="field-hint">
            Both original feedforward implementations hard-code the sigmoid function.
          </span>
        </div>
        {value.implementation === "network2" ? (
          <SelectField
            label="Cost function"
            value={value.cost}
            onChange={(cost) => onChange({ ...value, cost })}
            options={[
              { value: "cross_entropy", label: "Cross-entropy (recommended)" },
              { value: "quadratic", label: "Quadratic" },
            ]}
            hint="Passed to the original network2.Network constructor."
          />
        ) : (
          <div className="field">
            <span className="field-label">Cost function</span>
            <div className="input mono" style={{ display: "flex", alignItems: "center", color: "var(--muted)" }}>
              quadratic
            </div>
            <span className="field-hint">network.py has a single implicit quadratic cost.</span>
          </div>
        )}
      </div>

      {value.implementation === "network2" ? (
        <SelectField
          label="Weight initialization"
          value={value.initialization}
          onChange={(initialization) => onChange({ ...value, initialization })}
          options={[
            { value: "default", label: "Default · 1/√n_in" },
            { value: "large", label: "Large · Chapter 1 Gaussian" },
          ]}
          hint="The large initializer is the original Chapter 1 scheme and usually trains worse."
        />
      ) : (
        <div className="notice info">
          <Boxes size={14} />
          <span>
            network.py uses one fixed Gaussian initializer. Its parameters are not configurable
            without modifying the original source.
          </span>
        </div>
      )}

      <div className="row-between wrap">
        <span className="field-hint">
          Weight matrices:{" "}
          <span className="mono">
            {value.sizes
              .slice(0, -1)
              .map((size, index) => `${size}×${value.sizes[index + 1]}`)
              .join(" · ")}
          </span>
        </span>
        <span className="badge badge-cyan">{int(parameterCount(value))} parameters</span>
      </div>
    </div>
  );
}

function LayerCard({
  layer,
  index,
  total,
  resolvedShape,
  onChange,
  onRemove,
  onMove,
}: {
  layer: LayerConfig;
  index: number;
  total: number;
  resolvedShape: ReturnType<typeof resolveCnnLayers>[number];
  onChange: (next: LayerConfig) => void;
  onRemove: () => void;
  onMove: (direction: -1 | 1) => void;
}) {
  const shape = resolvedShape;
  const isConv = layer.type === "conv";
  const isSoftmax = layer.type === "softmax";
  return (
    <div
      className="card"
      style={{
        padding: 12,
        borderColor: isSoftmax
          ? "rgba(167,139,250,.25)"
          : isConv
            ? "rgba(94,234,212,.18)"
            : "rgba(96,165,250,.18)",
      }}
    >
      <div className="row-between wrap" style={{ marginBottom: 10 }}>
        <div className="row" style={{ gap: 8 }}>
          <span className="mono muted" style={{ fontSize: 10 }}>#{index + 1}</span>
          <span className={cn("badge", isConv ? "badge-cyan" : isSoftmax ? "badge-violet" : "badge-blue")}>
            {isConv ? "Conv + Pool" : isSoftmax ? "Softmax" : "Fully connected"}
          </span>
          <span className="field-hint">{layerLabel(layer, index)}</span>
        </div>
        <div className="row" style={{ gap: 2 }}>
          <button
            className="btn btn-ghost btn-sm btn-icon"
            type="button"
            aria-label="Move layer up"
            disabled={index === 0}
            onClick={() => onMove(-1)}
          >
            <ArrowUp size={13} />
          </button>
          <button
            className="btn btn-ghost btn-sm btn-icon"
            type="button"
            aria-label="Move layer down"
            disabled={index === total - 1}
            onClick={() => onMove(1)}
          >
            <ArrowDown size={13} />
          </button>
          <button
            className="btn btn-ghost btn-sm btn-icon"
            type="button"
            aria-label="Remove layer"
            onClick={onRemove}
            disabled={total <= 1}
          >
            <Trash2 size={13} />
          </button>
        </div>
      </div>

      <div className="grid grid-3" style={{ gap: 10 }}>
        {isConv ? (
          <>
            <NumberField
              label="Filters"
              value={layer.filters ?? 1}
              min={1}
              max={128}
              onChange={(filters) => onChange({ ...layer, filters })}
              hint="Output channels"
            />
            <NumberField
              label="Filter size"
              value={layer.filter_size ?? 5}
              min={1}
              max={12}
              onChange={(filter_size) => onChange({ ...layer, filter_size })}
              hint="Square kernel"
            />
            <NumberField
              label="Pool size"
              value={layer.pool_size ?? 2}
              min={1}
              max={6}
              onChange={(pool_size) => onChange({ ...layer, pool_size })}
              hint="Max-pool window"
            />
            <NumberField
              label="Input channels"
              value={shape.inputShape.channels}
              onChange={() => undefined}
              disabled
              hint="Derived from the previous layer"
            />
            <SelectField
              label="Activation"
              value={layer.activation}
              onChange={(activation) => onChange({ ...layer, activation })}
              options={ACTIVATIONS}
              hint="Original network3 activation_fn"
            />
            <NumberField
              label="Dropout"
              value={layer.p_dropout}
              min={0}
              max={0}
              step={0.05}
              onChange={() => undefined}
              disabled
              hint="Ignored: ConvPoolLayer has no dropout"
            />
          </>
        ) : (
          <>
            <NumberField
              label="Inputs"
              value={shape.flattened}
              onChange={() => undefined}
              disabled
              hint="Derived from the previous output"
            />
            <NumberField
              label="Outputs"
              value={isSoftmax ? CLASSES : layer.n_out ?? 10}
              min={1}
              max={2048}
              onChange={(n_out) => onChange({ ...layer, n_out })}
              disabled={isSoftmax}
              hint={isSoftmax ? "MNIST has 10 classes" : "Hidden units"}
            />
            {isSoftmax ? (
              <div className="field">
                <span className="field-label">Activation</span>
                <div className="input mono" style={{ display: "flex", alignItems: "center", color: "var(--muted)" }}>
                  softmax
                </div>
                <span className="field-hint">Fixed by SoftmaxLayer</span>
              </div>
            ) : (
              <SelectField
                label="Activation"
                value={layer.activation}
                onChange={(activation) => onChange({ ...layer, activation })}
                options={ACTIVATIONS}
                hint="Original network3 activation_fn"
              />
            )}
            <NumberField
              label="Dropout"
              value={layer.p_dropout}
              min={0}
              max={0.9}
              step={0.05}
              onChange={(p_dropout) => onChange({ ...layer, p_dropout })}
              hint="Applied by the original layer"
            />
          </>
        )}
      </div>

      <div className="row-between wrap" style={{ marginTop: 10, gap: 8 }}>
        <span className="field-hint mono">
          {shape.inputShape.channels}×{shape.inputShape.height}×{shape.inputShape.width}
          {" → "}
          {shape.outputShape.channels}×{shape.outputShape.height}×{shape.outputShape.width}
        </span>
        <span className="badge">{int(shape.parameters)} params</span>
      </div>
    </div>
  );
}

function CnnEditor({
  value,
  onChange,
}: {
  value: ArchitectureConfig;
  onChange: (next: ArchitectureConfig) => void;
}) {
  const resolved = useMemo(() => resolveCnnLayers(value.layers), [value.layers]);
  // Keep the persisted layer dimensions in sync with the editable stack so the
  // configuration submitted to the backend is already internally consistent.
  const setLayers = (layers: LayerConfig[]) =>
    onChange({ ...value, layers: normalizeCnnLayers(layers) });

  const updateLayer = (index: number, next: LayerConfig) => {
    const layers = value.layers.map((layer, i) => (i === index ? next : layer));
    setLayers(layers);
  };

  const addConv = () => {
    const layer: LayerConfig = {
      type: "conv",
      filters: 8,
      in_channels: 1,
      filter_size: 5,
      pool_size: 2,
      activation: value.activation,
      p_dropout: 0,
    };
    const insertAt = value.layers.findIndex((item) => item.type !== "conv");
    const layers = [...value.layers];
    layers.splice(insertAt === -1 ? layers.length : insertAt, 0, layer);
    setLayers(layers);
  };

  const addFc = () => {
    const layer: LayerConfig = {
      type: "fc",
      n_in: 0,
      n_out: 100,
      activation: value.activation,
      p_dropout: 0,
    };
    const insertAt = value.layers.findIndex((item) => item.type === "softmax");
    const layers = [...value.layers];
    layers.splice(insertAt === -1 ? layers.length : insertAt, 0, layer);
    setLayers(layers);
  };

  const addSoftmax = () => {
    setLayers([
      ...value.layers,
      { type: "softmax", n_in: 0, n_out: CLASSES, activation: "sigmoid", p_dropout: 0 },
    ]);
  };

  const hasSoftmax = value.layers.some((layer) => layer.type === "softmax");

  return (
    <div className="stack">
      <div className="row-between wrap">
        <div>
          <div className="field-label">Layer stack</div>
          <div className="field-hint">
            Dimensions are computed from the original network3 layer contracts.
          </div>
        </div>
        <div className="row wrap" style={{ gap: 6 }}>
          <button className="btn btn-sm" type="button" onClick={addConv}>
            <Plus size={13} /> Conv + pool
          </button>
          <button className="btn btn-sm" type="button" onClick={addFc}>
            <Plus size={13} /> Fully connected
          </button>
          <button className="btn btn-sm" type="button" onClick={addSoftmax} disabled={hasSoftmax}>
            <Plus size={13} /> Softmax
          </button>
        </div>
      </div>

      {value.layers.length === 0 && (
        <Notice tone="warning">
          Add at least one layer. The original network3.SGD requires a final SoftmaxLayer.
        </Notice>
      )}

      {value.layers.map((layer, index) => (
        <LayerCard
          key={index}
          layer={layer}
          index={index}
          total={value.layers.length}
          resolvedShape={resolved[index]}
          onChange={(next) => updateLayer(index, next)}
          onRemove={() => setLayers(value.layers.filter((_, i) => i !== index))}
          onMove={(direction) => {
            const target = index + direction;
            if (target < 0 || target >= value.layers.length) return;
            const layers = [...value.layers];
            [layers[index], layers[target]] = [layers[target], layers[index]];
            setLayers(layers);
          }}
        />
      ))}

      {value.layers.some((layer) => layer.type === "conv") && (
        <SelectField
          label="Default activation for new layers"
          value={value.activation}
          onChange={(activation) => onChange({ ...value, activation })}
          options={ACTIVATIONS}
          hint="The original network3 exposes sigmoid, tanh and ReLU."
        />
      )}

      <div className="row-between wrap">
        <span className="field-hint">
          Theano graph: <span className="mono">ConvPoolLayer → FullyConnectedLayer → SoftmaxLayer</span>
        </span>
        <span className="badge badge-violet">{int(parameterCount(value))} parameters</span>
      </div>
    </div>
  );
}

export function ArchitectureEditor({
  value,
  onChange,
  validation,
  showGraph = true,
}: {
  value: ArchitectureConfig;
  onChange: (next: ArchitectureConfig) => void;
  validation?: ValidationResult | null;
  showGraph?: boolean;
}) {
  const changeImplementation = (implementation: Implementation) => {
    if (implementation === value.implementation) return;
    const next = defaultArchitecture(implementation);
    onChange(cloneArchitecture(next));
  };

  return (
    <div className="stack">
      <ImplementationPicker value={value.implementation} onChange={changeImplementation} />

      <div className="hr" />

      {value.implementation === "network3" ? (
        <CnnEditor value={value} onChange={onChange} />
      ) : (
        <FeedforwardEditor value={value} onChange={onChange} />
      )}

      {showGraph && (
        <>
          <div className="hr" />
          <div>
            <div className="row-between" style={{ marginBottom: 8 }}>
              <div className="field-label">
                <Layers size={13} /> Architecture preview
              </div>
              {validation?.resolved && (
                <span className="badge badge-cyan">
                  {int(validation.resolved.parameter_count)} params
                </span>
              )}
            </div>
            <div className="network-canvas">
              <NetworkGraph
                sizes={value.implementation === "network3" ? undefined : value.sizes}
                resolved={validation?.resolved}
              />
            </div>
          </div>
        </>
      )}

      {validation && (
        <div className="stack-sm">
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
            <Notice tone="success">
              <span className="row" style={{ gap: 6 }}>
                <Wand2 size={14} /> Configuration is valid for the selected Legacy implementation.
              </span>
            </Notice>
          )}
        </div>
      )}
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Boxes,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Grid3X3,
  Image as ImageIcon,
  Layers,
  Microscope,
  Play,
  ScanSearch,
  Sparkles,
  Target,
} from "lucide-react";
import type { Inspection, Model } from "../types";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { cn, int, num, pct } from "../lib/format";
import { DigitImage, Heatmap, SoftmaxBars } from "../components/visuals";
import {
  Card,
  EmptyState,
  ErrorState,
  KeyValue,
  Loading,
  MetricCard,
  Notice,
  PageHero,
  StatusBadge,
  Tabs,
} from "../components/ui";

function ChannelGrid({
  channels,
  label,
  maxTiles = 12,
  mode = "diverging",
  height = 74,
}: {
  channels: number[][][] | undefined;
  label: string;
  maxTiles?: number;
  mode?: "diverging" | "sequential";
  height?: number;
}) {
  if (!channels || !channels.length) {
    return <div className="field-hint">No {label.toLowerCase()} tensors.</div>;
  }
  return (
    <div className="stack-sm">
      <div className="row-between">
        <span className="field-label">{label}</span>
        <span className="badge">
          {channels.length} × {channels[0].length}×{channels[0][0]?.length ?? 0}
        </span>
      </div>
      <div className="heatmap-grid">
        {channels.slice(0, maxTiles).map((channel, index) => (
          <div className="heat-tile" key={index}>
            <Heatmap matrix={channel} mode={mode} height={height} />
            <div className="heat-tile-label">
              <span>channel {index}</span>
              <span>
                {channel.length}×{channel[0]?.length ?? 0}
              </span>
            </div>
          </div>
        ))}
      </div>
      {channels.length > maxTiles && (
        <div className="field-hint">Showing {maxTiles} of {channels.length} channels.</div>
      )}
    </div>
  );
}

function LayerSection({
  layer,
  index,
  predicted,
  actual,
}: {
  layer: any;
  index: number;
  predicted: number;
  actual: number;
}) {
  if (layer.type === "conv") {
    const filters = layer.filters as number[][][][];
    const conv = layer.conv_output as number[][][];
    const pool = layer.pool_output as number[][][];
    const activation = layer.activation as number[][][];
    return (
      <Card
        title={
          <span className="row" style={{ gap: 7 }}>
            <Layers size={15} className="cyan" /> Conv + Pool layer {index + 1}
          </span>
        }
        subtitle={`${layer.config?.filters} filters · ${layer.config?.filter_size}×${layer.config?.filter_size} · pool ${layer.config?.pool_size}×${layer.config?.pool_size} · ${layer.config?.activation}`}
      >
        <div className="stack">
          <div className="grid grid-3" style={{ gap: 9 }}>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Conv output</div>
              <div className="stat-value" style={{ fontSize: 17 }}>
                {(layer.conv_shape ?? []).join(" × ")}
              </div>
            </div>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Pool output</div>
              <div className="stat-value" style={{ fontSize: 17 }}>
                {(layer.pool_shape ?? []).join(" × ")}
              </div>
            </div>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Filter stats</div>
              <div className="stat-value" style={{ fontSize: 17 }}>
                σ {num(layer.filter_stats?.std)}
              </div>
              <div className="stat-hint">
                min {num(layer.filter_stats?.min)} · max {num(layer.filter_stats?.max)}
              </div>
            </div>
          </div>

          <div>
            <div className="row-between mb-2">
              <span className="field-label">Learned filters</span>
              <span className="badge">original ConvPoolLayer.w</span>
            </div>
            <div className="heatmap-grid">
              {filters?.map((filter, filterIndex) => {
                const matrix = filter.flatMap((channel) => channel);
                return (
                  <div className="heat-tile" key={filterIndex}>
                    <Heatmap matrix={matrix} mode="diverging" height={66} />
                    <div className="heat-tile-label">
                      <span>filter {filterIndex}</span>
                      <span>{filter.length}ch</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <ChannelGrid channels={conv} label="Convolution output (before pooling)" />
          <ChannelGrid channels={pool} label="Max-pooled output" />
          <ChannelGrid channels={activation} label="Activation output (fed to the next layer)" mode="sequential" />
        </div>
      </Card>
    );
  }

  if (layer.type === "fc") {
    return (
      <Card
        title={
          <span className="row" style={{ gap: 7 }}>
            <Cpu size={15} className="cyan" /> Fully connected layer {index + 1}
          </span>
        }
        subtitle={`${layer.n_in} → ${layer.n_out} · ${layer.config?.activation} · dropout ${layer.config?.p_dropout ?? 0}`}
      >
        <div className="grid grid-2">
          <div className="stack">
            <div className="row-between">
              <span className="field-label">Pre-activation z</span>
              <span className="badge">{(layer.pre_activation ?? []).length} values</span>
            </div>
            <SoftmaxBars values={layer.pre_activation} mode="score" />
          </div>
          <div className="stack">
            <div className="row-between">
              <span className="field-label">Activation output</span>
              <span className="badge">{(layer.activation ?? []).length} values</span>
            </div>
            <SoftmaxBars values={layer.activation} mode="score" />
          </div>
        </div>
        <div className="row wrap mt-3" style={{ gap: 6 }}>
          <span className="badge">weight shape {layer.weights?.length ?? layer.n_in}×{layer.weights?.[0]?.length ?? layer.n_out}</span>
          <span className="badge">bias mean {num(layer.bias_stats?.mean)}</span>
          <span className="badge">bias σ {num(layer.bias_stats?.std)}</span>
        </div>
      </Card>
    );
  }

  return (
    <Card
      title={
        <span className="row" style={{ gap: 7 }}>
          <Target size={15} className="violet" /> Softmax output
        </span>
      }
      subtitle="Final class probabilities produced by the original SoftmaxLayer."
    >
      <div className="grid grid-2">
        <div className="stack">
          <div className="row-between">
            <span className="field-label">Probabilities</span>
            <span className={cn("badge", predicted === actual ? "badge-success" : "badge-warning")}>
              {predicted === actual ? "correct" : "incorrect"}
            </span>
          </div>
          <SoftmaxBars
            values={layer.probabilities}
            predicted={predicted}
            actual={actual}
            mode="probability"
          />
        </div>
        <div className="stack">
          <div className="row-between">
            <span className="field-label">Scores (pre-softmax)</span>
            <span className="badge">{(layer.scores ?? []).length} logits</span>
          </div>
          <SoftmaxBars values={layer.scores} mode="score" />
        </div>
      </div>
    </Card>
  );
}

function ModelPicker({
  models,
  value,
  onChange,
}: {
  models: Model[];
  value: string | null;
  onChange: (id: string) => void;
}) {
  return (
    <div className="row wrap" style={{ gap: 6 }}>
      {models.map((model) => (
        <button
          key={model.id}
          className={cn("btn", "btn-sm", value === model.id && "btn-primary")}
          onClick={() => onChange(model.id)}
        >
          {model.name}
        </button>
      ))}
    </div>
  );
}

export function CnnExplorerPage() {
  const models = useApi(api.cnnModels, []);
  const [searchParams, setSearchParams] = useSearchParams();
  const [split, setSplit] = useState<"training" | "validation" | "test">("test");
  const [index, setIndex] = useState(0);
  const modelId = searchParams.get("model");

  useEffect(() => {
    if (modelId || !models.data?.models.length) return;
    const next = new URLSearchParams(searchParams);
    next.set("model", models.data.models[0].id);
    setSearchParams(next, { replace: true });
  }, [models.data, modelId, searchParams, setSearchParams]);

  const inspection = useApi<{ model: Model; inspection: Inspection } | null>(
    () =>
      modelId
        ? api.inspectModel(modelId, {
            split,
            index,
            includeValues: true,
            includeGradients: true,
            includeActivations: true,
          })
        : Promise.resolve(null),
    [modelId, split, index],
  );

  const model = inspection.data?.model ?? models.data?.models.find((item) => item.id === modelId) ?? null;
  const data = inspection.data?.inspection;
  const layers = data?.layers ?? [];
  const convLayers = layers.filter((layer: any) => layer.type === "conv");
  const architecture = model?.metadata?.architecture?.layers ?? model?.architecture?.layers ?? [];

  const selectModel = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("model", id);
    setSearchParams(next);
    setIndex(0);
  };

  const summary = useMemo(() => {
    if (!data) return null;
    const lastConv = [...layers].reverse().find((layer: any) => layer.type === "conv");
    return {
      predicted: data.prediction?.predicted,
      actual: data.prediction?.actual,
      correct: data.prediction?.correct,
      convShapes: convLayers.map((layer: any) => layer.pool_shape?.join("×")).join(" → "),
      lastConvShape: lastConv?.pool_shape?.join("×") ?? "—",
    };
  }, [data, convLayers, layers]);

  return (
    <>
      <PageHero
        eyebrow="CNN Explorer"
        title={
          <>
            Follow an image through the <span className="gradient">Theano graph</span>
          </>
        }
        description="Convolution, pooling, fully-connected and softmax tensors are extracted from the original network3 graph after loading a trained artifact. No layer is reimplemented in the browser."
        actions={
          <Link to="/playground?preset=cnn-basic" className="btn btn-primary">
            <Play size={14} /> Train a CNN
          </Link>
        }
      />

      {models.error && <ErrorState message={models.error} onRetry={models.reload} />}
      {models.loading ? (
        <Loading label="Loading CNN models" />
      ) : (models.data?.models.length ?? 0) === 0 ? (
        <Card>
          <EmptyState
            icon={<Layers size={22} />}
            title="No CNN model yet"
            action={
              <Link to="/playground?preset=cnn-basic" className="btn btn-primary btn-sm">
                Launch the CNN starter
              </Link>
            }
          >
            Train a small network3 model first. The explorer needs a real artifact containing
            Theano parameters; it will not invent feature maps.
          </EmptyState>
        </Card>
      ) : (
        <div className="stack">
          <Card
            title="Model"
            subtitle="Only network3 artifacts are listed."
            actions={<ModelPicker models={models.data!.models} value={modelId} onChange={selectModel} />}
          >
            {model ? (
              <div className="grid grid-4" style={{ gap: 10 }}>
                <div className="row-between">
                  <span className="field-hint">Implementation</span>
                  <StatusBadge status={model.implementation} />
                </div>
                <div className="row-between">
                  <span className="field-hint">Layers</span>
                  <span className="mono" style={{ fontSize: 11 }}>{architecture.length}</span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Created</span>
                  <span className="mono" style={{ fontSize: 10 }}>{model.created_at?.slice(0, 19).replace("T", " ")}</span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Format</span>
                  <span className="mono" style={{ fontSize: 10 }}>{model.format}</span>
                </div>
              </div>
            ) : null}
          </Card>

          <Card
            title="Sample"
            subtitle="Choose a split and an index from the original MNIST arrays."
            actions={
              <Tabs
                value={split}
                onChange={(value) => {
                  setSplit(value);
                  setIndex(0);
                }}
                tabs={[
                  { value: "training", label: "Training" },
                  { value: "validation", label: "Validation" },
                  { value: "test", label: "Test" },
                ]}
              />
            }
          >
            <div className="row wrap" style={{ gap: 8 }}>
              <button className="btn btn-sm" disabled={index === 0} onClick={() => setIndex(Math.max(0, index - 1))}>
                <ChevronLeft size={13} /> Previous
              </button>
              <div className="row" style={{ gap: 5 }}>
                <span className="field-hint">Index</span>
                <input
                  className="input mono"
                  type="number"
                  min={0}
                  value={index}
                  style={{ width: 100, height: 28 }}
                  onChange={(event) => setIndex(Math.max(0, Number(event.target.value)))}
                />
              </div>
              <button className="btn btn-sm" onClick={() => setIndex(index + 1)}>
                Next <ChevronRight size={13} />
              </button>
              <span className="field-hint">
                {summary
                  ? `actual ${summary.actual} · predicted ${summary.predicted}`
                  : "Run inference to load the sample."}
              </span>
            </div>
          </Card>

          {inspection.error ? (
            <ErrorState message={inspection.error} onRetry={inspection.reload} />
          ) : inspection.loading ? (
            <Loading label="Executing the original Theano graph" />
          ) : data && summary ? (
            <>
              <div className="grid grid-4">
                <MetricCard
                  label="Prediction"
                  value={summary.predicted ?? "—"}
                  hint={summary.correct ? "Matches the MNIST label" : `Actual label ${summary.actual}`}
                  icon={<Target size={13} />}
                  accent={summary.correct ? "var(--cyan)" : "var(--amber)"}
                />
                <MetricCard
                  label="Conv stack"
                  value={`${convLayers.length} layers`}
                  hint={summary.convShapes || "No convolution"}
                  icon={<Layers size={13} />}
                  accent="var(--blue)"
                />
                <MetricCard
                  label="Last pooled map"
                  value={summary.lastConvShape}
                  hint="Channels × height × width"
                  icon={<Grid3X3 size={13} />}
                  accent="var(--violet)"
                />
                <MetricCard
                  label="Input"
                  value="1×28×28"
                  hint="MNIST image as a Theano tensor"
                  icon={<ImageIcon size={13} />}
                  accent="var(--amber)"
                />
              </div>

              <Card
                title="Input & prediction"
                subtitle="The same image and the original network's output."
              >
                <div className="grid grid-2">
                  <div className="row" style={{ gap: 16, alignItems: "flex-start" }}>
                    <div style={{ width: 150 }}>
                      <DigitImage image={data.sample.image} size={150} />
                      <div className="row-between mt-2">
                        <span className="badge badge-cyan">label {data.sample.label}</span>
                        <span className="mono muted" style={{ fontSize: 9.5 }}>
                          {data.sample.split} #{data.sample.index}
                        </span>
                      </div>
                    </div>
                    <div className="stack-sm" style={{ flex: 1, minWidth: 0 }}>
                      <KeyValue
                        items={[
                          ["Predicted", String(data.prediction.predicted)],
                          ["Actual", String(data.prediction.actual)],
                          ["Correct", data.prediction.correct ? "yes" : "no"],
                          ["Confidence", pct(Math.max(...(data.prediction.probabilities ?? [0])))],
                        ]}
                      />
                      <Notice tone={data.prediction.correct ? "success" : "warning"}>
                        {data.prediction.correct
                          ? "The original network classified this image correctly."
                          : "The original network misclassified this image. The tensors below show why."}
                      </Notice>
                    </div>
                  </div>
                  <div className="stack">
                    <div className="field-label">Softmax probabilities</div>
                    <SoftmaxBars
                      values={data.prediction.probabilities ?? undefined}
                      predicted={data.prediction.predicted}
                      actual={data.prediction.actual}
                    />
                  </div>
                </div>
              </Card>

              {data.training && (
                <Card title="Artifact training context" subtitle="Read from the saved CNN artifact.">
                  <div className="grid grid-3" style={{ gap: 10 }}>
                    <KeyValue
                      items={[
                        ["Epochs", String(data.training.epochs ?? "—")],
                        ["Mini-batch", String(data.training.mini_batch_size ?? "—")],
                      ]}
                    />
                    <KeyValue
                      items={[
                        ["Learning rate", String(data.training.eta ?? "—")],
                        ["L2 λ", String(data.training.lmbda ?? "—")],
                      ]}
                    />
                    <KeyValue
                      items={[
                        ["Seed", String(data.training.seed ?? model?.metadata?.seed ?? "—")],
                        ["Final test", data.metrics?.length ? pct(data.metrics[data.metrics.length - 1].test_accuracy) : "—"],
                      ]}
                    />
                  </div>
                </Card>
              )}

              {layers.map((layer: any, layerIndex: number) => (
                <LayerSection
                  key={layerIndex}
                  layer={layer}
                  index={layerIndex}
                  predicted={data.prediction.predicted}
                  actual={data.prediction.actual}
                />
              ))}

              <Card title="Extraction method" subtitle="Why these tensors are trustworthy.">
                <div className="stack-sm">
                  <Notice tone="info">
                    <span className="row" style={{ gap: 6 }}>
                      <Microscope size={14} /> The backend temporarily wraps the original
                      ConvPoolLayer.set_inpt call to capture the symbolic conv2d and max_pool_2d
                      outputs. It then compiles those exact graph nodes with Theano and evaluates
                      them on the selected image.
                    </span>
                  </Notice>
                  <div className="row wrap" style={{ gap: 6 }}>
                    <span className="badge badge-cyan">conv2d</span>
                    <span className="badge badge-blue">max_pool_2d</span>
                    <span className="badge badge-violet">FullyConnectedLayer.output</span>
                    <span className="badge">SoftmaxLayer.output</span>
                  </div>
                  <div className="row wrap mt-2" style={{ gap: 6 }}>
                    <Link to={`/inspector?model=${model?.id ?? ""}`} className="btn btn-sm">
                      <ScanSearch size={13} /> Inspect parameters & gradients
                    </Link>
                    <Link to="/models" className="btn btn-sm">
                      <Boxes size={13} /> Model library
                    </Link>
                  </div>
                </div>
              </Card>
            </>
          ) : (
            <Card>
              <EmptyState icon={<ArrowLeft size={20} />} title="Select a model and sample">
                <span className="row" style={{ gap: 6 }}>
                  The explorer needs a CNN artifact. <ArrowRight size={13} />
                  <Link to="/playground?preset=cnn-basic">Train one now</Link>
                </span>
              </EmptyState>
            </Card>
          )}
        </div>
      )}
    </>
  );
}

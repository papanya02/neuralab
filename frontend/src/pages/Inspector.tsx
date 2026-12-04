import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  Boxes,
  Check,
  Columns3,
  Download,
  Layers,
  Microscope,
  RefreshCw,
  ScanSearch,
  Sigma,
  Target,
  Trash2,
} from "lucide-react";
import type {
  Inspection,
  LayerOverview,
  Model,
  Overview,
  WeightStats,
} from "../types";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { bytes, cn, int, num, pct, titleCase } from "../lib/format";
import { HistogramChart } from "../components/charts";
import { DigitImage, FilterGrid, Heatmap, SoftmaxBars } from "../components/visuals";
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

type Tab = "overview" | "inspect" | "compare";

function StatsLine({ stats, label }: { stats?: WeightStats | null; label: string }) {
  if (!stats) return null;
  return (
    <div className="grid grid-4" style={{ gap: 6 }}>
      {[
        ["Min", stats.min],
        ["Mean", stats.mean],
        ["Std", stats.std],
        ["Max", stats.max],
      ].map(([name, value]) => (
        <div key={name as string} className="row-between">
          <span className="field-hint">{label} {name}</span>
          <span className="mono" style={{ fontSize: 10.5 }}>{num(Number(value))}</span>
        </div>
      ))}
    </div>
  );
}

function layerTitle(layer: LayerOverview | any, index: number): string {
  if (layer?.name) return layer.name;
  if (layer?.type === "conv") return `Conv+Pool ${index + 1}`;
  if (layer?.type === "fc") return `Fully connected ${index + 1}`;
  if (layer?.type === "softmax") return "Softmax";
  return `Layer ${index + 1}`;
}

function TensorGrid({
  channels,
  label,
  maxTiles = 10,
}: {
  channels: number[][][] | undefined;
  label: string;
  maxTiles?: number;
}) {
  if (!channels?.length) return <div className="field-hint">No tensor values.</div>;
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
            <Heatmap matrix={channel} height={62} />
            <div className="heat-tile-label">
              <span>ch {index}</span>
              <span>{channel.length}×{channel[0]?.length ?? 0}</span>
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

function CnnLayerInspector({ layer, index }: { layer: any; index: number }) {
  const gradientsAvailable = Boolean(layer.weight_gradient_stats);
  return (
    <div className="stack">
      {layer.type === "conv" ? (
        <>
          <div className="grid grid-4" style={{ gap: 9 }}>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Conv shape</div>
              <div className="stat-value" style={{ fontSize: 16 }}>{(layer.conv_shape ?? []).join("×")}</div>
            </div>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Pool shape</div>
              <div className="stat-value" style={{ fontSize: 16 }}>{(layer.pool_shape ?? []).join("×")}</div>
            </div>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Filters</div>
              <div className="stat-value" style={{ fontSize: 16 }}>{layer.filters?.length ?? "—"}</div>
            </div>
            <div className="card stat" style={{ padding: 12 }}>
              <div className="stat-label">Filter norm</div>
              <div className="stat-value" style={{ fontSize: 16 }}>{num(layer.filter_stats?.norm)}</div>
            </div>
          </div>
          <Card title="Learned filters" subtitle="Original ConvPoolLayer.w">
            <FilterGrid filters={layer.filters} />
          </Card>
          <div className="grid grid-2">
            <Card title="Convolution output" subtitle="Before pooling">
              <TensorGrid channels={layer.conv_output} label="Feature maps" />
            </Card>
            <Card title="Max-pooled output" subtitle="After the original max_pool_2d">
              <TensorGrid channels={layer.pool_output} label="Pooled maps" />
            </Card>
          </div>
          <Card title="Activation output" subtitle="Fed into the next layer">
            <TensorGrid channels={layer.activation} label="Activations" />
          </Card>
        </>
      ) : (
        <div className="grid grid-2">
          <Card title="Parameters" subtitle={`${layer.n_in} → ${layer.n_out}`}>
            <div className="stack-sm">
              <StatsLine stats={layer.weight_stats} label="weight" />
              <StatsLine stats={layer.bias_stats} label="bias" />
              <div className="row-between">
                <span className="field-hint">Weight shape</span>
                <span className="mono" style={{ fontSize: 10.5 }}>
                  {layer.weights ? `${layer.weights.length}×${layer.weights[0]?.length}` : `${layer.n_in}×${layer.n_out}`}
                </span>
              </div>
            </div>
          </Card>
          <Card
            title={layer.type === "softmax" ? "Softmax probabilities" : "Activation"}
            subtitle="Original layer output for this sample"
          >
            {layer.type === "softmax" ? (
              <SoftmaxBars values={layer.probabilities} mode="probability" />
            ) : (
              <SoftmaxBars values={layer.activation} mode="score" />
            )}
            {layer.pre_activation && (
              <div className="mt-3">
                <div className="field-label mb-2">Pre-activation</div>
                <SoftmaxBars values={layer.pre_activation} mode="score" />
              </div>
            )}
          </Card>
        </div>
      )}

      {layer.weights && (
        <Card title="Weight matrix" subtitle="Real parameters loaded from the CNN artifact.">
          <Heatmap matrix={layer.weights} height={260} />
        </Card>
      )}

      <Card
        title="Gradients"
        subtitle={
          gradientsAvailable
            ? "Theano T.grad of the original SoftmaxLayer.cost."
            : "Gradient tensors were not returned for this layer."
        }
      >
        {gradientsAvailable ? (
          <div className="stack">
            <div className="grid grid-2">
              <div className="stack-sm">
                <StatsLine stats={layer.weight_gradient_stats} label="weight grad" />
                <HistogramChart histogram={layer.weight_gradient_histogram} color="#a78bfa" height={150} />
              </div>
              <div className="stack-sm">
                <StatsLine stats={layer.bias_gradient_stats} label="bias grad" />
                <HistogramChart histogram={layer.bias_gradient_histogram} color="#f472b6" height={150} />
              </div>
            </div>
            {layer.weight_gradients && (
              <Heatmap matrix={layer.weight_gradients} height={230} />
            )}
          </div>
        ) : (
          <Notice tone="warning">
            No gradient tensor is available for this layer in the current payload.
          </Notice>
        )}
      </Card>
      <div className="field-hint">
        Layer {index + 1} · {titleCase(layer.type ?? "layer")} · sample prediction{" "}
        {layer.probabilities ? pct(Math.max(...layer.probabilities)) : "—"} confidence
      </div>
    </div>
  );
}

export function InspectorPage() {
  const models = useApi(() => api.listModels(), []);
  const [searchParams, setSearchParams] = useSearchParams();
  const [tab, setTab] = useState<Tab>("overview");
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [split, setSplit] = useState<"training" | "validation" | "test">("test");
  const [index, setIndex] = useState(0);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareResult, setCompareResult] = useState<any>(null);
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const modelId = searchParams.get("model");

  const modelList = models.data?.models ?? [];
  const model = modelList.find((item) => item.id === modelId) ?? null;

  useEffect(() => {
    if (modelId || !modelList.length) return;
    const next = new URLSearchParams(searchParams);
    next.set("model", modelList[0].id);
    setSearchParams(next, { replace: true });
  }, [modelId, modelList, searchParams, setSearchParams]);

  useEffect(() => {
    setSelectedLayer(0);
    setCompareResult(null);
  }, [modelId]);

  const overview = useApi<{ model: Model; overview: Overview } | null>(
    () => (modelId ? api.modelOverview(modelId, null, false) : Promise.resolve(null)),
    [modelId],
  );

  const inspection = useApi<{ model: Model; inspection: Inspection } | null>(
    () =>
      modelId
        ? api.inspectModel(modelId, {
            split,
            index,
            layer: selectedLayer,
            includeValues: true,
            includeGradients: true,
            includeActivations: true,
          })
        : Promise.resolve(null),
    [modelId, split, index, selectedLayer],
  );

  const overviewLayers = overview.data?.overview.layers ?? [];
  const data = inspection.data?.inspection;
  const isCnn = overview.data?.overview.kind === "cnn" || model?.implementation === "network3";
  const selectedOverview = overviewLayers[selectedLayer];
  const feedforwardLayer = data?.overview?.layers?.find((layer) => layer.index === selectedLayer);
  const gradientLayer = data?.gradients?.find((layer) => layer.index === selectedLayer);
  const cnnLayer = data?.layers?.[selectedLayer];

  const selectModel = (id: string) => {
    const next = new URLSearchParams(searchParams);
    next.set("model", id);
    setSearchParams(next);
    setTab("overview");
    setSelectedLayer(0);
    setIndex(0);
  };

  const toggleCompare = (id: string) => {
    setCompareIds((previous) =>
      previous.includes(id) ? previous.filter((item) => item !== id) : [...previous, id],
    );
  };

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

  const deleteModel = async () => {
    if (!model) return;
    await api.deleteModel(model.id);
    models.reload();
    setSearchParams(new URLSearchParams());
  };

  const compareModels = (compareResult?.models ?? []) as Model[];

  return (
    <>
      <PageHero
        eyebrow="Weights & Biases"
        title={
          <>
            Inspect the <span className="gradient">real parameters</span>
          </>
        }
        description="Heatmaps, histograms, activations and gradients are read from saved artifacts and evaluated by the original implementation. No parameter value is generated for display."
        actions={
          <>
            <button className="btn" onClick={() => { models.reload(); overview.reload(); inspection.reload(); }}>
              <RefreshCw size={14} /> Refresh
            </button>
            {model && (
              <>
                <a className="btn" href={api.modelDownloadUrl(model.id)}>
                  <Download size={14} /> Download artifact
                </a>
                <button className="btn btn-danger" onClick={deleteModel}>
                  <Trash2 size={14} /> Delete model
                </button>
              </>
            )}
          </>
        }
      />

      {models.error && <ErrorState message={models.error} onRetry={models.reload} />}

      {models.loading ? (
        <Loading label="Loading model library" />
      ) : modelList.length === 0 ? (
        <Card>
          <EmptyState
            icon={<Boxes size={22} />}
            title="No models in the library"
            action={
              <Link to="/playground" className="btn btn-primary btn-sm">
                Train a model
              </Link>
            }
          >
            The inspector opens saved artifacts only. Complete an experiment or import a Legacy
            model to populate the library.
          </EmptyState>
        </Card>
      ) : (
        <div className="stack">
          <Card
            title="Model"
            subtitle="Every implementation is inspectable."
            actions={
              <div className="row wrap" style={{ gap: 6 }}>
                <select
                  className="select"
                  value={modelId ?? ""}
                  style={{ minWidth: 220 }}
                  onChange={(event) => selectModel(event.target.value)}
                >
                  {modelList.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · {item.implementation}
                    </option>
                  ))}
                </select>
                {model?.implementation === "network3" && (
                  <Link to={`/cnn-explorer?model=${model.id}`} className="btn btn-sm">
                    <ScanSearch size={13} /> CNN Explorer
                  </Link>
                )}
              </div>
            }
          >
            {model ? (
              <div className="grid grid-4" style={{ gap: 10 }}>
                <div className="row-between">
                  <span className="field-hint">Engine</span>
                  <StatusBadge status={model.implementation} />
                </div>
                <div className="row-between">
                  <span className="field-hint">Parameters</span>
                  <span className="mono" style={{ fontSize: 11 }}>
                    {int(overview.data?.overview.parameter_count)}
                  </span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Artifact</span>
                  <span className="mono" style={{ fontSize: 10 }}>{bytes(model.size_bytes)}</span>
                </div>
                <div className="row-between">
                  <span className="field-hint">Layers</span>
                  <span className="mono" style={{ fontSize: 11 }}>{overviewLayers.length}</span>
                </div>
              </div>
            ) : null}
          </Card>

          <Card padded={false}>
            <div style={{ padding: "0 18px" }}>
              <Tabs
                value={tab}
                onChange={setTab}
                tabs={[
                  { value: "overview", label: "Overview" },
                  { value: "inspect", label: "Sample inspection" },
                  { value: "compare", label: `Compare (${compareIds.length})` },
                ]}
              />
            </div>

            <div style={{ padding: 18 }}>
              {overview.error && <ErrorState message={overview.error} onRetry={overview.reload} />}

              {tab === "overview" &&
                (overview.loading ? (
                  <Loading label="Reading parameters from the artifact" />
                ) : overview.data ? (
                  <div className="stack">
                    <div className="grid grid-4">
                      <MetricCard
                        label="Kind"
                        value={overview.data.overview.kind === "cnn" ? "CNN" : "Feedforward"}
                        hint={overview.data.overview.implementation}
                        icon={<Layers size={13} />}
                        accent="var(--cyan)"
                      />
                      <MetricCard
                        label="Parameters"
                        value={int(overview.data.overview.parameter_count)}
                        hint="Weights and biases"
                        icon={<Sigma size={13} />}
                        accent="var(--violet)"
                      />
                      <MetricCard
                        label="Activation"
                        value={overview.data.overview.activation ?? (isCnn ? "mixed" : "sigmoid")}
                        hint="As recorded in the artifact"
                        icon={<BarChart3 size={13} />}
                        accent="var(--blue)"
                      />
                      <MetricCard
                        label="Cost"
                        value={overview.data.overview.cost ?? "—"}
                        hint={overview.data.overview.kind === "cnn" ? "Original network3 log-likelihood" : "Original implementation"}
                        icon={<Target size={13} />}
                        accent="var(--amber)"
                      />
                    </div>

                    <div className="grid grid-2">
                      {overviewLayers.map((layer, layerIndex) => (
                        <Card
                          key={layerIndex}
                          title={layerTitle(layer, layerIndex)}
                          subtitle={
                            layer.type
                              ? `${titleCase(layer.type)} · ${layer.config?.activation ?? "softmax"}`
                              : `Weight ${layer.weight_shape?.join("×") ?? "—"} · bias ${layer.bias_shape?.join("×") ?? "—"}`
                          }
                          actions={
                            <button
                              className="btn btn-sm"
                              onClick={() => {
                                setSelectedLayer(layerIndex);
                                setTab("inspect");
                              }}
                            >
                              Inspect <ArrowRight size={12} />
                            </button>
                          }
                        >
                          <div className="stack-sm">
                            <StatsLine stats={layer.weight_stats} label="weight" />
                            <StatsLine stats={layer.bias_stats} label="bias" />
                            <div className="grid grid-2" style={{ gap: 8 }}>
                              <HistogramChart histogram={layer.weight_histogram} color="#5eead4" height={120} />
                              <HistogramChart histogram={layer.bias_histogram} color="#60a5fa" height={120} />
                            </div>
                            <div className="row-between">
                              <span className="field-hint">Norm</span>
                              <span className="mono" style={{ fontSize: 10.5 }}>
                                {num(layer.weight_stats?.norm)} / {num(layer.bias_stats?.norm)}
                              </span>
                            </div>
                          </div>
                        </Card>
                      ))}
                    </div>
                  </div>
                ) : (
                  <EmptyState icon={<Microscope size={20} />} title="No overview available" />
                ))}

              {tab === "inspect" && (
                <div className="stack">
                  <div className="row-between wrap" style={{ gap: 10 }}>
                    <div className="row wrap" style={{ gap: 8 }}>
                      <Tabs
                        value={split}
                        onChange={(value) => { setSplit(value); setIndex(0); }}
                        tabs={[
                          { value: "training", label: "Training" },
                          { value: "validation", label: "Validation" },
                          { value: "test", label: "Test" },
                        ]}
                      />
                      <div className="row" style={{ gap: 5 }}>
                        <span className="field-hint">Index</span>
                        <input
                          className="input mono"
                          type="number"
                          min={0}
                          value={index}
                          style={{ width: 96, height: 29 }}
                          onChange={(event) => setIndex(Math.max(0, Number(event.target.value)))}
                        />
                      </div>
                      <select
                        className="select"
                        value={selectedLayer}
                        style={{ minWidth: 190, height: 29 }}
                        onChange={(event) => setSelectedLayer(Number(event.target.value))}
                      >
                        {overviewLayers.map((layer, layerIndex) => (
                          <option key={layerIndex} value={layerIndex}>
                            {layerTitle(layer, layerIndex)}
                          </option>
                        ))}
                      </select>
                    </div>
                    <span className="field-hint">
                      Real forward and backward pass for this sample.
                    </span>
                  </div>

                  {inspection.error ? (
                    <ErrorState message={inspection.error} onRetry={inspection.reload} />
                  ) : inspection.loading ? (
                    <Loading label="Running the original implementation" />
                  ) : data ? (
                    <div className="grid grid-sidebar">
                      <div className="stack">
                        <Card title="Sample & prediction" subtitle="The image used for this inspection.">
                          <div className="row" style={{ gap: 18, alignItems: "flex-start" }}>
                            <div style={{ width: 148 }}>
                              <DigitImage image={data.sample.image} size={148} />
                              <div className="row-between mt-2">
                                <span className="badge badge-cyan">label {data.sample.label}</span>
                                <span className="mono muted" style={{ fontSize: 9.5 }}>
                                  {data.sample.split} #{data.sample.index}
                                </span>
                              </div>
                            </div>
                            <div className="stack-sm" style={{ flex: 1 }}>
                              <KeyValue
                                items={[
                                  ["Predicted", String(data.prediction.predicted)],
                                  ["Actual", String(data.prediction.actual)],
                                  ["Correct", data.prediction.correct ? "yes" : "no"],
                                  [
                                    "Confidence",
                                    data.prediction.probabilities
                                      ? pct(Math.max(...data.prediction.probabilities))
                                      : pct(Math.max(...(data.prediction.output ?? data.prediction.scores ?? [0]))),
                                  ],
                                ]}
                              />
                              <Notice tone={data.prediction.correct ? "success" : "warning"}>
                                {data.prediction.correct
                                  ? "The original network classified this sample correctly."
                                  : "The original network classified this sample incorrectly."}
                              </Notice>
                            </div>
                          </div>
                        </Card>

                        {isCnn ? (
                          cnnLayer ? (
                            <CnnLayerInspector layer={cnnLayer} index={selectedLayer} />
                          ) : (
                            <Notice tone="warning">No CNN layer payload for this selection.</Notice>
                          )
                        ) : (
                          <div className="stack">
                            <div className="grid grid-2">
                              <Card
                                title="Weight matrix"
                                subtitle={selectedOverview ? `Layer ${selectedLayer + 1}` : "Parameters"}
                              >
                                {feedforwardLayer?.weights ? (
                                  <Heatmap matrix={feedforwardLayer.weights} height={260} />
                                ) : (
                                  <Notice tone="info">
                                    Weight values are not included in this payload. Select a layer
                                    and retry.
                                  </Notice>
                                )}
                              </Card>
                              <Card title="Bias vector" subtitle="Original layer biases">
                                {feedforwardLayer?.biases ? (
                                  <Heatmap matrix={feedforwardLayer.biases} height={260} mode="diverging" />
                                ) : (
                                  <Notice tone="info">Bias values are not included.</Notice>
                                )}
                              </Card>
                            </div>

                            <Card title="Gradients for this sample" subtitle="From the original backprop call.">
                              {gradientLayer ? (
                                <div className="stack">
                                  <div className="grid grid-2">
                                    <div className="stack-sm">
                                      <StatsLine stats={gradientLayer.weight_gradient_stats} label="weight grad" />
                                      <HistogramChart histogram={gradientLayer.weight_gradient_histogram} color="#a78bfa" height={150} />
                                    </div>
                                    <div className="stack-sm">
                                      <StatsLine stats={gradientLayer.bias_gradient_stats} label="bias grad" />
                                      <HistogramChart histogram={gradientLayer.bias_gradient_histogram} color="#f472b6" height={150} />
                                    </div>
                                  </div>
                                  {gradientLayer.weight_gradients && (
                                    <Heatmap matrix={gradientLayer.weight_gradients} height={230} />
                                  )}
                                </div>
                              ) : (
                                <Notice tone="warning">No gradient payload for this layer.</Notice>
                              )}
                            </Card>
                          </div>
                        )}
                      </div>

                      <div className="stack">
                        <Card title="Layer statistics" subtitle={layerTitle(selectedOverview ?? {}, selectedLayer)}>
                          <div className="stack-sm">
                            <StatsLine stats={selectedOverview?.weight_stats} label="weight" />
                            <StatsLine stats={selectedOverview?.bias_stats} label="bias" />
                            <div className="row-between">
                              <span className="field-hint">Weight shape</span>
                              <span className="mono" style={{ fontSize: 10.5 }}>
                                {selectedOverview?.weight_shape?.join("×") ?? "—"}
                              </span>
                            </div>
                            <div className="row-between">
                              <span className="field-hint">Sparsity</span>
                              <span className="mono" style={{ fontSize: 10.5 }}>
                                {pct(selectedOverview?.weight_stats?.sparsity)}
                              </span>
                            </div>
                          </div>
                        </Card>

                        {data.activations && data.activations.length > 0 && (
                          <Card title="Activation trace" subtitle="Recorded from the original feedforward.">
                            <div className="stack-sm">
                              {data.activations.map((activation) => (
                                <div
                                  key={activation.index}
                                  className="row-between"
                                  style={{
                                    padding: "7px 9px",
                                    border: "1px solid var(--border)",
                                    borderRadius: 8,
                                    cursor: "pointer",
                                  }}
                                  onClick={() => setSelectedLayer(Math.max(0, activation.index - 1))}
                                >
                                  <div>
                                    <div className="strong" style={{ fontSize: 11.5 }}>{activation.name}</div>
                                    <div className="field-hint">
                                      shape {activation.shape.join("×")} · mean {num(activation.stats?.mean)}
                                    </div>
                                  </div>
                                  <span className="badge">{num(activation.stats?.std)} σ</span>
                                </div>
                              ))}
                            </div>
                          </Card>
                        )}

                        <Card title="Provenance" subtitle="What produced these numbers.">
                          <div className="stack-sm">
                            <Notice tone="info">
                              Feedforward parameters are read with network2.load() or the original
                              JSON format. Activations come from the module's own feedforward and
                              gradients from its own backprop.
                            </Notice>
                            {isCnn && (
                              <Notice tone="warning">
                                CNN gradients are computed with Theano T.grad on the original
                                SoftmaxLayer.cost. If dropout is configured, the gradient is the
                                training-mode gradient for this sample.
                              </Notice>
                            )}
                            {data.gradient_error && (
                              <Notice tone="danger">
                                Gradient extraction failed: {data.gradient_error}
                              </Notice>
                            )}
                            <div className="row wrap" style={{ gap: 6 }}>
                              <span className="badge badge-cyan">forward</span>
                              <span className="badge badge-violet">backprop</span>
                              <span className="badge badge-blue">real parameters</span>
                            </div>
                          </div>
                        </Card>
                      </div>
                    </div>
                  ) : (
                    <EmptyState icon={<Microscope size={20} />} title="No inspection result" />
                  )}
                </div>
              )}

              {tab === "compare" && (
                <div className="stack">
                  <Notice tone="info">
                    Compare parameter statistics across saved models. Values are computed by the
                    backend from each artifact; this view does not retrain or alter any model.
                  </Notice>
                  <div className="grid grid-3">
                    {modelList.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        className={cn("card", "pointer")}
                        onClick={() => toggleCompare(item.id)}
                        style={{
                          padding: 12,
                          textAlign: "left",
                          borderColor: compareIds.includes(item.id)
                            ? "rgba(94,234,212,.4)"
                            : "var(--border)",
                        }}
                      >
                        <div className="row-between">
                          <span className="strong" style={{ fontSize: 12 }}>{item.name}</span>
                          {compareIds.includes(item.id) ? (
                            <Check size={14} className="cyan" />
                          ) : (
                            <span className="status-dot" />
                          )}
                        </div>
                        <div className="row wrap mt-2" style={{ gap: 5 }}>
                          <StatusBadge status={item.implementation} />
                          <span className="badge">{bytes(item.size_bytes)}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                  <div className="row wrap">
                    <button
                      className="btn btn-primary"
                      disabled={compareIds.length < 2 || comparing}
                      onClick={runCompare}
                    >
                      <Columns3 size={14} /> {comparing ? "Comparing…" : `Compare ${compareIds.length} models`}
                    </button>
                    <button className="btn" onClick={() => { setCompareIds([]); setCompareResult(null); }}>
                      Clear selection
                    </button>
                  </div>
                  {compareError && <ErrorState message={compareError} />}
                  {compareResult && (
                    <div className="stack">
                      <div className="grid grid-3">
                        {compareModels.map((item, itemIndex) => (
                          <Card key={item.id} title={item.name} subtitle={`Baseline: ${itemIndex === 0 ? "yes" : "no"}`}>
                            <KeyValue
                              items={[
                                ["Implementation", item.implementation],
                                ["Parameters", int(compareResult.overviews?.[itemIndex]?.overview?.parameter_count)],
                                ["Test accuracy", pct(item.metadata?.summary?.test_accuracy)],
                                ["Created", item.created_at?.slice(0, 10)],
                              ]}
                            />
                          </Card>
                        ))}
                      </div>
                      <div className="table-wrap">
                        <table className="table">
                          <thead>
                            <tr>
                              <th>Layer</th>
                              <th>Baseline weight mean</th>
                              <th>Baseline weight norm</th>
                              {compareModels.slice(1).map((item) => (
                                <th key={item.id}>{item.name} Δ mean / Δ norm</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {(compareResult.comparisons ?? []).map((row: any) => (
                              <tr key={row.layer}>
                                <td className="strong">Layer {row.layer + 1}</td>
                                <td className="mono">{num(row.baseline?.weight_stats?.mean)}</td>
                                <td className="mono">{num(row.baseline?.weight_stats?.norm)}</td>
                                {row.variants?.map((variant: any, variantIndex: number) => (
                                  <td key={variantIndex} className="mono">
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
                  )}
                </div>
              )}
            </div>
          </Card>
        </div>
      )}
    </>
  );
}

import { useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Database,
  Grid3X3,
  Image as ImageIcon,
  Info,
  Layers,
  ScanLine,
  Sparkles,
} from "lucide-react";
import type { DatasetSplitSummary, DigitSample } from "../types";
import { api } from "../api/client";
import { useApi } from "../hooks";
import { int, num, pct } from "../lib/format";
import { HistogramChart } from "../components/charts";
import { DigitGrid, DigitImage, Heatmap } from "../components/visuals";
import {
  Card,
  EmptyState,
  ErrorState,
  KeyValue,
  Loading,
  MetricCard,
  Notice,
  PageHeader,
  Tabs,
} from "../components/ui";

const SPLITS = ["training", "validation", "test"] as const;
type Split = (typeof SPLITS)[number];

function splitLabel(split: Split): string {
  return split.charAt(0).toUpperCase() + split.slice(1);
}

function imageStats(sample: DigitSample | null) {
  if (!sample) return null;
  const values = sample.image.flat();
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const active = values.filter((value) => value > 0.05).length;
  return { min, max, mean, active };
}

function SplitSummaryCard({ split, summary }: { split: Split; summary: DatasetSplitSummary }) {
  return (
    <div className="card stat">
      <div className="stat-label">
        <Database size={13} /> {splitLabel(split)} split
      </div>
      <div className="stat-value">{int(summary.count)}</div>
      <div className="stat-hint">
        {summary.image_shape.join("×")} · {summary.input_dim} inputs · mean pixel{" "}
        {num(summary.pixel_mean)}
      </div>
    </div>
  );
}

export function DatasetsPage() {
  const summary = useApi(api.mnistSummary, []);
  const [split, setSplit] = useState<Split>("test");
  const [offset, setOffset] = useState(0);
  const [limit] = useState(24);
  const [selected, setSelected] = useState<DigitSample | null>(null);
  const samples = useApi(() => api.mnistSamples(split, offset, limit), [split, offset, limit]);

  useEffect(() => {
    setOffset(0);
    setSelected(null);
  }, [split]);

  useEffect(() => {
    if (!samples.data?.samples.length) return;
    setSelected((previous) => {
      if (previous && samples.data?.samples.some((sample) => sample.index === previous.index)) {
        return previous;
      }
      return samples.data!.samples[0];
    });
  }, [samples.data]);

  const stats = useMemo(() => imageStats(selected), [selected]);
  const splitSummary = summary.data?.splits?.[split];
  const histogram = useMemo(() => {
    if (!splitSummary) return undefined;
    return {
      bins: Array.from({ length: 11 }, (_, index) => index - 0.5),
      counts: splitSummary.labels,
    };
  }, [splitSummary]);

  return (
    <>
      <PageHeader
        eyebrow="Datasets"
        title="MNIST through the original loader"
        description="Every image and label below comes from src/mnist_loader.py loading data/mnist.pkl.gz. There is no synthetic or re-encoded dataset in Neural Lab."
        actions={
          <button className="btn" onClick={() => { summary.reload(); samples.reload(); }}>
            <Sparkles size={14} /> Reload dataset
          </button>
        }
      />

      {summary.error && <ErrorState message={summary.error} onRetry={summary.reload} />}

      {summary.loading ? (
        <Loading label="Loading the original MNIST loader" />
      ) : summary.data ? (
        <>
          <div className="grid grid-4 mb-4">
            <MetricCard
              label="Images"
              value={int(
                Object.values(summary.data.splits).reduce((sum, item) => sum + item.count, 0),
              )}
              hint="50,000 train · 10,000 validation · 10,000 test"
              icon={<ImageIcon size={13} />}
              accent="var(--cyan)"
            />
            <MetricCard
              label="Classes"
              value={summary.data.classes}
              hint="Digits 0 through 9"
              icon={<Grid3X3 size={13} />}
              accent="var(--violet)"
            />
            <MetricCard
              label="Inputs"
              value={int(summary.data.splits.test.input_dim)}
              hint="28 × 28 grayscale pixels"
              icon={<Layers size={13} />}
              accent="var(--blue)"
            />
            <MetricCard
              label="Pixel range"
              value={`${num(summary.data.splits.test.pixel_min)}–${num(summary.data.splits.test.pixel_max)}`}
              hint="Values as returned by the original loader"
              icon={<ScanLine size={13} />}
              accent="var(--amber)"
            />
          </div>

          <div className="grid grid-3 mb-4">
            {SPLITS.map((name) => (
              <SplitSummaryCard key={name} split={name} summary={summary.data!.splits[name]} />
            ))}
          </div>

          <div className="grid grid-sidebar">
            <Card
              title="Sample browser"
              subtitle="Browse the real split, page by page."
              padded={false}
              actions={
                <Tabs
                  value={split}
                  onChange={setSplit}
                  tabs={SPLITS.map((name) => ({ value: name, label: splitLabel(name) }))}
                />
              }
            >
              <div style={{ padding: 18 }}>
                {samples.error ? (
                  <ErrorState message={samples.error} onRetry={samples.reload} />
                ) : samples.loading ? (
                  <Loading label="Reading samples through mnist_loader" />
                ) : !samples.data?.samples.length ? (
                  <EmptyState icon={<ImageIcon size={20} />} title="No samples in this range">
                    Move to a previous page.
                  </EmptyState>
                ) : (
                  <DigitGrid
                    samples={samples.data.samples}
                    selected={selected?.index}
                    onSelect={setSelected}
                  />
                )}
              </div>
              <div className="card-footer">
                <span className="field-hint">
                  {samples.data
                    ? `${int(offset + 1)}–${int(Math.min(offset + limit, samples.data.total))} of ${int(samples.data.total)}`
                    : "—"}
                </span>
                <div className="row" style={{ gap: 6 }}>
                  <button
                    className="btn btn-sm"
                    disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - limit))}
                  >
                    <ChevronLeft size={13} /> Previous
                  </button>
                  <button
                    className="btn btn-sm"
                    disabled={!samples.data || offset + limit >= samples.data.total}
                    onClick={() => setOffset(offset + limit)}
                  >
                    Next <ChevronRight size={13} />
                  </button>
                </div>
              </div>
            </Card>

            <div className="stack">
              <Card
                title="Selected image"
                subtitle={selected ? `Test index ${selected.index} · label ${selected.label}` : "Select a sample"}
              >
                {selected ? (
                  <div className="stack">
                    <div className="digit-large" style={{ margin: "0 auto" }}>
                      <DigitImage image={selected.image} size={200} />
                    </div>
                    <div className="row-between">
                      <span className="badge badge-cyan">label {selected.label}</span>
                      <span className="mono muted" style={{ fontSize: 10 }}>
                        index {selected.index}
                      </span>
                    </div>
                    {stats && (
                      <KeyValue
                        items={[
                          ["Pixel min", num(stats.min)],
                          ["Pixel max", num(stats.max)],
                          ["Pixel mean", num(stats.mean)],
                          ["Active pixels", `${int(stats.active)} / 784`],
                        ]}
                      />
                    )}
                  </div>
                ) : (
                  <EmptyState icon={<ImageIcon size={20} />} title="Nothing selected" />
                )}
              </Card>

              <Card
                title="Label distribution"
                subtitle={splitSummary ? `${splitLabel(split)} split` : "Loading"}
              >
                <HistogramChart histogram={histogram} color="#60a5fa" height={190} />
                <div className="row wrap mt-2" style={{ gap: 5 }}>
                  {splitSummary?.labels.map((count, label) => (
                    <span key={label} className="badge">
                      {label}: {int(count)}
                    </span>
                  ))}
                </div>
              </Card>

              <Card title="Loader provenance" subtitle="How these arrays reach the UI.">
                <div className="stack-sm">
                  <KeyValue
                    items={[
                      ["Module", <span className="mono">src/mnist_loader.py</span>],
                      ["File", <span className="mono">data/mnist.pkl.gz</span>],
                      ["Splits", "50,000 / 10,000 / 10,000"],
                      ["Preprocessing", summary.data.preprocessing],
                    ]}
                  />
                  <Notice tone="info">
                    <span className="row" style={{ gap: 6 }}>
                      <Info size={14} /> The backend requests samples from the persistent Python
                      2.7 service, which calls the original loader. Images are serialized as
                      28×28 arrays for display.
                    </span>
                  </Notice>
                </div>
              </Card>
            </div>
          </div>

          <Card className="mt-4" title="Pixel matrix" subtitle="Exact 28×28 values for the selected sample.">
            {selected ? (
              <Heatmap
                matrix={selected.image}
                mode="sequential"
                min={0}
                max={1}
                height={260}
              />
            ) : (
              <EmptyState icon={<ScanLine size={20} />} title="Select a sample to inspect pixels" />
            )}
          </Card>
        </>
      ) : null}
    </>
  );
}

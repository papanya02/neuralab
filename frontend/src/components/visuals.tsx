import { useEffect, useMemo, useRef } from "react";
import type { DigitSample, ResolvedArchitecture } from "../types";
import { clamp, cn } from "../lib/format";
import { divergingColor, probabilityColor, sequentialColor } from "../lib/colors";

export function DigitImage({
  image,
  size = 84,
  className,
}: {
  image: number[][];
  size?: number;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const height = image.length;
    const width = image[0]?.length ?? 0;
    if (!width || !height) return;
    const data = ctx.createImageData(width, height);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const value = clamp(image[y][x], 0, 1);
        const index = (y * width + x) * 4;
        data.data[index] = 5 + 225 * value;
        data.data[index + 1] = 9 + 232 * value;
        data.data[index + 2] = 14 + 236 * value;
        data.data[index + 3] = 255;
      }
    }
    canvas.width = width;
    canvas.height = height;
    ctx.putImageData(data, 0, 0);
  }, [image]);
  return (
    <canvas
      ref={ref}
      className={cn("digit", className)}
      style={{ width: size, height: size }}
      aria-label="MNIST digit"
    />
  );
}

export function DigitGrid({
  samples,
  selected,
  onSelect,
}: {
  samples: DigitSample[];
  selected?: number;
  onSelect?: (sample: DigitSample) => void;
}) {
  return (
    <div className="digit-grid">
      {samples.map((sample) => (
        <button
          key={`${sample.index}-${sample.label}`}
          className={cn("digit-tile", selected === sample.index && "selected")}
          onClick={() => onSelect?.(sample)}
          type="button"
        >
          <DigitImage image={sample.image} size={64} />
          <div className="digit-tile-label">
            <span>#{sample.index}</span>
            <span className="cyan">{sample.label}</span>
          </div>
        </button>
      ))}
    </div>
  );
}

export function Heatmap({
  matrix,
  width = 320,
  height = 160,
  mode = "diverging",
  min: providedMin,
  max: providedMax,
  className,
}: {
  matrix: number[][] | number[] | undefined;
  width?: number;
  height?: number;
  mode?: "diverging" | "sequential";
  min?: number;
  max?: number;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rows = useMemo(() => {
    if (!matrix) return [];
    return Array.isArray(matrix[0]) ? (matrix as number[][]) : [matrix as number[]];
  }, [matrix]);
  const values = useMemo(() => rows.flat().filter((value) => Number.isFinite(value)), [rows]);
  const min = providedMin ?? (values.length ? Math.min(...values) : 0);
  const max = providedMax ?? (values.length ? Math.max(...values) : 1);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !rows.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const rowCount = rows.length;
    const colCount = Math.max(...rows.map((row) => row.length));
    canvas.width = Math.max(1, colCount);
    canvas.height = Math.max(1, rowCount);
    const image = ctx.createImageData(canvas.width, canvas.height);
    for (let y = 0; y < rowCount; y += 1) {
      for (let x = 0; x < colCount; x += 1) {
        const value = rows[y][x];
        const color =
          mode === "diverging"
            ? divergingColor(value, min, max)
            : sequentialColor(value, min, max);
        const match = color.match(/rgb\((\d+), (\d+), (\d+)\)/);
        const index = (y * colCount + x) * 4;
        if (match) {
          image.data[index] = Number(match[1]);
          image.data[index + 1] = Number(match[2]);
          image.data[index + 2] = Number(match[3]);
        }
        image.data[index + 3] = 255;
      }
    }
    ctx.putImageData(image, 0, 0);
  }, [rows, min, max, mode]);

  if (!rows.length) return <div className="empty">No matrix data.</div>;

  return (
    <div className={cn("heatmap", className)}>
      <canvas
        ref={ref}
        className="heatmap-canvas"
        style={{ height, width: "100%", objectFit: "fill" }}
        aria-label="Matrix heatmap"
      />
      <div className="heatmap-legend">
        <span>{min.toFixed(2)}</span>
        <span className="heatmap-gradient" />
        <span>{max.toFixed(2)}</span>
        <span style={{ marginLeft: "auto" }}>
          {rows.length} × {Math.max(...rows.map((row) => row.length))}
        </span>
      </div>
    </div>
  );
}

export function FilterGrid({
  filters,
  labelPrefix = "F",
  maxTiles = 40,
}: {
  filters: number[][][][] | undefined;
  labelPrefix?: string;
  maxTiles?: number;
}) {
  if (!filters || !filters.length) return <div className="empty">No filters available.</div>;
  return (
    <div className="heatmap-grid">
      {filters.slice(0, maxTiles).map((filter, index) => {
        const matrix = filter.flatMap((channel) => channel);
        return (
          <div className="heat-tile" key={index}>
            <Heatmap
              matrix={matrix}
              height={64}
              mode="diverging"
              min={-1}
              max={1}
            />
            <div className="heat-tile-label">
              <span>
                {labelPrefix}
                {index}
              </span>
              <span>{filter.length}ch</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function SoftmaxBars({
  values,
  predicted,
  actual,
  mode = "probability",
}: {
  values: number[] | undefined;
  predicted?: number;
  actual?: number;
  mode?: "probability" | "score";
}) {
  if (!values || !values.length) return <div className="empty">No output values.</div>;
  const maxAbs = Math.max(...values.map((value) => Math.abs(value)), 1e-9);
  return (
    <div className="softmax">
      {values.map((value, index) => {
        const width =
          mode === "probability"
            ? `${Math.max(0, value) * 100}%`
            : `${(Math.abs(value) / maxAbs) * 100}%`;
        const color =
          mode === "probability" ? probabilityColor(value) : value >= 0 ? "#5eead4" : "#60a5fa";
        return (
          <div
            className={cn(
              "softmax-row",
              predicted === index && "predicted",
              actual === index && "actual",
            )}
            key={index}
          >
            <span className="softmax-class">{index}</span>
            <div className="softmax-track">
              <div className="softmax-fill" style={{ width, background: color }} />
            </div>
            <span className="softmax-value">{value.toFixed(mode === "probability" ? 4 : 3)}</span>
          </div>
        );
      })}
      {(predicted !== undefined || actual !== undefined) && (
        <div className="row wrap mt-2" style={{ gap: 12 }}>
          {predicted !== undefined && (
            <span className="badge badge-cyan">predicted {predicted}</span>
          )}
          {actual !== undefined && <span className="badge badge-warning">actual {actual}</span>}
        </div>
      )}
    </div>
  );
}

const LAYER_COLORS = ["#5eead4", "#60a5fa", "#a78bfa", "#f472b6", "#fbbf24"];

function FeedforwardGraph({ sizes }: { sizes: number[] }) {
  const width = 900;
  const height = 320;
  const maxPerLayer = 12;
  const padX = 54;
  const padY = 36;
  const columns = sizes.map((size, layerIndex) => {
    const shown = Math.min(size, maxPerLayer);
    const x =
      sizes.length === 1
        ? width / 2
        : padX + (layerIndex / (sizes.length - 1)) * (width - padX * 2);
    const spacing = shown > 1 ? (height - padY * 2) / (shown - 1) : 0;
    const startY = shown > 1 ? padY : height / 2;
    const neurons = Array.from({ length: shown }, (_, index) => ({
      x,
      y: startY + index * spacing,
    }));
    return { size, shown, x, neurons, layerIndex };
  });

  return (
    <svg className="network-svg" viewBox={`0 0 ${width} ${height}`} role="img">
      <defs>
        <linearGradient id="connection" x1="0" x2="1">
          <stop offset="0%" stopColor="#5eead4" stopOpacity="0.24" />
          <stop offset="100%" stopColor="#60a5fa" stopOpacity="0.12" />
        </linearGradient>
      </defs>
      {columns.slice(0, -1).map((column, layerIndex) => {
        const next = columns[layerIndex + 1];
        return (
          <g key={`connections-${layerIndex}`}>
            {column.neurons.map((from, fromIndex) =>
              next.neurons.map((to, toIndex) => (
                <line
                  key={`${fromIndex}-${toIndex}`}
                  x1={from.x}
                  y1={from.y}
                  x2={to.x}
                  y2={to.y}
                  stroke="url(#connection)"
                  strokeWidth={0.7}
                />
              )),
            )}
          </g>
        );
      })}
      {columns.map((column) => (
        <g key={`layer-${column.layerIndex}`}>
          {column.neurons.map((neuron, index) => (
            <circle
              key={index}
              cx={neuron.x}
              cy={neuron.y}
              r={5.5}
              fill="#0b1119"
              stroke={LAYER_COLORS[column.layerIndex % LAYER_COLORS.length]}
              strokeWidth={1.5}
            />
          ))}
          {column.size > maxPerLayer && (
            <text x={column.x} y={height - 12} textAnchor="middle" className="layer-sub">
              +{column.size - maxPerLayer} more
            </text>
          )}
          <text x={column.x} y={height - 26} textAnchor="middle" className="layer-label">
            {column.layerIndex === 0
              ? `input · ${column.size}`
              : column.layerIndex === columns.length - 1
                ? `output · ${column.size}`
                : `hidden ${column.layerIndex} · ${column.size}`}
          </text>
        </g>
      ))}
    </svg>
  );
}

function CnnGraph({ resolved }: { resolved: ResolvedArchitecture }) {
  const layers = resolved.layers || [];
  const width = Math.max(900, layers.length * 190);
  const height = 300;
  const boxWidth = 140;
  const gap = (width - layers.length * boxWidth) / (layers.length + 1);
  return (
    <svg className="network-svg" viewBox={`0 0 ${width} ${height}`} role="img">
      <defs>
        <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
          <path d="M0,0 L8,4 L0,8 Z" fill="#2a394a" />
        </marker>
      </defs>
      {layers.map((layer, index) => {
        const x = gap + index * (boxWidth + gap);
        const y = 70;
        const isConv = layer.type === "conv";
        const isSoftmax = layer.type === "softmax";
        const shape = layer.output_shape ?? [];
        const inputShape = layer.input_shape ?? [];
        return (
          <g key={index}>
            {index > 0 && (
              <line
                x1={x - gap + 8}
                y1={y + 80}
                x2={x - 6}
                y2={y + 80}
                stroke="#2a394a"
                strokeWidth={1.2}
                markerEnd="url(#arrow)"
              />
            )}
            <rect
              x={x}
              y={y}
              width={boxWidth}
              height={160}
              rx={12}
              className={cn("cnn-block", !isConv && !isSoftmax && "fc", isSoftmax && "softmax")}
            />
            <text x={x + boxWidth / 2} y={y + 24} textAnchor="middle" className="layer-label">
              {isConv ? "CONV + POOL" : isSoftmax ? "SOFTMAX" : "FULLY CONNECTED"}
            </text>
            <text x={x + boxWidth / 2} y={y + 46} textAnchor="middle" className="layer-sub">
              {inputShape.length ? inputShape.join(" × ") : "—"}
            </text>
            <text x={x + boxWidth / 2} y={y + 70} textAnchor="middle" className="layer-label" style={{ fill: "#e6edf3" }}>
              {isConv
                ? `${layer.filters} filters · ${layer.filter_size}×${layer.filter_size}`
                : `${layer.n_in} → ${layer.n_out}`}
            </text>
            <text x={x + boxWidth / 2} y={y + 92} textAnchor="middle" className="layer-sub">
              {isConv
                ? `pool ${layer.pool_size}×${layer.pool_size}`
                : `activation ${layer.activation ?? "softmax"}`}
            </text>
            <text x={x + boxWidth / 2} y={y + 118} textAnchor="middle" className="layer-sub">
              output {shape.join(" × ")}
            </text>
            <text x={x + boxWidth / 2} y={y + 142} textAnchor="middle" className="layer-sub">
              {(layer.parameters ?? 0).toLocaleString()} params
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function NetworkGraph({
  sizes,
  resolved,
}: {
  sizes?: number[];
  resolved?: ResolvedArchitecture;
}) {
  if (resolved?.kind === "cnn") return <CnnGraph resolved={resolved} />;
  if (sizes && sizes.length >= 2) return <FeedforwardGraph sizes={sizes} />;
  return <div className="network-empty">Configure an architecture to render it.</div>;
}

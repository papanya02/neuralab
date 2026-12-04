import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { cn, num } from "../lib/format";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  unit?: string;
  dashed?: boolean;
}

function ChartTooltip({
  active,
  payload,
  label,
  series,
}: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">Epoch {label}</div>
      {series.map((item: ChartSeries) => {
        const entry = payload.find((p: any) => p.dataKey === item.key);
        if (!entry || entry.value === null || entry.value === undefined) return null;
        return (
          <div className="chart-tooltip-row" key={item.key}>
            <span style={{ color: item.color }}>{item.label}</span>
            <span className="mono">
              {num(Number(entry.value), 3)}
              {item.unit ?? ""}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function MetricLineChart({
  data,
  series,
  height = 270,
  yUnit = "",
  xKey = "epoch",
  emptyLabel = "No metric data yet.",
  className,
}: {
  data: Array<Record<string, any>>;
  series: ChartSeries[];
  height?: number;
  yUnit?: string;
  xKey?: string;
  emptyLabel?: string;
  className?: string;
}) {
  if (!data.length) {
    return (
      <div className={cn("empty", className)} style={{ minHeight: height }}>
        <div className="empty-title">{emptyLabel}</div>
      </div>
    );
  }
  return (
    <div className={className}>
      <div className="chart-legend">
        {series.map((item) => (
          <span className="chart-legend-item" key={item.key}>
            <span className="chart-legend-dot" style={{ background: item.color }} />
            {item.label}
          </span>
        ))}
      </div>
      <div style={{ width: "100%", height }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 6, right: 18, bottom: 8, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey={xKey}
              tickLine={false}
              axisLine={{ stroke: "rgba(255,255,255,.08)" }}
              tick={{ fontSize: 10 }}
              allowDecimals={false}
            />
            <YAxis
              tickLine={false}
              axisLine={false}
              tick={{ fontSize: 10 }}
              tickFormatter={(value) => `${num(Number(value), 2)}${yUnit}`}
              width={54}
            />
            <Tooltip content={<ChartTooltip series={series} />} />
            {series.map((item) => (
              <Line
                key={item.key}
                type="monotone"
                dataKey={item.key}
                stroke={item.color}
                strokeWidth={2}
                dot={false}
                strokeDasharray={item.dashed ? "5 4" : undefined}
                connectNulls={false}
                activeDot={{ r: 3, strokeWidth: 0 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function HistogramChart({
  histogram,
  color = "#5eead4",
  height = 170,
}: {
  histogram: { bins: number[]; counts: number[] } | undefined;
  color?: string;
  height?: number;
}) {
  if (!histogram || !histogram.counts.length) {
    return <div className="empty" style={{ minHeight: height }}>No histogram data.</div>;
  }
  const data = histogram.counts.map((count, index) => ({
    bin: Number(
      (
        (histogram.bins[index] + histogram.bins[index + 1]) /
        2
      ).toPrecision(3),
    ),
    count,
  }));
  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -20 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="bin" tick={{ fontSize: 9 }} tickLine={false} axisLine={false} />
          <YAxis tick={{ fontSize: 9 }} tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={{
              background: "#0b1119",
              border: "1px solid #2a394a",
              borderRadius: 8,
              fontSize: 11,
            }}
            labelFormatter={(value) => `bin ${value}`}
          />
          <Bar dataKey="count" fill={color} radius={[2, 2, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Sparkline({
  values,
  color = "#5eead4",
  width = 92,
  height = 24,
}: {
  values: number[];
  color?: string;
  width?: number;
  height?: number;
}) {
  if (!values.length) return <span className="muted mono">—</span>;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const points = values
    .map((value, index) => {
      const x = (index / Math.max(1, values.length - 1)) * width;
      const y = height - ((value - min) / span) * (height - 3) - 1.5;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg width={width} height={height} aria-hidden="true">
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="1.6"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}

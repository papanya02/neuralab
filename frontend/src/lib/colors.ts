export const palette = [
  "#5eead4",
  "#60a5fa",
  "#a78bfa",
  "#f472b6",
  "#fbbf24",
  "#34d399",
  "#fb7185",
  "#38bdf8",
  "#c084fc",
  "#facc15",
];

export function seriesColor(index: number): string {
  return palette[index % palette.length];
}

function mix(a: number[], b: number[], t: number): string {
  const r = Math.round(a[0] + (b[0] - a[0]) * t);
  const g = Math.round(a[1] + (b[1] - a[1]) * t);
  const bl = Math.round(a[2] + (b[2] - a[2]) * t);
  return `rgb(${r}, ${g}, ${bl})`;
}

const NEG = [59, 130, 246];
const ZERO = [11, 15, 20];
const POS = [94, 234, 212];
const HOT = [251, 191, 36];

export function divergingColor(value: number, min: number, max: number): string {
  if (!Number.isFinite(value)) return "#111827";
  const bound = Math.max(Math.abs(min), Math.abs(max), 1e-12);
  const t = Math.max(-1, Math.min(1, value / bound));
  if (t < 0) return mix(ZERO, NEG, Math.abs(t));
  if (t < 0.7) return mix(ZERO, POS, t / 0.7);
  return mix(POS, HOT, (t - 0.7) / 0.3);
}

export function sequentialColor(value: number, min: number, max: number): string {
  if (!Number.isFinite(value)) return "#111827";
  const span = max - min || 1;
  const t = Math.max(0, Math.min(1, (value - min) / span));
  if (t < 0.6) return mix(ZERO, POS, t / 0.6);
  return mix(POS, HOT, (t - 0.6) / 0.4);
}

export function probabilityColor(value: number): string {
  return sequentialColor(value, 0, 1);
}

export function classColor(index: number): string {
  return palette[index % palette.length];
}

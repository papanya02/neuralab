import type { ReactNode } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Info,
  Loader2,
  ShieldCheck,
  X,
  XCircle,
} from "lucide-react";
import { cn } from "../lib/format";

export function Card({
  title,
  subtitle,
  actions,
  children,
  footer,
  className,
  padded = true,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <section className={cn("card", className)}>
      {(title || actions) && (
        <div className="card-header">
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {actions && <div className="row wrap">{actions}</div>}
        </div>
      )}
      <div className={padded ? "card-body" : undefined}>{children}</div>
      {footer && <div className="card-footer">{footer}</div>}
    </section>
  );
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow?: string;
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1 className="page-title">{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {actions && <div className="actions">{actions}</div>}
    </header>
  );
}

export function HeroMeta() {
  return (
    <div className="hero-meta">
      <span className="hero-meta-item">
        <ShieldCheck size={13} /> <strong>Source preserved</strong> in src/
      </span>
      <span className="hero-meta-item">
        <Cpu size={13} /> <strong>Python 2.7</strong> isolated runtime
      </span>
      <span className="hero-meta-item">
        <Activity size={13} /> <strong>SSE</strong> live progress
      </span>
      <span className="hero-meta-item">
        <Database size={13} /> <strong>SQLite</strong> experiment history
      </span>
    </div>
  );
}

export function PageHero({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <section className="hero">
      <div className="eyebrow">{eyebrow}</div>
      <h1 className="hero-title">{title}</h1>
      {description && <p className="hero-copy">{description}</p>}
      {actions && <div className="hero-actions">{actions}</div>}
      <HeroMeta />
    </section>
  );
}

const STATUS_MAP: Record<string, { label: string; className: string }> = {
  queued: { label: "Queued", className: "badge-blue" },
  running: { label: "Running", className: "badge-cyan" },
  completed: { label: "Completed", className: "badge-success" },
  failed: { label: "Failed", className: "badge-danger" },
  cancelled: { label: "Cancelled", className: "badge-warning" },
  integrated: { label: "Integrated", className: "badge-cyan" },
  verified: { label: "Verified", className: "badge-success" },
  blocked: { label: "Blocked", className: "badge-danger" },
  "in progress": { label: "In progress", className: "badge-warning" },
  "not started": { label: "Not started", className: "badge" },
  available: { label: "Available", className: "badge-success" },
  unavailable: { label: "Unavailable", className: "badge-danger" },
  network: { label: "network.py", className: "badge" },
  network2: { label: "network2.py", className: "badge-blue" },
  network3: { label: "network3.py", className: "badge-violet" },
};

export function StatusBadge({ status, label }: { status: string; label?: string }) {
  const config = STATUS_MAP[status] ?? { label: status, className: "badge" };
  return <span className={cn("badge", config.className)}>{label ?? config.label}</span>;
}

export function MetricCard({
  label,
  value,
  hint,
  icon,
  accent,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  icon?: ReactNode;
  accent?: string;
}) {
  return (
    <div className="card stat">
      <div className="stat-label" style={accent ? { color: accent } : undefined}>
        {icon}
        {label}
      </div>
      <div className="stat-value">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export function Notice({
  tone = "info",
  children,
  icon = true,
}: {
  tone?: "info" | "warning" | "danger" | "success";
  children: ReactNode;
  icon?: boolean;
}) {
  const Icon =
    tone === "warning"
      ? AlertTriangle
      : tone === "danger"
        ? XCircle
        : tone === "success"
          ? CheckCircle2
          : Info;
  return (
    <div className={cn("notice", tone)}>
      {icon && <Icon size={15} />}
      <div>{children}</div>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  children,
  action,
}: {
  icon?: ReactNode;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      {icon && <div className="empty-icon">{icon}</div>}
      <div className="empty-title">{title}</div>
      {children && <div className="empty-copy">{children}</div>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="loading">
      <Loader2 size={16} className="spinner" style={{ animation: "spin .8s linear infinite" }} />
      <span>{label}</span>
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <Notice tone="danger">
      <div className="row-between wrap">
        <span>{message}</span>
        {onRetry && (
          <button className="btn btn-sm" onClick={onRetry}>
            Retry
          </button>
        )}
      </div>
    </Notice>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  hint,
  disabled,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <input
        className="input mono"
        type="number"
        value={Number.isFinite(value) ? value : 0}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export function SelectField<T extends string>({
  label,
  value,
  onChange,
  options,
  hint,
  disabled,
}: {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: Array<{ value: T; label: string }>;
  hint?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <select
        className="select"
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value as T)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export function Toggle({
  label,
  checked,
  onChange,
  hint,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
  hint?: ReactNode;
}) {
  return (
    <label className="toggle" title={typeof hint === "string" ? hint : undefined}>
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span>{label}</span>
    </label>
  );
}

export function Tabs<T extends string>({
  value,
  onChange,
  tabs,
}: {
  value: T;
  onChange: (value: T) => void;
  tabs: Array<{ value: T; label: string }>;
}) {
  return (
    <div className="tabs">
      {tabs.map((tab) => (
        <button
          key={tab.value}
          className={cn("tab", value === tab.value && "active")}
          onClick={() => onChange(tab.value)}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

export function Modal({
  title,
  children,
  onClose,
  footer,
}: {
  title: ReactNode;
  children: ReactNode;
  onClose: () => void;
  footer?: ReactNode;
}) {
  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div className="modal" onMouseDown={(event) => event.stopPropagation()}>
        <div className="modal-header">
          <div className="card-title">{title}</div>
          <button className="btn btn-ghost btn-icon" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-footer">{footer}</div>}
      </div>
    </div>
  );
}

export function KeyValue({ items }: { items: Array<[string, ReactNode]> }) {
  return (
    <dl className="kv">
      {items.map(([key, value]) => (
        <div key={key} style={{ display: "contents" }}>
          <dt>{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

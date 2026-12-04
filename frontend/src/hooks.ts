import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, subscribeExperiment, type StreamEvent } from "./api/client";
import type { Experiment, ExperimentCreate, MetricRow } from "./types";

export function useApi<T>(loader: () => Promise<T>, deps: unknown[] = []) {
  const loaderRef = useRef(loader);
  loaderRef.current = loader;
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    loaderRef
      .current()
      .then((value) => {
        if (!cancelled) {
          setData(value);
          setError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, reloadKey]);

  const reload = useCallback(() => setReloadKey((value) => value + 1), []);
  return { data, error, loading, reload, setData };
}

export function useDebounced<T>(value: T, delay = 350): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delay);
    return () => window.clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

export function useExperimentStream(experimentId: string | null) {
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [events, setEvents] = useState<StreamEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async (id: string) => {
    try {
      const response = await api.getExperiment(id);
      setExperiment(response.experiment);
      setError(response.experiment.error ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    if (!experimentId) {
      setExperiment(null);
      setEvents([]);
      setError(null);
      return;
    }
    let active = true;
    setLoading(true);
    setEvents([]);
    refresh(experimentId).finally(() => {
      if (active) setLoading(false);
    });
    const close = subscribeExperiment(experimentId, (event) => {
      if (!active) return;
      setEvents((previous) => [...previous.slice(-299), event]);
      if (event.type === "epoch") {
        const metrics = event.payload.metrics as MetricRow | undefined;
        if (metrics) {
          setExperiment((previous) =>
            previous
              ? {
                  ...previous,
                  status: "running",
                  current_epoch: event.payload.epoch ?? previous.current_epoch,
                  total_epochs: event.payload.total_epochs ?? previous.total_epochs,
                  progress: event.payload.progress ?? previous.progress,
                  metrics: mergeMetric(previous.metrics || [], metrics),
                }
              : previous,
          );
        }
      } else if (event.type === "snapshot") {
        const snapshot = event.payload.experiment as Experiment | undefined;
        if (snapshot) {
          setExperiment(snapshot);
          setError(snapshot.error ?? null);
        }
      } else if (event.type === "error" || event.type === "failed") {
        setError(event.payload.message || "The Legacy worker reported an error.");
        void refresh(experimentId);
      } else if (["done", "cancelled", "model_registered"].includes(event.type)) {
        void refresh(experimentId);
      }
    });
    const interval = window.setInterval(() => {
      void refresh(experimentId);
    }, 3000);
    return () => {
      active = false;
      close();
      window.clearInterval(interval);
    };
  }, [experimentId, refresh]);

  const cancel = useCallback(async () => {
    if (!experiment) return;
    try {
      const response = await api.cancelExperiment(experiment.id);
      setExperiment(response.experiment);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [experiment]);

  return { experiment, events, error, loading, refresh, cancel };
}

function mergeMetric(rows: MetricRow[], incoming: MetricRow): MetricRow[] {
  const next = rows.filter((row) => row.epoch !== incoming.epoch);
  next.push(incoming);
  return next.sort((a, b) => a.epoch - b.epoch);
}

export function useExperimentRunner() {
  const [experiment, setExperiment] = useState<Experiment | null>(null);
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [events, setEvents] = useState<StreamEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);

  const refresh = useCallback(async (id: string) => {
    try {
      const response = await api.getExperiment(id);
      setExperiment(response.experiment);
      setMetrics(response.experiment.metrics || []);
      if (response.experiment.error) setError(response.experiment.error);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    if (!experiment) return;
    const id = experiment.id;
    const close = subscribeExperiment(
      id,
      (event) => {
        setEvents((previous) => [...previous.slice(-299), event]);
        if (event.type === "epoch") {
          const incoming = event.payload.metrics as MetricRow;
          if (incoming) {
            setMetrics((previous) => mergeMetric(previous, incoming));
            setExperiment((previous) =>
              previous
                ? {
                    ...previous,
                    status: "running",
                    current_epoch: event.payload.epoch ?? previous.current_epoch,
                    total_epochs: event.payload.total_epochs ?? previous.total_epochs,
                    progress: event.payload.progress ?? previous.progress,
                  }
                : previous,
            );
          }
        } else if (event.type === "snapshot") {
          const snapshot = event.payload.experiment as Experiment | undefined;
          if (snapshot) {
            setExperiment(snapshot);
            setMetrics(snapshot.metrics || []);
            if (snapshot.error) setError(snapshot.error);
          }
        } else if (event.type === "error" || event.type === "failed") {
          setError(event.payload.message || "The Legacy worker reported an error.");
          void refresh(id);
        } else if (event.type === "done") {
          void refresh(id);
        } else if (event.type === "cancelled") {
          void refresh(id);
        }
      },
      () => {
        // EventSource reconnects automatically; the polling fallback below
        // keeps the UI accurate if the stream is interrupted.
      },
    );

    const interval = window.setInterval(() => {
      void refresh(id);
    }, 2500);
    return () => {
      close();
      window.clearInterval(interval);
    };
  }, [experiment?.id, refresh]);

  const start = useCallback(async (config: ExperimentCreate) => {
    setStarting(true);
    setError(null);
    setValidationErrors([]);
    setEvents([]);
    setMetrics([]);
    try {
      const response = await api.createExperiment(config);
      setExperiment(response.experiment);
      setMetrics(response.experiment.metrics || []);
      return response;
    } catch (err) {
      if (err instanceof ApiError) {
        const payload = err.payload;
        const detail = payload?.detail;
        if (detail?.errors) setValidationErrors(detail.errors);
        setError(err.message);
      } else {
        setError(err instanceof Error ? err.message : String(err));
      }
      return null;
    } finally {
      setStarting(false);
    }
  }, []);

  const cancel = useCallback(async () => {
    if (!experiment) return;
    try {
      const response = await api.cancelExperiment(experiment.id);
      setExperiment(response.experiment);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [experiment]);

  const reset = useCallback(() => {
    setExperiment(null);
    setMetrics([]);
    setEvents([]);
    setError(null);
    setValidationErrors([]);
  }, []);

  return {
    experiment,
    metrics,
    events,
    error,
    validationErrors,
    starting,
    start,
    cancel,
    reset,
    refresh,
    setExperiment,
  };
}

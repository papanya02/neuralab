export type Implementation = "network" | "network2" | "network3";
export type Activation = "sigmoid" | "tanh" | "relu";
export type CostName = "cross_entropy" | "quadratic";
export type Initialization = "default" | "large";
export type LayerType = "conv" | "fc" | "softmax";

export interface LayerConfig {
  type: LayerType;
  filters?: number | null;
  in_channels?: number | null;
  filter_size?: number | null;
  pool_size?: number | null;
  n_in?: number | null;
  n_out?: number | null;
  activation: Activation;
  p_dropout: number;
}

export interface ArchitectureConfig {
  implementation: Implementation;
  sizes: number[];
  layers: LayerConfig[];
  activation: Activation;
  cost: CostName;
  initialization: Initialization;
}

export interface DatasetConfig {
  name: "mnist";
  train_limit: number | null;
  validation_limit: number | null;
  test_limit: number | null;
}

export interface TrainingConfig {
  epochs: number;
  mini_batch_size: number;
  eta: number;
  lmbda: number;
  monitor_training_cost: boolean;
  monitor_training_accuracy: boolean;
  monitor_evaluation_cost: boolean;
  monitor_evaluation_accuracy: boolean;
  checkpoint_every: number;
}

export interface ExperimentCreate {
  name: string;
  architecture: ArchitectureConfig;
  dataset: DatasetConfig;
  training: TrainingConfig;
  seed: number;
}

export interface MetricRow {
  epoch: number;
  duration?: number;
  training_cost?: number;
  evaluation_cost?: number;
  training_accuracy?: number;
  evaluation_accuracy?: number;
  test_accuracy?: number;
  [key: string]: number | string | undefined;
}

export interface Experiment {
  id: string;
  name: string;
  implementation: Implementation;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  config: {
    architecture: ArchitectureConfig;
    dataset: DatasetConfig;
    training: TrainingConfig;
    seed: number;
    resolved?: ResolvedArchitecture;
  };
  metrics: MetricRow[];
  summary: Record<string, any> | null;
  error: string | null;
  model_id: string | null;
  progress: number;
  current_epoch: number;
  total_epochs: number;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface Model {
  id: string;
  name: string;
  implementation: Implementation;
  architecture: ArchitectureConfig;
  metadata: Record<string, any>;
  artifact_path: string;
  source_experiment_id: string | null;
  format: string;
  size_bytes: number;
  created_at: string;
}

export interface ResolvedLayer {
  index: number;
  name: string;
  type: string;
  neurons?: number;
  filters?: number;
  in_channels?: number;
  filter_size?: number;
  pool_size?: number;
  activation?: Activation;
  p_dropout?: number;
  n_in?: number;
  n_out?: number;
  input_shape?: number[];
  output_shape?: number[];
  parameters?: number;
}

export interface ResolvedArchitecture {
  kind: "feedforward" | "cnn";
  implementation: Implementation;
  layers: ResolvedLayer[];
  sizes?: number[];
  input_dim?: number;
  output_dim?: number;
  parameter_count: number;
  weight_shapes?: number[][];
  dataset?: Record<string, number>;
  metrics_available?: Record<string, any>;
  activation?: string;
  cost?: string;
  initialization?: string;
}

export interface ValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  resolved: ResolvedArchitecture;
}

export interface DatasetSplitSummary {
  count: number;
  image_shape: number[];
  input_dim: number;
  labels: number[];
  pixel_min: number;
  pixel_max: number;
  pixel_mean: number;
}

export interface DatasetSummary {
  name: string;
  source: string;
  description: string;
  splits: Record<"training" | "validation" | "test", DatasetSplitSummary>;
  classes: number;
  preprocessing: string;
}

export interface DigitSample {
  index: number;
  label: number;
  image: number[][];
}

export interface DatasetSamples {
  split: string;
  offset: number;
  limit: number;
  total: number;
  samples: DigitSample[];
}

export interface Preset {
  id: string;
  name: string;
  implementation: Implementation;
  architecture: ArchitectureConfig;
  note: string;
}

export interface SavedArchitecture {
  id: string;
  name: string;
  implementation: Implementation;
  config: ArchitectureConfig;
  created_at: string;
  updated_at: string;
}

export interface LegacyStatus {
  runtime: Record<string, any>;
  modules: Record<string, { path: string; available: boolean }>;
  cnn: Record<string, any>;
  service: Record<string, any>;
  service_available: boolean;
}

export interface WeightStats {
  shape: number[];
  count: number;
  min: number;
  max: number;
  mean: number;
  std: number;
  norm: number;
  abs_mean: number;
  sparsity: number;
}

export interface LayerOverview {
  index: number;
  name?: string;
  type?: string;
  weight_shape?: number[];
  bias_shape?: number[];
  weight_stats?: WeightStats;
  bias_stats?: WeightStats;
  weight_histogram?: { bins: number[]; counts: number[] };
  bias_histogram?: { bins: number[]; counts: number[] };
  weights?: number[][] | number[];
  biases?: number[][];
  config?: LayerConfig;
  filters?: number[][][][];
  filter_stats?: WeightStats;
  filter_histogram?: { bins: number[]; counts: number[] };
}

export interface Overview {
  kind: "feedforward" | "cnn";
  implementation: Implementation;
  sizes?: number[];
  num_layers?: number;
  parameter_count: number;
  layers: LayerOverview[];
  activation?: string;
  cost?: string;
  architecture?: Record<string, any>;
}

export interface ActivationRecord {
  index: number;
  name: string;
  shape: number[];
  values?: number[] | null;
  stats?: WeightStats;
}

export interface GradientRecord {
  index: number;
  weight_gradient_stats: WeightStats;
  bias_gradient_stats: WeightStats;
  weight_gradient_histogram: { bins: number[]; counts: number[] };
  bias_gradient_histogram: { bins: number[]; counts: number[] };
  weight_gradients?: number[][];
  bias_gradients?: number[][];
}

export interface Prediction {
  predicted: number;
  actual: number;
  correct: boolean;
  output?: number[];
  probabilities?: number[] | null;
  scores?: number[];
}

export interface Inspection {
  kind: "feedforward" | "cnn";
  implementation: Implementation;
  sample: {
    split: string;
    index: number;
    label: number;
    image: number[][];
  };
  prediction: Prediction;
  overview?: Overview;
  activations?: ActivationRecord[];
  gradients?: GradientRecord[];
  layers?: any[];
  architecture?: Record<string, any>;
  training?: Record<string, any>;
  metrics?: MetricRow[];
  gradient_source?: string | null;
  gradient_error?: string | null;
}

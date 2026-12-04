import type {
  ArchitectureConfig,
  DatasetConfig,
  ExperimentCreate,
  Implementation,
  LayerConfig,
  TrainingConfig,
} from "../types";

export const INPUT_DIM = 784;
export const CLASSES = 10;
export const IMAGE_SIZE = 28;

export function defaultTraining(): TrainingConfig {
  return {
    epochs: 3,
    mini_batch_size: 10,
    eta: 0.5,
    lmbda: 0.0,
    monitor_training_cost: true,
    monitor_training_accuracy: true,
    monitor_evaluation_cost: true,
    monitor_evaluation_accuracy: true,
    checkpoint_every: 0,
  };
}

export function defaultDataset(): DatasetConfig {
  return {
    name: "mnist",
    train_limit: 1000,
    validation_limit: 500,
    test_limit: 500,
  };
}

export function defaultArchitecture(implementation: Implementation = "network2"): ArchitectureConfig {
  if (implementation === "network3") {
    return {
      implementation: "network3",
      sizes: [],
      activation: "sigmoid",
      cost: "cross_entropy",
      initialization: "default",
      layers: [
        {
          type: "conv",
          filters: 4,
          in_channels: 1,
          filter_size: 5,
          pool_size: 2,
          activation: "sigmoid",
          p_dropout: 0,
        },
        {
          type: "fc",
          n_in: 4 * 12 * 12,
          n_out: 30,
          activation: "sigmoid",
          p_dropout: 0,
        },
        {
          type: "softmax",
          n_in: 30,
          n_out: 10,
          activation: "sigmoid",
          p_dropout: 0,
        },
      ],
    };
  }
  return {
    implementation,
    sizes: implementation === "network" ? [784, 30, 10] : [784, 30, 10],
    layers: [],
    activation: "sigmoid",
    cost: implementation === "network" ? "quadratic" : "cross_entropy",
    initialization: "default",
  };
}

export function defaultExperimentConfig(
  implementation: Implementation = "network2",
): ExperimentCreate {
  return {
    name: "MNIST baseline",
    architecture: defaultArchitecture(implementation),
    dataset: defaultDataset(),
    training: defaultTraining(),
    seed: 42,
  };
}

export interface CnnShape {
  channels: number;
  height: number;
  width: number;
}

export interface ResolvedCnnLayer extends LayerConfig {
  inputShape: CnnShape;
  outputShape: CnnShape;
  flattened: number;
  parameters: number;
}

export function resolveCnnLayers(layers: LayerConfig[]): ResolvedCnnLayer[] {
  let channels = 1;
  let height = IMAGE_SIZE;
  let width = IMAGE_SIZE;
  return layers.map((layer) => {
    const inputShape = { channels, height, width };
    if (layer.type === "conv") {
      const filters = layer.filters ?? 1;
      const filterSize = layer.filter_size ?? 5;
      const pool = layer.pool_size ?? 2;
      const convH = height - filterSize + 1;
      const convW = width - filterSize + 1;
      const outH = Math.max(0, Math.floor(convH / pool));
      const outW = Math.max(0, Math.floor(convW / pool));
      const parameters = filters * (layer.in_channels ?? channels) * filterSize * filterSize + filters;
      channels = filters;
      height = outH;
      width = outW;
      return {
        ...layer,
        in_channels: layer.in_channels ?? inputShape.channels,
        inputShape,
        outputShape: { channels, height, width },
        flattened: channels * height * width,
        parameters,
      };
    }
    const nIn = channels * height * width;
    const nOut = layer.type === "softmax" ? CLASSES : layer.n_out ?? 10;
    const parameters = nIn * nOut + nOut;
    const resolved: ResolvedCnnLayer = {
      ...layer,
      n_in: nIn,
      n_out: nOut,
      inputShape,
      outputShape: { channels: 1, height: 1, width: nOut },
      flattened: nOut,
      parameters,
    };
    channels = 1;
    height = 1;
    width = nOut;
    return resolved;
  });
}

/**
 * Keep derived dimensions in sync with the editable convolutional stack.
 * The backend still validates every configuration independently.
 */
export function normalizeCnnLayers(layers: LayerConfig[]): LayerConfig[] {
  const resolved = resolveCnnLayers(layers);
  return layers.map((layer, index) => {
    const shape = resolved[index];
    if (layer.type === "conv") {
      return { ...layer, in_channels: shape.inputShape.channels };
    }
    const inputFlattened =
      shape.inputShape.channels * shape.inputShape.height * shape.inputShape.width;
    return {
      ...layer,
      n_in: inputFlattened,
      n_out: layer.type === "softmax" ? CLASSES : layer.n_out,
    };
  });
}

export function layerLabel(layer: LayerConfig, index: number): string {
  if (layer.type === "conv") {
    return `Conv+Pool ${index + 1} · ${layer.filters ?? "?"}×${layer.filter_size ?? "?"} filters`;
  }
  if (layer.type === "fc") {
    return `Fully connected ${index + 1} · ${layer.n_out ?? "?"} units`;
  }
  return "Softmax output · 10 classes";
}

export function parameterCount(architecture: ArchitectureConfig): number {
  if (architecture.implementation === "network3") {
    return resolveCnnLayers(architecture.layers).reduce(
      (sum, layer) => sum + layer.parameters,
      0,
    );
  }
  const sizes = architecture.sizes;
  let total = 0;
  for (let index = 0; index < sizes.length - 1; index += 1) {
    total += sizes[index] * sizes[index + 1] + sizes[index + 1];
  }
  return total;
}

export function cloneArchitecture(architecture: ArchitectureConfig): ArchitectureConfig {
  return JSON.parse(JSON.stringify(architecture)) as ArchitectureConfig;
}

export function subsetLabel(limit: number | null): string {
  return limit === null ? "full split" : limit.toLocaleString();
}

export function estimateTrainingSeconds(config: ExperimentCreate): number {
  const { architecture, dataset, training } = config;
  const train = dataset.train_limit ?? 50000;
  const batches = Math.ceil(train / training.mini_batch_size);
  if (architecture.implementation === "network3") {
    // Measured on the bundled pure-Python Theano VM: roughly 50 ms/image
    // for the small architectures exposed in the UI. This is an estimate only.
    return train * training.epochs * 0.05 + 4;
  }
  const params = parameterCount(architecture);
  const perImage = params / 1_500_000;
  return Math.max(0.1, train * training.epochs * perImage);
}

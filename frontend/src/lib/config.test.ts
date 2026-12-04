import { describe, expect, it } from "vitest";
import {
  defaultArchitecture,
  defaultExperimentConfig,
  normalizeCnnLayers,
  parameterCount,
  resolveCnnLayers,
} from "./config";

describe("architecture configuration helpers", () => {
  it("builds a valid default feedforward architecture", () => {
    const architecture = defaultArchitecture("network2");
    expect(architecture.implementation).toBe("network2");
    expect(architecture.sizes).toEqual([784, 30, 10]);
    expect(architecture.cost).toBe("cross_entropy");
  });

  it("builds a default CNN with conv, fully connected and softmax layers", () => {
    const architecture = defaultArchitecture("network3");
    expect(architecture.layers.map((layer) => layer.type)).toEqual(["conv", "fc", "softmax"]);
  });

  it("counts feedforward parameters exactly", () => {
    const architecture = defaultArchitecture("network2");
    expect(parameterCount(architecture)).toBe(784 * 30 + 30 + 30 * 10 + 10);
  });

  it("resolves CNN dimensions through convolution and pooling", () => {
    const layers = defaultArchitecture("network3").layers;
    const resolved = resolveCnnLayers(layers);
    expect(resolved[0].outputShape).toEqual({ channels: 4, height: 12, width: 12 });
    expect(resolved[0].flattened).toBe(4 * 12 * 12);
    expect(resolved[1].outputShape.width).toBe(30);
    expect(resolved[2].outputShape.width).toBe(10);
  });

  it("counts CNN parameters consistently with the resolved shapes", () => {
    const architecture = defaultArchitecture("network3");
    const expected =
      4 * 1 * 5 * 5 + 4 +
      4 * 12 * 12 * 30 + 30 +
      30 * 10 + 10;
    expect(parameterCount(architecture)).toBe(expected);
  });

  it("keeps derived CNN inputs in sync", () => {
    const architecture = defaultArchitecture("network3");
    const normalized = normalizeCnnLayers(architecture.layers);
    expect(normalized[1].n_in).toBe(4 * 12 * 12);
    expect(normalized[2].n_in).toBe(30);
  });

  it("returns an experiment configuration with a bounded subset", () => {
    const config = defaultExperimentConfig("network2");
    expect(config.dataset.name).toBe("mnist");
    expect(config.dataset.train_limit).toBe(1000);
    expect(config.training.epochs).toBeGreaterThan(0);
  });
});

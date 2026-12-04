import { describe, expect, it } from "vitest";
import { bytes, cn, duration, flatten, int, matrixShape, num, pct, titleCase } from "./format";

describe("format helpers", () => {
  it("formats percentages and handles missing values", () => {
    expect(pct(0.9234)).toBe("92.3%");
    expect(pct(0.5, 0)).toBe("50%");
    expect(pct(null)).toBe("—");
    expect(pct(Number.NaN)).toBe("—");
  });

  it("formats integers with separators", () => {
    expect(int(1234567)).toMatch(/1.?234.?567/);
    expect(int(undefined)).toBe("—");
  });

  it("formats durations across units", () => {
    expect(duration(0.25)).toBe("250 ms");
    expect(duration(12.34)).toBe("12.3 s");
    expect(duration(75)).toBe("1m 15s");
    expect(duration(3720)).toBe("1h 2m");
  });

  it("formats byte sizes", () => {
    expect(bytes(512)).toBe("512 B");
    expect(bytes(2048)).toBe("2.0 KB");
    expect(bytes(3 * 1024 * 1024)).toBe("3.0 MB");
  });

  it("compacts small and large numbers", () => {
    expect(num(0.00001)).toMatch(/e-/);
    expect(num(12.5)).toBe("12.5");
    expect(num(1_500_000)).toMatch(/e\+/);
  });

  it("joins truthy class names", () => {
    expect(cn("a", false, "b", null, undefined)).toBe("a b");
  });

  it("flattens matrices and reports shape", () => {
    expect(flatten([[1, 2], [3, 4]])).toEqual([1, 2, 3, 4]);
    expect(flatten([1, 2, 3])).toEqual([1, 2, 3]);
    expect(matrixShape([[1, 2, 3], [4, 5, 6]])).toEqual([2, 3]);
    expect(matrixShape([1, 2, 3])).toEqual([1, 3]);
  });

  it("title-cases identifiers", () => {
    expect(titleCase("cross_entropy")).toBe("Cross Entropy");
  });
});

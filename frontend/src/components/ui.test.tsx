import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { KeyValue, Notice, StatusBadge } from "./ui";

describe("UI primitives", () => {
  it("renders a status badge with the mapped label", () => {
    render(<StatusBadge status="completed" />);
    expect(screen.getByText(/completed/i)).toBeInTheDocument();
  });

  it("renders a custom badge label", () => {
    render(<StatusBadge status="running" label="In progress" />);
    expect(screen.getByText("In progress")).toBeInTheDocument();
  });

  it("renders a notice with its content", () => {
    render(<Notice tone="warning">Training loss is unavailable.</Notice>);
    expect(screen.getByText("Training loss is unavailable.")).toBeInTheDocument();
  });

  it("renders key/value rows", () => {
    render(
      <KeyValue
        items={[
          ["Engine", "network2.py"],
          ["Activation", "sigmoid"],
        ]}
      />,
    );
    expect(screen.getByText("Engine")).toBeInTheDocument();
    expect(screen.getByText("network2.py")).toBeInTheDocument();
  });
});

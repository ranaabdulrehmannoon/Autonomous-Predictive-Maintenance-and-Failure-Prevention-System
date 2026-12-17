import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ConfirmAction } from "@/components/confirm";
import { EmptyState, ErrorState } from "@/components/states";
import { PriorityBadge, RiskBadge, SeverityBadge, TicketStatusBadge } from "@/components/status";
import { Cpu } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { LiveStore } from "@/lib/live-store";

describe("status badges", () => {
  it("always pair colour with a text label", () => {
    render(
      <>
        <RiskBadge risk="critical" />
        <RiskBadge risk={null} />
        <SeverityBadge severity="warning" />
        <PriorityBadge priority="high" />
        <TicketStatusBadge status="in_progress" />
      </>,
    );
    for (const label of ["Critical", "Not assessed", "Warning", "High", "In progress"]) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
  });
});

describe("states", () => {
  it("shows the server message and request id on errors, with a retry", async () => {
    const retry = vi.fn();
    render(<ErrorState error={new ApiError(503, "service_unavailable", "The database is unavailable.", null, "req-42")} onRetry={retry} />);

    expect(screen.getByRole("alert")).toHaveTextContent("The database is unavailable.");
    expect(screen.getByText("Request req-42")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /try again/i }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("renders an empty state with its call to action", () => {
    render(<EmptyState icon={Cpu} title="No machines" description="Register one." action={<button type="button">Register</button>} />);
    expect(screen.getByText("No machines")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Register" })).toBeInTheDocument();
  });
});

describe("ConfirmAction", () => {
  it("runs the action only after confirmation and closes when it succeeds", async () => {
    const action = vi.fn().mockResolvedValue(undefined);
    render(<ConfirmAction trigger={<button type="button">Deactivate</button>} title="Deactivate CNC-1?" description="History is kept." confirmLabel="Yes, deactivate" destructive onConfirm={action} />);

    await userEvent.click(screen.getByRole("button", { name: "Deactivate" }));
    expect(screen.getByRole("alertdialog")).toHaveTextContent("History is kept.");
    expect(action).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole("button", { name: "Yes, deactivate" }));
    expect(action).toHaveBeenCalledOnce();
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  });

  it("stays open when the action fails, so the user can retry", async () => {
    const action = vi.fn().mockRejectedValue(new Error("failed"));
    render(<ConfirmAction trigger={<button type="button">Delete</button>} title="Sure?" description="x" confirmLabel="Confirm" onConfirm={action} />);

    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    await userEvent.click(screen.getByRole("button", { name: "Confirm" }));

    expect(action).toHaveBeenCalledOnce();
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();
  });

  it("does nothing when cancelled", async () => {
    const action = vi.fn();
    render(<ConfirmAction trigger={<button type="button">Stop</button>} title="Stop?" description="x" confirmLabel="Stop it" onConfirm={action} />);
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(action).not.toHaveBeenCalled();
  });
});

describe("LiveStore", () => {
  it("keeps a bounded buffer per machine and notifies only that machine's subscribers", () => {
    const store = new LiveStore();
    const machineOne = vi.fn();
    const machineTwo = vi.fn();
    store.readingsFor(1).subscribe(machineOne);
    store.readingsFor(2).subscribe(machineTwo);

    for (let id = 1; id <= 650; id += 1) {
      store.addReading({ type: "reading", machine_id: 1, machine: "M-1", reading_id: id, recorded_at: "", cycle: null, source: "simulated", values: {}, risk_level: null, inference: null });
    }

    expect(store.readingsFor(1).get()).toHaveLength(600);
    expect(store.readingsFor(1).get()[0].reading_id).toBe(51);
    expect(machineOne).toHaveBeenCalledTimes(650);
    expect(machineTwo).not.toHaveBeenCalled();
    expect(store.latest.get().get(1)?.reading_id).toBe(650);
  });
});

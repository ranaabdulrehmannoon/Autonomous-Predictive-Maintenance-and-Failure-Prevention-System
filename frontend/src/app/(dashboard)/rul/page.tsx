"use client";

import { Hourglass, Target } from "lucide-react";
import { useMemo, useState } from "react";

import { ComparisonChart, TimeSeriesChart } from "@/components/charts";
import { ALL, MachineSelect } from "@/components/filters";
import { InfoTip, PageHeader, Pagination, Section, StatCard, Timestamp } from "@/components/layout";
import { ActiveModels, MachineLink, useMachineLookup } from "@/components/models";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { RiskBadge } from "@/components/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useRulAccuracy, useRulPredictions } from "@/lib/api/hooks";
import type { RulPrediction } from "@/lib/api/types";
import { formatInteger, formatNumber, humanize } from "@/lib/format";

const PAGE_SIZE = 20;

export default function RulPage() {
  const lookup = useMachineLookup();
  const engines = [...lookup.values()].filter((m) => m.machine_type.monitoring_profile === "cmapss_engine");
  const [machine, setMachine] = useState(ALL);
  const [page, setPage] = useState(1);
  const machineId = machine === ALL ? undefined : Number(machine);

  const recent = useRulPredictions({ machine_id: machineId, page_size: 100, sort: "-created_at" });
  const history = useRulPredictions({ machine_id: machineId, page, page_size: PAGE_SIZE });
  const latestPerEngine = useMemo(() => {
    const seen = new Map<number, RulPrediction>();
    for (const item of recent.data?.items ?? []) if (!seen.has(item.machine_id)) seen.set(item.machine_id, item);
    return [...seen.values()].sort((a, b) => a.predicted_rul_cycles - b.predicted_rul_cycles);
  }, [recent.data]);
  const lowest = latestPerEngine[0];

  return (
    <>
      <PageHeader
        title="Remaining useful life"
        description="Operating cycles each turbofan engine has left before failure, estimated by the C-MAPSS models from its full cycle history."
        actions={<MachineSelect value={machine} onChange={(value) => { setMachine(value); setPage(1); }} machines={engines} label="Engine" />}
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Engines" icon={Hourglass} value={formatInteger(engines.length)} footer={`${formatInteger(latestPerEngine.length)} with an estimate`} />
        <StatCard
          label="Lowest RUL"
          value={lowest ? `${formatNumber(lowest.predicted_rul_cycles, 0)} cycles` : "—"}
          loading={recent.isLoading}
          footer={lowest ? lookup.get(lowest.machine_id)?.asset_tag : "No estimates yet"}
          hint="The engine closest to failure among the latest estimates."
        />
        <StatCard label="RUL estimates" value={formatInteger(history.data?.total)} loading={history.isLoading} footer={machineId ? "For this engine" : "All engines"} />
        <AccuracyStat machineId={machineId} />
      </div>

      <div className="grid items-start gap-4 xl:grid-cols-3">
        <Section title="Current estimates" description="Latest prediction per engine, closest to failure first" className="xl:col-span-2">
          {recent.isLoading ? (
            <LoadingRows rows={4} />
          ) : recent.isError ? (
            <ErrorState error={recent.error} onRetry={() => recent.refetch()} />
          ) : !latestPerEngine.length ? (
            <EmptyState
              icon={Hourglass}
              title="No RUL estimates yet"
              description="Estimates are made once an engine has enough cycles for the model's input window. Replay a C-MAPSS engine with the simulator (--engines 1) to see them."
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Engine</TableHead>
                  <TableHead className="text-right">Predicted RUL</TableHead>
                  <TableHead className="hidden text-right sm:table-cell">Cycles observed</TableHead>
                  <TableHead>Risk</TableHead>
                  <TableHead className="pr-4 text-right">Estimated</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {latestPerEngine.map((item) => (
                  <TableRow key={item.id}>
                    <TableCell className="pl-4">
                      <MachineLink id={item.machine_id} lookup={lookup} />
                    </TableCell>
                    <TableCell className="tabular text-right font-medium">
                      {formatNumber(item.predicted_rul_cycles, 0)}
                      <span className="text-xs font-normal text-muted-foreground"> / cap {item.rul_upper_cap}</span>
                    </TableCell>
                    <TableCell className="tabular hidden text-right sm:table-cell">{formatInteger(item.observed_cycles)}</TableCell>
                    <TableCell>
                      <RiskBadge risk={item.risk_level} size="xs" />
                    </TableCell>
                    <TableCell className="pr-4 text-right text-xs">
                      <Timestamp value={item.created_at} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </Section>
        <ActiveModels taskPrefix="cmapss" title="Model information" />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <DegradationTrend machineId={machineId} items={recent.data?.items ?? []} loading={recent.isLoading} engineName={machineId ? lookup.get(machineId)?.asset_tag : undefined} />
        <ActualVersusPredicted machineId={machineId} />
      </div>

      <Section title="RUL history" description="Every estimate, newest first">
        {history.isLoading ? (
          <LoadingRows />
        ) : history.isError ? (
          <ErrorState error={history.error} onRetry={() => history.refetch()} />
        ) : !history.data?.items.length ? (
          <EmptyState icon={Hourglass} title="No estimates" />
        ) : (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Time</TableHead>
                    <TableHead>Engine</TableHead>
                    <TableHead className="text-right">Cycles observed</TableHead>
                    <TableHead className="text-right">Predicted RUL</TableHead>
                    <TableHead>Risk</TableHead>
                    <TableHead className="pr-4">Model</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {history.data.items.map((item) => (
                    <TableRow key={item.id}>
                      <TableCell className="pl-4 text-xs">
                        <Timestamp value={item.created_at} />
                      </TableCell>
                      <TableCell>
                        <MachineLink id={item.machine_id} lookup={lookup} />
                      </TableCell>
                      <TableCell className="tabular text-right">{formatInteger(item.observed_cycles)}</TableCell>
                      <TableCell className="tabular text-right font-medium">{formatNumber(item.predicted_rul_cycles, 1)}</TableCell>
                      <TableCell>
                        <RiskBadge risk={item.risk_level} size="xs" />
                      </TableCell>
                      <TableCell className="pr-4 text-xs text-muted-foreground">
                        {humanize(item.model_family)} · {item.subset}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            <Pagination page={page} pages={history.data.pages} total={history.data.total} pageSize={PAGE_SIZE} onPage={setPage} fetching={history.isFetching} />
          </>
        )}
      </Section>
    </>
  );
}

function AccuracyStat({ machineId }: { machineId: number | undefined }) {
  const accuracy = useRulAccuracy(machineId).data;
  return (
    <StatCard
      label="Error against ground truth"
      icon={Target}
      value={accuracy?.summary ? `${formatNumber(Number(accuracy.summary.mae), 1)} cycles` : "—"}
      footer={accuracy?.summary ? `MAE over ${formatInteger(Number(accuracy.summary.count))} estimates` : "No ground truth available"}
      hint="Mean absolute error against the true RUL, which is known only for replayed run-to-failure engines."
    />
  );
}

function DegradationTrend({ machineId, items, loading, engineName }: { machineId: number | undefined; items: RulPrediction[]; loading: boolean; engineName?: string }) {
  if (machineId === undefined) {
    return (
      <Section title="Degradation trend" description="Choose an engine to see how its estimated RUL falls with wear">
        <EmptyState icon={Hourglass} title="Select an engine" description="Use the engine selector at the top of the page." />
      </Section>
    );
  }
  const data = [...items]
    .sort((a, b) => a.observed_cycles - b.observed_cycles)
    .map((item) => ({ t: item.observed_cycles, rul: item.predicted_rul_cycles }));
  return (
    <Section
      title={
        <span className="flex items-center gap-1.5">
          Degradation trend
          <InfoTip>Predicted RUL at each estimate, by how many cycles the engine had run. A falling line is the engine wearing towards failure.</InfoTip>
        </span>
      }
      description={engineName ? `${engineName}, latest 100 estimates` : undefined}
      contentClassName="p-3"
    >
      {loading ? (
        <LoadingBlock className="h-56" />
      ) : !data.length ? (
        <EmptyState icon={Hourglass} title="No estimates for this engine" />
      ) : (
        <TimeSeriesChart
          ariaLabel="Predicted remaining useful life by cycles observed"
          data={data}
          series={[{ key: "rul", label: "Predicted RUL" }]}
          unit="cycles"
          digits={0}
          domain={[0, "auto"]}
          xKind="number"
          xLabel="Cycle"
        />
      )}
    </Section>
  );
}

function ActualVersusPredicted({ machineId }: { machineId: number | undefined }) {
  const accuracy = useRulAccuracy(machineId);
  const data = useMemo(() => {
    const points = accuracy.data?.points ?? [];
    // Several engines share the x axis only when one is selected; otherwise show the first engine with ground truth.
    const engine = machineId ?? points[0]?.machine_id;
    return points
      .filter((point) => point.machine_id === engine)
      .map((point) => ({ x: point.observed_cycles, predicted: point.predicted_rul_cycles, actual: point.true_rul_capped }));
  }, [accuracy.data, machineId]);
  const shownEngine = accuracy.data?.points.find((point) => point.machine_id === (machineId ?? accuracy.data?.points[0]?.machine_id))?.asset_tag;

  return (
    <Section
      title="Actual versus predicted"
      description={shownEngine ? `${shownEngine}: true RUL (capped at the model's target cap) against each estimate` : "Where the true RUL is known"}
      contentClassName="p-3"
    >
      {accuracy.isLoading ? (
        <LoadingBlock className="h-56" />
      ) : accuracy.isError ? (
        <ErrorState error={accuracy.error} onRetry={() => accuracy.refetch()} />
      ) : !data.length ? (
        <EmptyState
          icon={Target}
          title="No ground truth for this selection"
          description="The true remaining life is known only for C-MAPSS training engines replayed to failure. Live machines have no ground truth until they actually fail."
        />
      ) : (
        <div className="space-y-2">
          <ComparisonChart ariaLabel="True and predicted remaining useful life by cycle" data={data} xLabel="Cycle" />
          {accuracy.data?.summary ? (
            <p className="tabular px-1 text-xs text-muted-foreground">
              MAE {formatNumber(Number(accuracy.data.summary.mae), 1)} · RMSE {formatNumber(Number(accuracy.data.summary.rmse), 1)} · mean error{" "}
              {formatNumber(Number(accuracy.data.summary.mean_error), 1)} cycles over {formatInteger(Number(accuracy.data.summary.count))} estimates
              {machineId ? "" : " (all engines with ground truth)"}.
            </p>
          ) : null}
        </div>
      )}
    </Section>
  );
}

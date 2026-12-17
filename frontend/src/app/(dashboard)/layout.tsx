import { Suspense } from "react";

import { DashboardShell, ShellFallback } from "@/components/shell/dashboard-shell";

/**
 * The dashboard is rendered in the browser: data needs the user's token,
 * which only the browser holds. The prerendered shell is the loading state;
 * the authenticated UI streams in inside the Suspense boundary.
 */
export default function DashboardLayout({ children }: LayoutProps<"/">) {
  return (
    <Suspense fallback={<ShellFallback />}>
      <DashboardShell>{children}</DashboardShell>
    </Suspense>
  );
}

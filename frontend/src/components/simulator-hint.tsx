"use client";

import { Check, Copy, Terminal } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { useAuth } from "@/lib/auth";

/** How to feed the system with simulated machines, with a copyable command. */
export function SimulatorHint() {
  const { user } = useAuth();
  const [copied, setCopied] = useState(false);
  const command = `uv run predmaint-api simulate --email ${user?.email ?? "you@example.com"} --machines 3 --engines 1 --interval 1`;

  async function copy() {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="w-full max-w-2xl space-y-2 text-left">
      <p className="text-sm text-muted-foreground">
        Start the simulator from the repository root. It registers simulated machines, streams their readings to the
        API over WebSockets and labels every reading as simulated. Your account needs the engineer or admin role.
      </p>
      <div className="flex items-center gap-2 rounded-md border border-border bg-muted/40 py-1.5 pr-1.5 pl-3">
        <Terminal aria-hidden className="size-4 shrink-0 text-muted-foreground" />
        <code className="min-w-0 flex-1 overflow-x-auto font-mono text-xs whitespace-nowrap">{command}</code>
        <Button variant="ghost" size="icon-sm" onClick={copy} aria-label={copied ? "Copied" : "Copy command"}>
          {copied ? <Check aria-hidden /> : <Copy aria-hidden />}
        </Button>
      </div>
    </div>
  );
}

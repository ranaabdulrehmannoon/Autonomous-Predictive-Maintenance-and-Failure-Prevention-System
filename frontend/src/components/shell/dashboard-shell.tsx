"use client";

import { Loader2 } from "lucide-react";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";

import { AppHeader } from "@/components/shell/header";
import { AppSidebar } from "@/components/shell/app-sidebar";
import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar";
import { useAuth } from "@/lib/auth";
import { LiveProvider } from "@/lib/live";

export function ShellFallback() {
  return (
    <div className="flex min-h-dvh items-center justify-center" aria-busy="true">
      <Loader2 aria-hidden className="size-5 animate-spin text-muted-foreground" />
      <span className="sr-only">Loading</span>
    </div>
  );
}

/**
 * Everything behind sign-in. Without a session the user is sent to the login
 * page with a return path; nothing below renders or requests data until then.
 */
export function DashboardShell({ children }: { children: React.ReactNode }) {
  const { user, ready, endReason } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  useEffect(() => {
    if (!ready || user) return;
    const next = `next=${encodeURIComponent(pathname)}`;
    if (endReason === "logout") router.replace("/login");
    else if (endReason) router.replace(`/login?reason=${endReason}&${next}`);
    else router.replace(`/login?${next}`);
  }, [ready, user, endReason, pathname, router]);

  if (!ready || !user) return <ShellFallback />;

  return (
    <LiveProvider>
      <SidebarProvider>
        <AppSidebar />
        <SidebarInset className="min-w-0">
          <AppHeader />
          <main id="content" className="mx-auto w-full max-w-[1600px] flex-1 space-y-6 p-4 sm:p-6">
            {children}
          </main>
        </SidebarInset>
      </SidebarProvider>
    </LiveProvider>
  );
}

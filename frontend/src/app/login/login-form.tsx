"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Activity, Loader2 } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Field, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { errorMessage } from "@/lib/api/client";
import { useAuth } from "@/lib/auth";

const schema = z.object({
  email: z.email("Enter a valid email address."),
  password: z.string().min(1, "Enter your password."),
});
type Values = z.infer<typeof schema>;

const REASONS: Record<string, string> = {
  expired: "Your session expired. Please sign in again.",
  unauthorized: "Your session is no longer valid. Please sign in again.",
};

/** Only allow redirects to paths inside this app (no open redirects). */
function safeNext(value: string | null): string {
  return value && value.startsWith("/") && !value.startsWith("//") ? value : "/";
}

export function LoginForm() {
  const { login, user, ready } = useAuth();
  const router = useRouter();
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const reason = REASONS[params.get("reason") ?? ""];
  const [error, setError] = useState<string | null>(null);
  const form = useForm<Values>({ resolver: zodResolver(schema), defaultValues: { email: "", password: "" } });

  useEffect(() => {
    if (ready && user) router.replace(next);
  }, [ready, user, next, router]);

  async function onSubmit(values: Values) {
    setError(null);
    try {
      await login(values.email, values.password);
      router.replace(next);
    } catch (cause) {
      setError(errorMessage(cause));
    }
  }

  const { errors, isSubmitting } = form.formState;
  return (
    <Card className="relative w-full max-w-sm gap-6 px-6 py-7">
      <div className="space-y-3">
        <div className="flex items-center gap-2.5">
          <span className="flex size-8 items-center justify-center rounded-md bg-primary text-primary-foreground">
            <Activity aria-hidden className="size-4" />
          </span>
          <span className="text-sm font-semibold tracking-tight">PredMaint</span>
        </div>
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Sign in</h1>
          <p className="text-sm text-muted-foreground">Monitor machine health and plan maintenance.</p>
        </div>
      </div>

      {reason ? (
        <p role="status" className="rounded-md border border-border bg-muted/50 px-3 py-2 text-sm">
          {reason}
        </p>
      ) : null}

      <form onSubmit={form.handleSubmit(onSubmit)} noValidate>
        <FieldGroup className="gap-4">
          <Field data-invalid={Boolean(errors.email)}>
            <FieldLabel htmlFor="email">Email</FieldLabel>
            <Input id="email" type="email" autoComplete="username" autoFocus aria-invalid={Boolean(errors.email)} {...form.register("email")} />
            <FieldError errors={[errors.email]} />
          </Field>
          <Field data-invalid={Boolean(errors.password)}>
            <FieldLabel htmlFor="password">Password</FieldLabel>
            <Input id="password" type="password" autoComplete="current-password" aria-invalid={Boolean(errors.password)} {...form.register("password")} />
            <FieldError errors={[errors.password]} />
          </Field>
          {error ? (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          ) : null}
          <Button type="submit" size="lg" disabled={isSubmitting} className="w-full">
            {isSubmitting ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Sign in
          </Button>
        </FieldGroup>
      </form>
      <p className="text-xs text-muted-foreground">
        Accounts are created by an administrator, or with <code className="font-mono">predmaint-api create-admin</code>.
      </p>
    </Card>
  );
}

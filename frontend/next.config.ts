import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The Docker image runs Next.js's standalone server (a minimal Node.js
  // bundle). Local `npm run build` / `npm run start` keep the default output.
  ...(process.env.NEXT_OUTPUT === "standalone" ? { output: "standalone" as const } : {}),
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;

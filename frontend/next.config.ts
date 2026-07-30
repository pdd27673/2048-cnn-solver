import type { NextConfig } from "next";

/**
 * Deploying to a subdirectory (a GitHub Pages project site, say)? Set
 * NEXT_PUBLIC_BASE_PATH=/your-repo-name at build time. The AI model loader
 * reads the same variable, so the model is fetched from the right place too.
 */
const basePath = process.env.NEXT_PUBLIC_BASE_PATH || undefined;

const nextConfig: NextConfig = {
  basePath,
  // A static export (`output: "export"`) is enough for this app - it has no
  // server code - and is what GitHub Pages and other static hosts need.
  output: process.env.NEXT_STATIC_EXPORT ? "export" : undefined,
  images: { unoptimized: true },
};

export default nextConfig;

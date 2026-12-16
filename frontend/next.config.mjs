/** @type {import('next').NextConfig} */
const nextConfig = {
  // Enable PWA features
  experimental: {
    webpackBuildWorker: true,
  },
  // Next 16 removed `next lint` and the next.config `eslint` key.
  // Lint via the ESLint CLI: `pnpm lint` → `eslint .` (see eslint.config.mjs).
  typescript: {
    // Type errors now fail the build (tsc --noEmit is clean). This prevents
    // type regressions from shipping silently. Run `npx tsc --noEmit` locally.
    ignoreBuildErrors: false,
  },
  images: {
    unoptimized: true,
  },
}

export default nextConfig

import type { NextConfig } from 'next';

const configuredDeploymentId = process.env['NEXT_DEPLOYMENT_ID']?.trim();
const deploymentId =
  configuredDeploymentId === '' ? undefined : configuredDeploymentId;

const nextConfig: NextConfig = {
  deploymentId,
  // Staff photos on finki.ukim.mk can be megabytes; the optimizer shrinks them
  // to the avatar's size.
  images: {
    remotePatterns: [
      {
        hostname: 'finki.ukim.mk',
        pathname: '/wp-content/uploads/**',
        protocol: 'https',
      },
    ],
  },
  output: 'standalone',
  outputFileTracingRoot: import.meta.dirname,
  reactStrictMode: true,
};

export default nextConfig;

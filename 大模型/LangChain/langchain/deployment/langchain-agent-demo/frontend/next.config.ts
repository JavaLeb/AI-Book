import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // 生产镜像只需要 .next/standalone + static，镜像体积小很多
  output: "standalone",
  poweredByHeader: false,
};

export default nextConfig;

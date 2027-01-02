/** @type {import("next").NextConfig} */
const nextConfig = {
  experimental: { cpus: 1 },
  async rewrites() {
    return [
      { source: "/api/status", destination: "http://127.0.0.1:8765/api/status" },
      { source: "/api/ask", destination: "http://127.0.0.1:8765/api/ask" },
    ];
  },
};
export default nextConfig;

import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
      },
    },
  },
  async headers() {
    return [
      {
        // Halaman HTML: selalu revalidasi agar browser tidak menyimpan bundle JS lama.
        source: "/:path*",
        headers: [{ key: "Cache-Control", value: "no-cache" }],
      },
      {
        // Aset statis ber-hash nama: aman di-cache jangka panjang.
        source: "/_next/static/:path*",
        headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }],
      },
    ];
  },
};

export default nextConfig;

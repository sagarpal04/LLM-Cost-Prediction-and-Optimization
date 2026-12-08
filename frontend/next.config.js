const BACKEND = "https://llm-cost-prediction-and-optimization.onrender.com";
module.exports = {
  reactStrictMode: true,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BACKEND}/api/:path*` }];
  },
};

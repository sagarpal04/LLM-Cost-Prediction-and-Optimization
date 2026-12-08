import "./globals.css";

export const metadata = {
  title: "LLM Cost Optimizer — Quality-Aware AI FinOps",
  description: "Analyze LLM traces, detect waste, validate quality gates with Groq, and forecast AI spend.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}

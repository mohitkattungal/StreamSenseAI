"use client";

import type { ToolId } from "@/lib/api";
import { GLOSSARY, GUIDE_SITUATIONS, TOOLS } from "@/lib/desk";

export function GuideView({ onOpenTool }: { onOpenTool: (tool: ToolId) => void }) {
  return (
    <div>
      <div className="hello" style={{ marginBottom: 22 }}>
        <div>
          <h1>Which tool should I use?</h1>
          <p>Find the line that sounds like your situation. The button takes you straight there.</p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 28 }}>
        {GUIDE_SITUATIONS.map(([desc, tool]) => (
          <div key={tool} className="guide" data-tool={tool}>
            <b>{desc}</b>
            <span className="ar">→</span>
            <span>
              <span className="tag" style={{ background: "var(--c)", color: "#fff" }}>
                {TOOLS[tool].n}
              </span>
            </span>
            <button type="button" className="btn sm" onClick={() => onOpenTool(tool)}>
              Open
            </button>
          </div>
        ))}
      </div>

      <div className="sh">
        <h2>Words you’ll see</h2>
      </div>
      <div className="card">
        {GLOSSARY.map(([term, defn]) => (
          <details key={term} className="desk-det">
            <summary>{term}</summary>
            <p>{defn}</p>
          </details>
        ))}
      </div>
    </div>
  );
}

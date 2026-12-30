import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "discord_ask",
    label: "Ask in Discord",
    description: "Ask one public question when you need a decision. Optionally offer 2–4 distinct short choices, not Other or Skip. Wait up to 30 minutes for an answer.",
    executionMode: "sequential",
    parameters: Type.Object({
      question: Type.String({ minLength: 1, maxLength: 1500 }),
      options: Type.Optional(Type.Array(Type.String({ minLength: 1, maxLength: 80 }), {
        minItems: 2, maxItems: 4, uniqueItems: true,
      })),
    }),
    async execute(_id, params, signal, _update, ctx) {
      if (params.options) {
        const seen = new Set(["other", "other...", "skip"]);
        for (const option of params.options) {
          const text = option.trim().normalize("NFC");
          const key = text.normalize("NFKC").toLowerCase();
          if (!key || option.length > 80 || text.length > 80 || /[\p{C}\u2028\u2029]/u.test(option) || seen.has(key)) {
            return { content: [{ type: "text", text: "Invalid option." }], details: {}, isError: true };
          }
          seen.add(key);
        }
      }
      const value = await ctx.ui.input("voicecordai:discord_ask", JSON.stringify(params), { signal });
      return { content: [{ type: "text", text: value ?? "Cancelled." }], details: {} };
    },
  });

  pi.registerTool({
    name: "discord_send_file",
    label: "Send a file to Discord",
    description: process.env.VCAI_PROJECT === "1"
      ? "Send one public attachment from the public files directory specified in the system prompt, not the worktree. Give just the file name. Never send credentials. Do not repeat uncertain sends."
      : "Send one public attachment. Copy it to the task working directory first and give just its file name. Never send credentials. Do not repeat uncertain sends.",
    parameters: Type.Object({
      name: Type.String(),
      caption: Type.Optional(Type.String({ maxLength: 300 })),
    }),
    async execute(_id, params, signal, _update, ctx) {
      const value = await ctx.ui.input("voicecordai:discord_send_file", JSON.stringify(params), { signal });
      return { content: [{ type: "text", text: value ?? "Cancelled." }], details: {} };
    },
  });
}

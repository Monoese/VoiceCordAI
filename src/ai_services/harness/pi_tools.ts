import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
  pi.registerTool({
    name: "discord_ask",
    label: "Ask in Discord",
    description: "Ask one public question when you need a decision. Wait up to ten minutes for an answer.",
    parameters: Type.Object({ question: Type.String({ maxLength: 1500 }) }),
    async execute(_id, params, signal, _update, ctx) {
      const value = await ctx.ui.input("voicecordai:discord_ask", JSON.stringify(params), { signal });
      return { content: [{ type: "text", text: value ?? "Cancelled." }], details: {} };
    },
  });

  pi.registerTool({
    name: "discord_send_file",
    label: "Send a file to Discord",
    description: "Send one public attachment. Copy it to the task working directory first and give just its file name. Never send credentials. Do not repeat uncertain sends.",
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

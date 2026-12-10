/**
 * Approval gate for pi on the Qwen ring: nothing the model asks for runs or changes a file until the user says yes.
 * Reading a file inside the working folder is free; everything else asks, and where there is nobody to ask it is
 * refused. An error in here refuses too (pi blocks the call).
 *
 * It does not isolate anything: a command the user approves runs with all of the user's permissions.
 */

import { realpathSync } from "node:fs";
import { isAbsolute, relative, resolve, sep } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const NO = "No";
const YES = "Yes, do it";
const REFUSED = "The user did not approve this. Do not try to do it another way: say what you wanted to do and why, and wait.";

// control and text-direction characters could make a text look unlike what it is: shown by their numbers
const HIDING = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u061c\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]/g;
const visible = (text: string) => text.replace(HIDING, (c) => `<U+${c.charCodeAt(0).toString(16).toUpperCase().padStart(4, "0")}>`);

/** Whether `path` is a file that exists inside `folder`, links followed. */
function inside(folder: string, path: unknown): boolean {
	if (typeof path !== "string" || path.startsWith("~") || path.startsWith("@")) return false;
	try {
		const from = relative(realpathSync(folder), realpathSync(resolve(folder, path)));
		return from !== ".." && !from.startsWith(`..${sep}`) && !isAbsolute(from);
	} catch {
		return false;
	}
}

/** The whole of what is asked, as the user reads it before answering. */
function describe(tool: string, input: Record<string, any>): string {
	if (tool === "bash" || tool === "powershell") return `Run this command?\n\n${input.command}`;
	if (tool === "write") {
		const content = String(input.content ?? "");
		return `Write ${input.path} (${content.split("\n").length} lines)?\n\n${content}`;
	}
	if (tool === "edit") {
		const edits: any[] = Array.isArray(input.edits) ? input.edits : [input];
		const changes = edits.map((e) => `--- replace\n${e?.oldText}\n+++ with\n${e?.newText}`).join("\n");
		return `Change ${input.path}?\n\n${changes}`;
	}
	if (tool === "read") return `Read this file, outside the working folder?\n\n${input.path}`;
	return `Use the tool ${tool}?\n\n${JSON.stringify(input, null, 2)}`;
}

export default function (pi: ExtensionAPI) {
	pi.on("tool_call", async (event, ctx) => {
		const input = event.input as Record<string, any>;
		if (event.toolName === "read" && inside(ctx.cwd, input.path)) return undefined;
		if (!ctx.hasUI) return { block: true, reason: `${event.toolName} needs the user's approval and there is nobody to ask.` };
		// "No" first: it is what a hurried Enter answers
		const choice = await ctx.ui.select(`${visible(describe(event.toolName, input))}\n`, [NO, YES]);
		if (choice !== YES) return { block: true, reason: REFUSED };
		return undefined;
	});
}

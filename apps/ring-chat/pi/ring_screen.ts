/**
 * `/ring`: the administration screen of the Qwen ring inside pi. It shows what `ring_chat.py` can say of the ring,
 * numbers and the ring's own words about its failures, never text of a conversation; where a supervisor forms the ring,
 * its PCs, their places and files too. It offers what works today: starting the ring's conversation again, saving it now,
 * deleting the saved ones; and under a supervisor, this PC joining the ring (its files are copied to it, then it takes a
 * place) or leaving it (it only asks). Each is asked first, with No preselected. The screen's words are English.
 *
 * It talks only to `ring_chat.py` on this PC. In pi's terminal it is a screen that refreshes itself; where pi has no
 * terminal (RPC) the same is shown as a message and the actions as a list.
 */

import { request } from "node:http";
import type { ExtensionAPI, ExtensionCommandContext } from "@earendil-works/pi-coding-agent";
import { matchesKey, truncateToWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";

const NO = "No";
const CLOSE = "Close";
const AGAIN = "Refresh";
const EVERY_MS = 1000;
// a save or a deletion waits for the nodes' disks
const DISK_MS = 1_000_000;

type Tone = "accent" | "success" | "warning" | "error" | "dim" | "text";
type Line = [Tone, string];
type Action = "restart" | "save" | "delete_saves" | "join" | "leave";
type Look = { status?: any; problem?: string };

// "join" and "leave" are never offered together: one key
const OFFERS: Record<Action, { key: string; label: string; yes: string }> = {
	restart: { key: "r", label: "restart the conversation", yes: "Yes, restart" },
	save: { key: "s", label: "save now", yes: "Yes, save" },
	delete_saves: { key: "c", label: "delete the saves", yes: "Yes, delete" },
	join: { key: "e", label: "join the ring", yes: "Yes, join" },
	leave: { key: "e", label: "leave the ring", yes: "Yes, leave" },
};

// asking ring_chat.py

function address(path: string): URL {
	const url = new URL(path, process.env.RING_PI_URL || "http://127.0.0.1:8080/v1");
	if (!["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) throw new Error("ring_chat is only asked on this PC");
	return url;
}

function call(method: "GET" | "POST", path: string, body: unknown, wait: number): Promise<{ status: number; body: any }> {
	const url = address(path);
	const data = body === undefined ? undefined : JSON.stringify(body);
	const headers: Record<string, string> = {};
	if (process.env.RING_PI_KEY) headers.Authorization = `Bearer ${process.env.RING_PI_KEY}`;
	if (data !== undefined) {
		headers["Content-Type"] = "application/json";
		headers["Content-Length"] = String(Buffer.byteLength(data));
	}
	return new Promise((resolve, reject) => {
		const asked = request(url, { method, headers, timeout: wait }, (answer) => {
			let text = "";
			answer.setEncoding("utf8");
			answer.on("data", (piece) => (text += piece));
			answer.on("error", reject);
			answer.on("end", () => {
				try {
					resolve({ status: answer.statusCode ?? 0, body: JSON.parse(text) });
				} catch {
					reject(new Error("unreadable answer"));
				}
			});
		});
		asked.on("timeout", () => asked.destroy(new Error("no answer")));
		asked.on("error", reject);
		asked.end(data);
	});
}

async function look(): Promise<Look> {
	try {
		const { status, body } = await call("GET", "/ring/status", undefined, 15_000);
		if (status === 200) return { status: body };
		if (status === 401) return { problem: "ring_chat wants a key: start pi with run_pi.py (it reads the PC's key) or with the same RING_CHAT_KEY." };
		if (status === 404) return { problem: "This ring_chat has no administration: it is of an earlier version." };
		return { problem: `ring_chat refused the request (${status}).` };
	} catch (why: any) {
		return { problem: `ring_chat does not answer: ${why?.message ?? why}` };
	}
}

// words

const whole = (n: number) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const tenths = (n: number) => n.toFixed(1);

function span(seconds: number): string {
	if (seconds < 10) return `${tenths(seconds)} s`;
	const s = Math.round(seconds);
	if (s < 60) return `${s} s`;
	if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
	return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

const ago = (seconds: number) => `${span(seconds)} ago`;
const rate = (value: number | null) => (value == null ? "-" : `${whole(value)} tokens/s`);
const firstToken = (seconds: number | null) => (seconds == null ? "-" : span(seconds));
const megabytes = (bytes: number) => (bytes < 1e6 ? `${whole(bytes / 1e3)} kB` : `${whole(bytes / 1e6)} MB`);
const plain = (words: unknown) => String(words ?? "").replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u2069]/g, " ");

const FINISHED: Record<string, string> = {
	stop: "finished",
	length: "stopped at the token limit",
	tool_calls: "asks for a tool",
	cancelled: "interrupted",
	failed: "failed",
};
const DOING: Record<string, string> = {
	saving: "saving to the nodes' disks",
	loading: "resuming a save from the nodes' disks",
	deleting: "deleting the saves",
};

const row = (name: string, text: string) => `${name.padEnd(12)}${text}`;

/** The ring a supervisor has formed or is forming, in words; empty without one. */
function formed(supervisor: any): string {
	return supervisor?.ring.nodes ? `ring no. ${supervisor.ring.number} of ${supervisor.ring.nodes} nodes` : "";
}

function ringLines(ring: any, supervisor: any): Line[] {
	const lines: Line[] = [];
	const which = formed(supervisor);
	if (ring.state === "ready")
		lines.push(["success", row("Ring", which ? `ready: ${which}` : `answers (${tenths(ring.answer_ms)} ms)`)]);
	else if (ring.state === "busy")
		lines.push(["accent", row("Ring", "working" + (which ? `, ${which}` : "") + (ring.heard_s_ago == null ? "" : ` (last news ${ago(ring.heard_s_ago)})`))]);
	else if (ring.state === "forming") lines.push(["warning", row("Ring", `being formed${which ? ` (${which})` : ""}: a request waits`)]);
	else if (ring.state === "none") lines.push(["error", row("Ring", "there is none: a request waits 2 minutes, then fails")]);
	else if (ring.state === "elsewhere") lines.push(["error", row("Ring", "the first node is on another PC and this supervisor does not pass requests to it: it needs updating")]);
	else if (ring.state === "silent")
		lines.push(["error", row("Ring", "does NOT answer: connected, but silent (stopped, or busy with another program)")]);
	else lines.push(["error", row("Ring", "does NOT answer: no connection to the first node")]);
	if (ring.words && ring.state !== "ready") lines.push(["dim", row("", plain(ring.words))]);
	return lines;
}

const NODE: Record<string, string> = {
	idle: "node stopped",
	loading: "loading its part",
	joining: "connecting",
	ready: "ready",
	ended: "node ended",
	"cannot load": "cannot load",
};
// with more PCs than this, those that are as they should be share a line
const ONE_LINE_EACH = 6;

const lacking = (pc: any) => pc.should_hold.filter((file: number) => !pc.files.includes(file)).length;
const asItShould = (pc: any) => pc.heard && pc.place != null && pc.node === "ready" && !lacking(pc) && !pc.why;

function pcLine(pc: any): Line[] {
	const said = [pc.place != null ? `place ${pc.place}` : pc.guest ? "only asks" : "outside the ring"];
	if (!pc.heard) said.push(`not heard for ${span(pc.unheard_s)}`);
	else if (pc.node && !(pc.node === "idle" && pc.place == null)) said.push(NODE[pc.node] ?? plain(pc.node));
	said.push(`${pc.files.length} ${pc.files.length === 1 ? "file" : "files"}${lacking(pc) ? `, ${lacking(pc)} missing` : ""}`);
	if (pc.stats) said.push(`memory ${whole(pc.stats.memory_mb)} MB`, `messages sent ${whole(pc.stats.links_sent)}, resent ${whole(pc.stats.links_resent)}`);
	const where = pc.here ? " (this PC)" : pc.address ? ` ${plain(pc.address)}` : "";
	const bad = !pc.heard || pc.node === "cannot load" || pc.node === "ended";
	const lines: Line[] = [[bad ? "warning" : "text", row("", `${plain(pc.name)}${where}: ${said.join(", ")}`)]];
	if (pc.why) lines.push(["dim", row("", `  ${plain(pc.why)}`)]);
	return lines;
}

/** What this PC is to the ring: it takes a place, or only asks (a supervisor of before R4 does not say). */
function roleLine(supervisor: any): Line[] {
	if (supervisor.guest == null) return [];
	if (supervisor.guest) return [["text", row("This PC", "only asks: holds no model files and takes no place")]];
	return [["text", row("This PC", "is part of the ring: holds its files and takes a place when needed")]];
}

/** The PCs a supervisor knows of, those of the ring first in the order of their places. */
function pcLines(supervisor: any): Line[] {
	const pcs: any[] = [...supervisor.pcs].sort((a, b) => (a.place ?? 1e9) - (b.place ?? 1e9));
	const heard = pcs.filter((pc) => pc.heard).length;
	const lines: Line[] = [...roleLine(supervisor), ["text", row("PCs", `${heard} heard of ${pcs.length} listed; ${plain(supervisor.decides)} decides`)]];
	const together = pcs.length > ONE_LINE_EACH ? pcs.filter(asItShould) : [];
	if (together.length) {
		const names = together.map((pc) => `${pc.place} ${plain(pc.name)}${pc.here ? " (this PC)" : ""}`);
		lines.push(["text", row("", `ready (place and name): ${names.join(", ")}`)]);
	}
	for (const pc of pcs.filter((one) => !together.includes(one))) lines.push(...pcLine(pc));
	if (supervisor.copying_here) lines.push(["accent", row("", `this PC is copying ${plain(supervisor.copying_here)}`)]);
	return lines;
}

/** What the nodes of the ring say of themselves (their memory, the messages their links sent again, the drafts the model took), once the ring has nodes. */
function nodeLines(supervisor: any): Line[] {
	if (!supervisor.ring.nodes) return [];
	const told: any[] = supervisor.pcs.filter((pc: any) => pc.place != null && pc.stats).sort((a: any, b: any) => a.place - b.place);
	if (!told.length) return [["dim", row("Nodes", "have not said their state yet (they say it every 5 seconds)")]];
	const memory = told.map((pc) => pc.stats.memory_mb);
	const [least, most] = [Math.min(...memory), Math.max(...memory)];
	const biggest = told.find((pc) => pc.stats.memory_mb === most);
	const sent = told.reduce((sum, pc) => sum + pc.stats.links_sent, 0);
	const resent = told.reduce((sum, pc) => sum + pc.stats.links_resent, 0);
	// a few in a thousand are said with two decimals: "0.0%" would say none
	const share = (part: number, of: number) => {
		const percent = of > 0 ? (100 * part) / of : -1;
		return percent < 0 ? "" : ` (${percent === 0 || percent >= 1 ? tenths(percent) : percent.toFixed(2)}%)`;
	};
	const lines: Line[] = [["text", row("Nodes", `${told.length} of ${supervisor.ring.nodes} have said their state`)]];
	lines.push(["text", row("", `memory ${least === most ? `${whole(most)} MB` : `from ${whole(least)} to ${whole(most)} MB (most: ${plain(biggest.name)})`}`)]);
	const worst = told.reduce((one, pc) => (pc.stats.links_resent > one.stats.links_resent ? pc : one), told[0]);
	// a message not acknowledged in time is sent again, as often as it takes: the resends may pass the messages
	lines.push([resent > 0 ? "warning" : "text", row("", `messages sent ${whole(sent)}, resent ${whole(resent)}${resent > 0 ? share(resent, sent).replace("%)", "% of those sent)") : ""}${resent > 0 && told.length > 1 ? `; most: ${plain(worst.name)} (${whole(worst.stats.links_resent)})` : ""}`)]);
	// every node reads the same drafts: the first one's count is the ring's
	const drafts = told[0].stats;
	lines.push(["text", row("", drafts.drafts ? `drafts: the model read ${whole(drafts.drafts)} and took ${whole(drafts.drafts_taken)}${share(drafts.drafts_taken, drafts.drafts)}` : "drafts: none read yet")]);
	return lines;
}

function nowLines(status: any): Line[] {
	const now = status.now;
	const lines: Line[] = [];
	if (status.disk) lines.push(["accent", row("Now", `${DOING[status.disk.what] ?? status.disk.what} for ${span(status.disk.seconds)}`)]);
	if (now) {
		const name = status.disk ? "" : "Now";
		if (now.phase === "writing") {
			lines.push(["accent", row(name, `writing: ${whole(now.written)} tokens (at most ${whole(now.most)}), ${rate(now.write_per_s)}`)]);
			lines.push(["text", row("", `first token after ${firstToken(now.first_token_s)}; for ${span(now.seconds)}`)]);
		} else {
			const part = now.to_read > 0 ? Math.floor((100 * now.read) / now.to_read) : 0;
			lines.push(["accent", row(name, `reading: ${whole(now.read)} of ${whole(now.to_read)} new tokens (${part}%), ${rate(now.read_per_s)}`)]);
			lines.push(["text", row("", `request of ${whole(now.prompt)} tokens, ${whole(now.reused)} already in the ring; for ${span(now.seconds)}`)]);
		}
	} else if (!status.disk) lines.push(["text", row("Now", status.ring.state === "ready" ? "free" : "no request from this interface")]);
	lines.push(["text", row("Waiting", status.waiting === 1 ? "1 request" : status.waiting ? `${status.waiting} requests` : "no request")]);
	return lines;
}

function contextLine(status: any): Line {
	const held = status.context_held;
	const most = status.interface.context;
	if (held == null) return ["warning", row("Context", "not known: the next request reads from the start")];
	const filled = Math.min(20, Math.round((20 * held) / most));
	const part = (100 * held) / most;
	const bar = `[${"#".repeat(filled)}${".".repeat(20 - filled)}]`;
	return [part > 90 ? "warning" : "text", row("Context", `${whole(held)} of ${whole(most)} tokens (${part < 10 ? tenths(part) : whole(part)}%) ${bar}`)];
}

function speedLines(status: any): Line[] {
	const lines: Line[] = [];
	const last = status.last;
	if (!last) lines.push(["text", row("Last", "no request yet since the interface started")]);
	else {
		lines.push([last.finish === "failed" ? "error" : "text", row("Last", `${FINISHED[last.finish] ?? last.finish}, ${ago(last.seconds_ago)}, took ${span(last.seconds)}`)]);
		lines.push(["text", row("", `request of ${whole(last.prompt)} tokens: ${whole(last.reused)} already in the ring, ${whole(last.read)} read, ${whole(last.written)} written`)]);
		lines.push(["text", row("", `reads ${rate(last.read_per_s)}, writes ${rate(last.write_per_s)}, first token after ${firstToken(last.first_token_s)}`)]);
	}
	const recent = status.recent;
	if (recent.requests > 1)
		lines.push(["text", row("Average", `last ${recent.requests}: reads ${rate(recent.read_per_s)}, writes ${rate(recent.write_per_s)}, first token ${firstToken(recent.first_token_s)} (middle value)`)]);
	const totals = status.totals;
	lines.push(["text", row("Total", `in ${span(status.uptime_s)}: ${whole(totals.requests)} requests (${totals.cancelled} interrupted, ${totals.failed} failed, ${totals.too_long} too long)`)]);
	lines.push(["text", row("", `tokens read ${whole(totals.read)}, reused ${whole(totals.reused)}, written ${whole(totals.written)}`)]);
	// the thinkings the interface's loop brake closed and the answers it stopped (loop_brake.py); an older interface does not say
	if (totals.loops_closed || totals.loops_cut)
		lines.push(["text", row("", `going round in circles: ${whole(totals.loops_closed ?? 0)} thinkings closed, ${whole(totals.loops_cut ?? 0)} answers stopped`)]);
	return lines;
}

function saveLines(status: any): Line[] {
	const saves = status.saves;
	if (!saves) return [["dim", row("Saves", "off (ring_chat was started without --save-talks)")]];
	const totals = status.totals;
	const lines: Line[] = [["text", row("Saves", `${saves.usable.length} usable of ${saves.names} names; made ${totals.saved}, failed ${totals.not_saved}, resumed ${totals.taken_back}`)]];
	for (const save of saves.usable) {
		const when = save.seconds_ago == null ? "" : `, ${ago(save.seconds_ago)}`;
		const size = save.node_bytes == null ? "" : `, ${megabytes(save.node_bytes)} on the first node`;
		lines.push(["text", row("", `${whole(save.tokens)} tokens${when}${size}${save.current ? ", the conversation held" : ""}`)]);
	}
	const broken = saves.recorded - saves.usable.length;
	if (broken > 0) lines.push(["warning", row("", `${broken} ${broken === 1 ? "name not usable" : "names not usable"} (save not finished)`)]);
	return lines;
}

function faultLines(status: any): Line[] {
	const faults = status.faults;
	const lines: Line[] = [[faults.count ? "warning" : "text", row("Faults", `${faults.count}; connections to the ring made again: ${status.ring.reconnections}`)]];
	for (const fault of faults.latest.slice(-3)) lines.push(["dim", row("", `${ago(fault.seconds_ago)}: ${plain(fault.words)}`)]);
	return lines;
}

const free = (seen: Look) => seen.status?.ring.state === "ready" && !seen.status.now && !seen.status.disk;

/** What can be asked now: nothing unless the agent is idle (its own questions must not meet these ones); what works on
 * the conversation only while the ring answers and nothing is under way; joining or leaving the ring at any time under
 * a supervisor that says what this PC is. */
function offered(seen: Look, idle: boolean): Action[] {
	const status = seen.status;
	if (!idle || !status) return [];
	const actions: Action[] = [];
	if (free(seen)) {
		if (status.context_held !== 0) actions.push("restart");
		if (status.saves && status.context_held > 0) actions.push("save");
		if (status.saves && status.saves.recorded > 0) actions.push("delete_saves");
	}
	const guest = status.supervisor?.guest;
	if (guest === true) actions.push("join");
	else if (guest === false) actions.push("leave");
	return actions;
}

function sheet(seen: Look, note: Line | undefined): Line[] {
	const lines: Line[] = [["accent", "Ring - administration"]];
	if (note) lines.push(note);
	lines.push(["text", ""]);
	const status = seen.status;
	if (!status) {
		lines.push([seen.problem ? "error" : "dim", seen.problem ?? "asking ring_chat..."]);
		return lines;
	}
	const supervisor = status.supervisor;
	lines.push(...ringLines(status.ring, supervisor), ...nowLines(status), contextLine(status), ["text", ""]);
	if (supervisor) lines.push(...pcLines(supervisor), ...nodeLines(supervisor), ["text", ""]);
	lines.push(...speedLines(status), ["text", ""], ...saveLines(status), ...faultLines(status));
	if (!supervisor) lines.push(["dim", row("Nodes", "PCs, places, memory, files, resent messages and drafts: without a supervisor the node program does not say them")]);
	return lines;
}

// the actions

function question(action: Action, status: any): string {
	const held = status?.context_held;
	if (action === "restart") {
		const speed = status?.recent?.read_per_s;
		const time = held && speed ? ` (about ${span(held / speed)} at the speed of the last requests)` : "";
		const kept = status?.saves ? "\nThe saves on the disks stay: a request that continues them resumes them." : "";
		const what = held == null ? "the conversation it holds" : `the ${whole(held)} tokens it holds`;
		return `Restart the ring's conversation?\nThe ring forgets ${what}: the next request reads from the start${time}.${kept}`;
	}
	if (action === "save")
		return `Save the conversation (${whole(held)} tokens) to the nodes' disks now?\nRequests wait until it is done. The text stays on the disks, not encrypted.`;
	if (action === "join")
		return (
			"Let this PC join the ring?\n" +
			"The other PCs copy its part of the model to it (about 11 GB on the disk); when it has all of it, it takes a place in the next ring that is formed, and its processor and memory work for everyone. " +
			"Meanwhile it keeps asking as it does now. The choice stays after a restart."
		);
	if (action === "leave")
		return (
			"Let this PC leave the ring?\n" +
			"From now on it only asks: if it has a place, its node stops at once and the other PCs form another ring without it (requests in progress, also those of other PCs, fail and the conversations are read again from the start). " +
			"The files stay on the disk. The choice stays after a restart."
		);
	const names = status?.saves?.recorded ?? 0;
	const elsewhere = status?.supervisor ? "the files on PCs outside this ring or written by a PC in another place, " : "";
	return (
		`Delete ${names === 1 ? "the saved conversation" : `the ${names} saved conversations`}? This cannot be undone.\n` +
		"On every node of this ring the file of each name is replaced by an empty one (the disk is not wiped), then the list on this PC is removed. " +
		"The ring also forgets the conversation it holds.\n" +
		`What stays: the files written by a ring of a different shape, ${elsewhere}the instructions saved with --save-instructions and pi's sessions.`
	);
}

function outcome(action: Action, status: number, body: any): Line {
	if (body?.ok && (action === "join" || action === "leave")) {
		const done = action === "join" ? "this PC joins the ring: it receives its part and takes a place in the next ring" : "this PC leaves the ring: from now on it only asks";
		const before = action === "join" ? "This PC was already in the ring." : "This PC was already only asking.";
		const kept = body.kept ? "" : ` But the choice only holds while the supervisor is running: ${plain(body.words)}`;
		return [body.kept ? "success" : "warning", `${body.changed ? `Done: ${done}.` : before}${kept}`];
	}
	if (body?.ok) {
		if (action === "restart")
			return ["success", body.forgotten == null ? "Done: the ring's conversation has started again." : `Done: the ring forgot ${whole(body.forgotten)} tokens.`];
		if (action === "save") return ["success", `Done: ${whole(body.tokens)} tokens saved in ${span(body.seconds)}.`];
		if (body.left === 0) return ["success", `Done: ${body.deleted === 1 ? "1 save deleted" : `${body.deleted} saves deleted`}.`];
		return ["error", `Deleted ${body.deleted}, ${body.left} left: ${plain(body.words)}. Try again.`];
	}
	const why: Record<string, string> = {
		busy: "The ring is working: try again when it is free.",
		nothing: "Nothing to save: the ring holds no conversation.",
		no_saves: "ring_chat was started without --save-talks.",
		not_saved: "Not saved: the reason is in ring_chat's log.",
		ring: `The ring did not do it: ${plain(body?.words)}`,
		no_supervisor: "There is no supervisor here: the first node was started by hand, and a PC neither joins nor leaves.",
		refused: `The supervisor did not do it: ${plain(body?.words)}`,
	};
	return ["error", why[body?.why] ?? `Not done (${status}).`];
}

/** Asks, with No preselected, then does. What to show next, if anything was done. */
async function perform(ctx: ExtensionCommandContext, action: Action, status: any): Promise<Line | undefined> {
	const offer = OFFERS[action];
	const answer = await ctx.ui.select(`${question(action, status)}\n`, [NO, offer.yes]);
	if (answer !== offer.yes) return ["dim", "Nothing was done."];
	ctx.ui.setStatus("ring", `ring: ${offer.label}...`);
	try {
		const { status: code, body } = await call("POST", "/ring/admin", { action }, DISK_MS);
		return outcome(action, code, body);
	} catch (why: any) {
		return ["error", `ring_chat does not answer: ${why?.message ?? why}. It is not known whether it was done.`];
	} finally {
		ctx.ui.setStatus("ring", undefined);
	}
}

// the screen in pi's terminal

type Chosen = { action: Action; status: any };

async function show(ctx: ExtensionCommandContext, note: Line | undefined, opened: (close: (() => void) | undefined) => void): Promise<Chosen | undefined> {
	return ctx.ui.custom<Chosen | undefined>((tui, theme, keybindings, done) => {
		let seen: Look = {};
		let asking = false;
		let closed = false;
		let timer: ReturnType<typeof setInterval> | undefined;
		const stop = () => {
			closed = true;
			if (timer) clearInterval(timer);
			opened(undefined);
		};
		const end = (chosen: Chosen | undefined) => {
			if (closed) return;
			stop();
			done(chosen);
		};
		const refresh = async () => {
			if (asking || closed) return;
			asking = true;
			try {
				seen = await look();
			} finally {
				asking = false;
			}
			if (!closed) tui.requestRender();
		};
		timer = setInterval(refresh, EVERY_MS);
		opened(() => end(undefined));
		refresh();
		return {
			render(width: number): string[] {
				const keys = offered(seen, ctx.isIdle()).map((a) => `${OFFERS[a].key} ${OFFERS[a].label}`);
				const none = ctx.isIdle() && free(seen) ? "nothing to do now" : "actions: when the agent and the ring are free";
				const foot = `${keys.length ? keys.join("   ") : none}   esc closes`;
				const lines: Line[] = [...sheet(seen, note), ["text", ""], ["accent", foot]];
				return lines.flatMap(([tone, text]) => (text ? wrapTextWithAnsi(text, width) : [""]).map((part) => theme.fg(tone, truncateToWidth(part, width))));
			},
			handleInput(data: string): void {
				if (keybindings.matches(data, "tui.select.cancel") || matchesKey(data, "q")) return end(undefined);
				const action = offered(seen, ctx.isIdle()).find((a) => matchesKey(data, OFFERS[a].key as "r"));
				if (action) end({ action, status: seen.status });
			},
			invalidate() {},
			dispose: stop,
		};
	});
}

export default function (pi: ExtensionAPI) {
	// closes the screen if it is open
	let close: (() => void) | undefined;
	// the agent asks for an approval while the screen is open: the question must not wait behind it. This extension is
	// loaded before the approval gate, so this runs first. It never blocks a tool.
	pi.on("tool_call", async () => {
		close?.();
		return undefined;
	});
	pi.on("session_shutdown", async () => close?.());

	pi.registerCommand("ring", {
		description: "Ring: state, measurements and administration",
		handler: async (_args, ctx) => {
			if (!ctx.hasUI) return;
			let note: Line | undefined;
			for (;;) {
				let action: Action;
				let status: any;
				if (ctx.mode === "tui") {
					const chosen = await show(ctx, note, (closer) => (close = closer));
					if (!chosen) return;
					({ action, status } = chosen);
				} else {
					const seen = await look();
					ctx.ui.notify(sheet(seen, note).map(([, text]) => text).join("\n"), seen.problem ? "error" : "info");
					const actions = offered(seen, ctx.isIdle());
					const choice = await ctx.ui.select("Ring", [CLOSE, AGAIN, ...actions.map((a) => OFFERS[a].label)]);
					note = undefined;
					if (choice === AGAIN) continue;
					const found = actions.find((a) => OFFERS[a].label === choice);
					if (!found) return;
					[action, status] = [found, seen.status];
				}
				note = await perform(ctx, action, status);
			}
		},
	});
}

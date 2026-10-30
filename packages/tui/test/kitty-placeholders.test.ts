import assert from "node:assert";
import { afterEach, beforeEach, describe, it } from "node:test";
import { Image } from "../src/components/image.ts";
import {
	encodeKittyPlaceholderUpload,
	registerKittyPlaceholderUpload,
	renderKittyPlaceholderRows,
	requeueKittyPlaceholderUploads,
	resetKittyPlaceholderUploads,
	takePendingKittyPlaceholderUploads,
} from "../src/kitty-placeholders.ts";
import {
	detectCapabilities,
	resetCapabilitiesCache,
	setCapabilities,
	setCellDimensions,
	terminalSupportsKittyPlaceholders,
} from "../src/terminal-image.ts";
import { visibleWidth } from "../src/utils.ts";

const PLACEHOLDER = "\u{10EEEE}";
// The first row/column diacritics: 0, 1, 2.
const D0 = "\u0305";
const D1 = "\u030d";
const D2 = "\u030e";

// 40x10 PNG header; renderImage only reads the dimensions.
const PNG = Buffer.from("89504e470d0a1a0a0000000d49484452000000280000000a", "hex").toString("base64");

describe("terminalSupportsKittyPlaceholders", () => {
	it("accepts terminals that draw placeholders", () => {
		assert.strictEqual(terminalSupportsKittyPlaceholders("iTerm2 3.7.6"), true);
		assert.strictEqual(terminalSupportsKittyPlaceholders("iTerm2 3.7.3"), true);
		assert.strictEqual(terminalSupportsKittyPlaceholders("iTerm2 3.8.0"), true);
		assert.strictEqual(terminalSupportsKittyPlaceholders("kitty(0.35.2)"), true);
		assert.strictEqual(terminalSupportsKittyPlaceholders("kitty(0.28.0)"), true);
		assert.strictEqual(terminalSupportsKittyPlaceholders("ghostty 1.1.3"), true);
	});

	it("rejects older versions and other terminals", () => {
		// iTerm2 before 3.7.3 drew nothing for image IDs that fit in three bytes.
		assert.strictEqual(terminalSupportsKittyPlaceholders("iTerm2 3.7.2"), false);
		assert.strictEqual(terminalSupportsKittyPlaceholders("iTerm2 3.6.10"), false);
		assert.strictEqual(terminalSupportsKittyPlaceholders("kitty(0.27.1)"), false);
		assert.strictEqual(terminalSupportsKittyPlaceholders("WezTerm 20240203-110809-5046fc22"), false);
		assert.strictEqual(terminalSupportsKittyPlaceholders(""), false);
	});
});

describe("detectCapabilities with Kitty placeholders", () => {
	let savedTmux: string | undefined;
	let savedProtocol: string | undefined;
	beforeEach(() => {
		savedTmux = process.env.TMUX;
		savedProtocol = process.env.PI_IMAGE_PROTOCOL;
		process.env.TMUX = "/tmp/tmux-1000/default,1234,0";
		delete process.env.PI_IMAGE_PROTOCOL;
	});
	afterEach(() => {
		if (savedTmux === undefined) delete process.env.TMUX;
		else process.env.TMUX = savedTmux;
		if (savedProtocol === undefined) delete process.env.PI_IMAGE_PROTOCOL;
		else process.env.PI_IMAGE_PROTOCOL = savedProtocol;
	});

	it("prefers placeholders over sixel under tmux", () => {
		const caps = detectCapabilities(
			() => true,
			() => true,
			() => true,
		);
		assert.strictEqual(caps.images, "kitty-placeholders");
	});

	it("falls back to sixel when placeholders are unavailable", () => {
		const caps = detectCapabilities(
			() => true,
			() => true,
			() => false,
		);
		assert.strictEqual(caps.images, "sixel");
	});

	it("accepts kitty-placeholders as an override", () => {
		process.env.PI_IMAGE_PROTOCOL = "kitty-placeholders";
		const caps = detectCapabilities(
			() => true,
			() => false,
			() => false,
		);
		assert.strictEqual(caps.images, "kitty-placeholders");
	});
});

describe("encodeKittyPlaceholderUpload", () => {
	it("creates a virtual placement and sets q=2 on every chunk", () => {
		const data = "A".repeat(4096 * 2 + 10);
		const sequence = encodeKittyPlaceholderUpload(data, { imageId: 7, columns: 4, rows: 2, tmuxPassthrough: false });
		const commands = sequence.match(/\x1b_G[^;]*;/g) ?? [];
		assert.deepStrictEqual(commands, [
			"\x1b_Ga=T,f=100,U=1,i=7,c=4,r=2,q=2,m=1;",
			"\x1b_Gm=1,q=2;",
			"\x1b_Gm=0,q=2;",
		]);
	});

	it("wraps each chunk in tmux passthrough with doubled escapes", () => {
		const data = "A".repeat(4097);
		const sequence = encodeKittyPlaceholderUpload(data, { imageId: 7, columns: 4, rows: 2, tmuxPassthrough: true });
		// Each chunk: ESC P tmux; ESC ESC _G ... ESC ESC \ ESC \
		assert.strictEqual(sequence.match(/\x1bPtmux;\x1b\x1b_G[^\x1b]*\x1b\x1b\\\x1b\\/g)?.length, 2);
		assert.strictEqual(sequence.match(/\x1bP/g)?.length, 2);
	});
});

describe("renderKittyPlaceholderRows", () => {
	it("draws one cell per column with the image ID in the foreground color", () => {
		const lines = renderKittyPlaceholderRows(0x0a0b0c, 3, 2);
		assert.strictEqual(lines.length, 2);
		assert.strictEqual(
			lines[1],
			`\x1b[38;2;10;11;12m${PLACEHOLDER}${D1}${D0}${PLACEHOLDER}${D1}${D1}${PLACEHOLDER}${D1}${D2}\x1b[39m`,
		);
		for (const line of lines) assert.strictEqual(visibleWidth(line), 3);
	});

	it("adds the high byte as a third diacritic for IDs above 24 bits", () => {
		const [line] = renderKittyPlaceholderRows(0x02000001, 1, 1);
		assert.strictEqual(line, `\x1b[38;2;0;0;1m${PLACEHOLDER}${D0}${D0}${D2}\x1b[39m`);
	});
});

describe("Kitty placeholder uploads", () => {
	beforeEach(() => resetKittyPlaceholderUploads());
	afterEach(() => resetKittyPlaceholderUploads());

	const options = { imageId: 5, columns: 4, rows: 2, tmuxPassthrough: false };

	it("uploads each image once until requeued", () => {
		registerKittyPlaceholderUpload("AAAA", options);
		assert.ok(takePendingKittyPlaceholderUploads().includes("i=5"));
		registerKittyPlaceholderUpload("AAAA", options);
		assert.strictEqual(takePendingKittyPlaceholderUploads(), "");
		assert.strictEqual(requeueKittyPlaceholderUploads(), true);
		assert.ok(takePendingKittyPlaceholderUploads().includes("i=5"));
	});

	it("uploads again when the size or data changes", () => {
		registerKittyPlaceholderUpload("AAAA", options);
		takePendingKittyPlaceholderUploads();
		registerKittyPlaceholderUpload("AAAA", { ...options, columns: 3 });
		assert.ok(takePendingKittyPlaceholderUploads().includes("c=3"));
		registerKittyPlaceholderUpload("BBBB", { ...options, columns: 3 });
		assert.ok(takePendingKittyPlaceholderUploads().includes(";BBBB"));
	});
});

describe("Image with Kitty placeholders", () => {
	let savedTmux: string | undefined;
	beforeEach(() => {
		savedTmux = process.env.TMUX;
		delete process.env.TMUX;
		resetKittyPlaceholderUploads();
		setCellDimensions({ widthPx: 10, heightPx: 20 });
		setCapabilities({ images: "kitty-placeholders", trueColor: true, hyperlinks: false });
	});
	afterEach(() => {
		if (savedTmux !== undefined) process.env.TMUX = savedTmux;
		resetKittyPlaceholderUploads();
		resetCapabilitiesCache();
	});

	it("renders text rows and queues one upload", () => {
		const image = new Image(PNG, "image/png", { fallbackColor: (text) => text }, { maxWidthCells: 4 });
		const lines = image.render(80);
		// 40x10 px at 10x20 px cells, 4 columns wide: 4x1 cells.
		assert.strictEqual(lines.length, 1);
		assert.strictEqual(visibleWidth(lines[0] ?? ""), 4);
		assert.ok(lines[0]?.includes(PLACEHOLDER));
		const upload = takePendingKittyPlaceholderUploads();
		assert.ok(upload.includes(`U=1,i=${image.getImageId()},c=4,r=1`));
		image.invalidate();
		image.render(80);
		assert.strictEqual(takePendingKittyPlaceholderUploads(), "");
	});
});

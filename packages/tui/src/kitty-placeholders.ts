/**
 * Kitty graphics protocol with Unicode placeholders.
 *
 * The image is uploaded once as a virtual placement (`U=1`) and then drawn by text: each cell is
 * U+10EEEE with combining diacritics for its row and column, and the image ID in the foreground
 * color. Terminal multiplexers store, scroll, clip, and redraw such cells like any other text, so
 * images survive tmux scrollback and redraws without being resent. Only the upload has to reach the
 * outer terminal directly, which under tmux means wrapping it in a passthrough sequence.
 *
 * See https://sw.kovidgoyal.net/kitty/graphics-protocol/#unicode-placeholders
 */

const PLACEHOLDER = "\u{10EEEE}";

/** Row/column diacritics from kitty's gen/rowcolumn-diacritics.txt; the Nth entry encodes N. */
const DIACRITICS = [
	0x0305, 0x030d, 0x030e, 0x0310, 0x0312, 0x033d, 0x033e, 0x033f, 0x0346, 0x034a, 0x034b, 0x034c, 0x0350, 0x0351,
	0x0352, 0x0357, 0x035b, 0x0363, 0x0364, 0x0365, 0x0366, 0x0367, 0x0368, 0x0369, 0x036a, 0x036b, 0x036c, 0x036d,
	0x036e, 0x036f, 0x0483, 0x0484, 0x0485, 0x0486, 0x0487, 0x0592, 0x0593, 0x0594, 0x0595, 0x0597, 0x0598, 0x0599,
	0x059c, 0x059d, 0x059e, 0x059f, 0x05a0, 0x05a1, 0x05a8, 0x05a9, 0x05ab, 0x05ac, 0x05af, 0x05c4, 0x0610, 0x0611,
	0x0612, 0x0613, 0x0614, 0x0615, 0x0616, 0x0617, 0x0657, 0x0658, 0x0659, 0x065a, 0x065b, 0x065d, 0x065e, 0x06d6,
	0x06d7, 0x06d8, 0x06d9, 0x06da, 0x06db, 0x06dc, 0x06df, 0x06e0, 0x06e1, 0x06e2, 0x06e4, 0x06e7, 0x06e8, 0x06eb,
	0x06ec, 0x0730, 0x0732, 0x0733, 0x0735, 0x0736, 0x073a, 0x073d, 0x073f, 0x0740, 0x0741, 0x0743, 0x0745, 0x0747,
	0x0749, 0x074a, 0x07eb, 0x07ec, 0x07ed, 0x07ee, 0x07ef, 0x07f0, 0x07f1, 0x07f3, 0x0816, 0x0817, 0x0818, 0x0819,
	0x081b, 0x081c, 0x081d, 0x081e, 0x081f, 0x0820, 0x0821, 0x0822, 0x0823, 0x0825, 0x0826, 0x0827, 0x0829, 0x082a,
	0x082b, 0x082c, 0x082d, 0x0951, 0x0953, 0x0954, 0x0f82, 0x0f83, 0x0f86, 0x0f87, 0x135d, 0x135e, 0x135f, 0x17dd,
	0x193a, 0x1a17, 0x1a75, 0x1a76, 0x1a77, 0x1a78, 0x1a79, 0x1a7a, 0x1a7b, 0x1a7c, 0x1b6b, 0x1b6d, 0x1b6e, 0x1b6f,
	0x1b70, 0x1b71, 0x1b72, 0x1b73, 0x1cd0, 0x1cd1, 0x1cd2, 0x1cda, 0x1cdb, 0x1ce0, 0x1dc0, 0x1dc1, 0x1dc3, 0x1dc4,
	0x1dc5, 0x1dc6, 0x1dc7, 0x1dc8, 0x1dc9, 0x1dcb, 0x1dcc, 0x1dd1, 0x1dd2, 0x1dd3, 0x1dd4, 0x1dd5, 0x1dd6, 0x1dd7,
	0x1dd8, 0x1dd9, 0x1dda, 0x1ddb, 0x1ddc, 0x1ddd, 0x1dde, 0x1ddf, 0x1de0, 0x1de1, 0x1de2, 0x1de3, 0x1de4, 0x1de5,
	0x1de6, 0x1dfe, 0x20d0, 0x20d1, 0x20d4, 0x20d5, 0x20d6, 0x20d7, 0x20db, 0x20dc, 0x20e1, 0x20e7, 0x20e9, 0x20f0,
	0x2cef, 0x2cf0, 0x2cf1, 0x2de0, 0x2de1, 0x2de2, 0x2de3, 0x2de4, 0x2de5, 0x2de6, 0x2de7, 0x2de8, 0x2de9, 0x2dea,
	0x2deb, 0x2dec, 0x2ded, 0x2dee, 0x2def, 0x2df0, 0x2df1, 0x2df2, 0x2df3, 0x2df4, 0x2df5, 0x2df6, 0x2df7, 0x2df8,
	0x2df9, 0x2dfa, 0x2dfb, 0x2dfc, 0x2dfd, 0x2dfe, 0x2dff, 0xa66f, 0xa67c, 0xa67d, 0xa6f0, 0xa6f1, 0xa8e0, 0xa8e1,
	0xa8e2, 0xa8e3, 0xa8e4, 0xa8e5, 0xa8e6, 0xa8e7, 0xa8e8, 0xa8e9, 0xa8ea, 0xa8eb, 0xa8ec, 0xa8ed, 0xa8ee, 0xa8ef,
	0xa8f0, 0xa8f1, 0xaab0, 0xaab2, 0xaab3, 0xaab7, 0xaab8, 0xaabe, 0xaabf, 0xaac1, 0xfe20, 0xfe21, 0xfe22, 0xfe23,
	0xfe24, 0xfe25, 0xfe26, 0x10a0f, 0x10a38, 0x1d185, 0x1d186, 0x1d187, 0x1d188, 0x1d189, 0x1d1aa, 0x1d1ab, 0x1d1ac,
	0x1d1ad, 0x1d242, 0x1d243, 0x1d244,
].map((codePoint) => String.fromCodePoint(codePoint));

/** Largest image, in cells per side, that placeholder diacritics can address. */
export const MAX_KITTY_PLACEHOLDER_CELLS = DIACRITICS.length;

/** Kitty data chunk size: the protocol caps each escape's payload at 4096 bytes. */
const CHUNK_SIZE = 4096;

/**
 * Allocate a random image ID for placeholder images. IDs stay within 24 bits so they fit entirely in
 * the cells' RGB foreground color; larger IDs would need a third diacritic on every cell.
 */
export function allocateKittyPlaceholderImageId(): number {
	return Math.floor(Math.random() * 0xfffffe) + 1;
}

function wrapTmuxPassthrough(sequence: string): string {
	return `\x1bPtmux;${sequence.replaceAll("\x1b", "\x1b\x1b")}\x1b\\`;
}

/**
 * Encode the upload of a PNG as a virtual placement of `columns` x `rows` cells. Every chunk carries
 * `q=2`: iTerm2 answers continuation chunks that omit it, and the answer would arrive as input.
 */
export function encodeKittyPlaceholderUpload(
	base64Data: string,
	options: { imageId: number; columns: number; rows: number; tmuxPassthrough: boolean },
): string {
	const controls = `a=T,f=100,U=1,i=${options.imageId},c=${options.columns},r=${options.rows},q=2`;
	let sequence = "";
	for (let offset = 0; offset < base64Data.length || offset === 0; offset += CHUNK_SIZE) {
		const more = offset + CHUNK_SIZE < base64Data.length ? 1 : 0;
		const chunkControls = offset === 0 ? `${controls},m=${more}` : `m=${more},q=2`;
		const command = `\x1b_G${chunkControls};${base64Data.slice(offset, offset + CHUNK_SIZE)}\x1b\\`;
		sequence += options.tmuxPassthrough ? wrapTmuxPassthrough(command) : command;
	}
	return sequence;
}

/**
 * Render the placeholder text for an image: one line per row, each `columns` cells wide. Every cell
 * carries its own row and column diacritics rather than relying on kitty's inheritance from the
 * previous cell, so a line stays correct when a multiplexer or the TUI redraws or slices it from the
 * middle.
 */
export function renderKittyPlaceholderRows(imageId: number, columns: number, rows: number): string[] {
	const color = `\x1b[38;2;${(imageId >>> 16) & 0xff};${(imageId >>> 8) & 0xff};${imageId & 0xff}m`;
	const highByte = (imageId >>> 24) & 0xff;
	const highByteDiacritic = highByte === 0 ? "" : DIACRITICS[highByte];
	const lines: string[] = [];
	for (let row = 0; row < rows; row++) {
		let line = color;
		for (let column = 0; column < columns; column++) {
			line += `${PLACEHOLDER}${DIACRITICS[row]}${DIACRITICS[column]}${highByteDiacritic}`;
		}
		lines.push(`${line}\x1b[39m`);
	}
	return lines;
}

interface PlaceholderUpload {
	data: string;
	columns: number;
	rows: number;
	sequence: string;
}

/**
 * Uploads are retained so they can be resent when another terminal attaches (its image store starts
 * empty), bounded by total sequence length; the least recently rendered ones are dropped first.
 */
const DEFAULT_MAX_RETAINED_UPLOAD_CHARS = 64 * 1024 * 1024;
let maxRetainedUploadChars = DEFAULT_MAX_RETAINED_UPLOAD_CHARS;
const uploads = new Map<number, PlaceholderUpload>();
const pendingUploads = new Set<number>();
let retainedUploadChars = 0;

/**
 * Record that an image is displayed as placeholders. The upload is queued for the next
 * {@link takePendingKittyPlaceholderUploads} unless the same data was already uploaded at this size.
 */
export function registerKittyPlaceholderUpload(
	base64Data: string,
	options: { imageId: number; columns: number; rows: number; tmuxPassthrough: boolean },
): void {
	const existing = uploads.get(options.imageId);
	uploads.delete(options.imageId);
	if (
		existing &&
		existing.data === base64Data &&
		existing.columns === options.columns &&
		existing.rows === options.rows
	) {
		uploads.set(options.imageId, existing);
		return;
	}
	if (existing) retainedUploadChars -= existing.sequence.length;
	const sequence = encodeKittyPlaceholderUpload(base64Data, options);
	uploads.set(options.imageId, { data: base64Data, columns: options.columns, rows: options.rows, sequence });
	retainedUploadChars += sequence.length;
	pendingUploads.add(options.imageId);
	// Evict only uploads already sent: an unsent one is referenced by placeholder text already rendered,
	// and its Image caches those lines, so it would never be registered again.
	for (const [imageId, upload] of uploads) {
		if (retainedUploadChars <= maxRetainedUploadChars) break;
		if (pendingUploads.has(imageId)) continue;
		uploads.delete(imageId);
		retainedUploadChars -= upload.sequence.length;
	}
}

export function hasPendingKittyPlaceholderUploads(): boolean {
	return pendingUploads.size > 0;
}

/** Return the queued uploads as one terminal write, and clear the queue. */
export function takePendingKittyPlaceholderUploads(): string {
	let output = "";
	for (const imageId of pendingUploads) output += uploads.get(imageId)?.sequence ?? "";
	pendingUploads.clear();
	return output;
}

/** Queue every retained upload again, for a terminal that has none of them. */
export function requeueKittyPlaceholderUploads(): boolean {
	for (const imageId of uploads.keys()) pendingUploads.add(imageId);
	return uploads.size > 0;
}

/** Forget all uploads, optionally changing the retention limit. For tests. */
export function resetKittyPlaceholderUploads(options: { maxRetainedChars?: number } = {}): void {
	uploads.clear();
	pendingUploads.clear();
	retainedUploadChars = 0;
	maxRetainedUploadChars = options.maxRetainedChars ?? DEFAULT_MAX_RETAINED_UPLOAD_CHARS;
}

# Run Pi in tmux

Pi works inside tmux, but tmux can report `Shift+Enter`, `Ctrl+Enter`, and plain `Enter` as the same key. Enable extended keys so Pi can distinguish them.

## Check your tmux version

```bash
tmux -V
```

For tmux 3.5 or newer, use the recommended CSI-u configuration below. For tmux 3.2 through 3.4, use the older-version configuration.

## Enable extended keys in tmux 3.5 or newer

Add these lines to `~/.tmux.conf`:

```tmux
set -g extended-keys on
set -g extended-keys-format csi-u
```

Pi requests extended-key reporting when the terminal does not provide the Kitty keyboard protocol directly. CSI-u is the most reliable format for forwarding modified keys through tmux.

## Restart tmux

The configuration applies to the tmux server. To guarantee that it is active, close your tmux sessions and start a new server.

If you choose to stop the server from the command line, save your work first. This command terminates every session managed by that server:

```bash
tmux kill-server
tmux
```

## Verify modified keys

Start Pi inside the new tmux session and check that:

1. `Shift+Enter` inserts a new line in the editor.
2. `Enter` submits the prompt.
3. `Alt+Enter` queues a follow-up on macOS and Linux. Windows and WSL use `Ctrl+Q` by default.

If these keys still behave like plain `Enter`, verify that the terminal outside tmux can report modified keys. See [Configure your terminal](terminal-setup.md).

## Use tmux 3.2 through 3.4

These versions support extended keys but not `extended-keys-format csi-u`. Add only:

```tmux
set -g extended-keys on
```

Pi supports the xterm `modifyOtherKeys` format used by these versions. Restart tmux and repeat the verification steps.

For older versions, upgrade tmux or use Pi outside tmux rather than relying on modified Enter shortcuts.

## Show inline images

Pi picks an image protocol from what tmux reports about the attached terminal:

- **Kitty Unicode placeholders** when the outer terminal is kitty 0.28 or newer, Ghostty, or iTerm2 3.7.3 or newer, tmux reports `RGB` for the client, and passthrough is allowed. Pi uploads each image once through tmux passthrough, then draws it with text cells, so images scroll, stay in the scrollback, and redraw without being sent again. Allow passthrough with:

  ```tmux
  set -g allow-passthrough on
  ```

  With `on`, tmux drops passthrough from panes that are not visible, so Pi holds the uploads of images produced in a background window until you switch to it. With `all`, they are sent right away.

- **Sixel** otherwise, when tmux was built with sixel support and reports `sixel` for the client. tmux sends the whole image again on every redraw, which is slow over SSH.

An image uploaded with placeholders lives in the terminal that was attached at the time. When you reattach from a terminal with a different size, Pi uploads its images again. After a reattach at the same size, earlier images show as blank cells until the next resize of the terminal.

Check what tmux reports with:

```bash
tmux display-message -p '#{client_termtype} #{client_termfeatures} #{allow-passthrough}'
```

Override detection with `PI_IMAGE_PROTOCOL=kitty-placeholders`, `sixel`, or `none`.

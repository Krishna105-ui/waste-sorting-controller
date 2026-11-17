# The graphical interface (Tauri)

A desktop window for choosing what to run, instead of the command prompt. Start it with `gui.bat` in
the project folder.

It does no detection itself. It runs the project's Python application, `python -m wsc.app` (the same
program `run.bat` starts, with the same trained models and settings), shows its console output in the
log, and then shows what that run saved: the annotated image, or for a video the busiest annotated
frame, the objects per class and the purity.

**Live dashboard** (top right) starts the live plant dashboard, `python -m wsc.dashboard --no-browser`
(the program `dashboard.bat` starts), waits for the line with its address (`127.0.0.1` only) and
shows the page in a second window. Closing that window, or the GUI, stops the server; the server also
ends by itself after 10 minutes without a request from its page. Exports from the page (PDF, CSV,
video) are saved to the Downloads folder and shown in Explorer. The page is the same as in the
browser (`docs/USER_GUIDE.md` section 4.2); the window gets no access to the GUI's own commands.

| Part | Contents |
|---|---|
| `src-tauri/src/main.rs` | Rust: finds the project folder and the Python with the project's packages (as `scripts\env.bat` does), builds the command line, runs it, streams its output to the window, stops it, reads the saved results, opens files with Windows' default program (only files inside the project); starts and stops the live dashboard's server and opens its window |
| `src-tauri/tauri.conf.json`, `capabilities/default.json` | the window and its permissions: the page may call the app's own commands and receive its log events, nothing else |
| `ui/index.html`, `ui/style.css`, `ui/app.js` | the page: modes, options, the result (marked image, counts per class, purity) and the log; light and dark mode |
| `src-tauri/icons/` | the program icon |

Building needs Rust (`rustup`) and the Microsoft C++ build tools; `gui.bat` builds on first use (about
5 to 10 minutes, the Rust libraries are downloaded from crates.io) and copies the program to
`gui\WasteSortingGUI.exe`, which runs without Rust. It needs the Microsoft Edge WebView2 runtime,
which Windows 10 and 11 include. `gui.bat test` runs the 4 Rust unit tests (command-line arguments per
mode, refused input, the output folder read from the console, the dashboard's address read from its
console and refused unless it is on 127.0.0.1).

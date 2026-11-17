// Graphical front end of the Waste Sorting and Recycling Quality Controller.
//
// The GUI does no detection itself: it runs the project's tested Python application
// (`python -m wsc.app <mode> ...`, the same program `run.bat` starts), streams its console output
// into the window, and then shows what that run saved (annotated image or preview frame, counts,
// purity) from its output folder. So the models and the numbers are exactly the evaluated ones.
//
// "Live dashboard" starts the project's dashboard server (`python -m wsc.dashboard`, the program
// dashboard.bat starts) and shows its page in a second window; closing that window stops the server.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use tauri::webview::DownloadEvent;
use tauri::{AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_dialog::DialogExt;

#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Target streams offered by the GUI; the same names as `configs/streams.yaml` (SortWaste).
const STREAMS: [&str; 5] = ["plastic", "pet", "cardboard", "metal", "cartons"];
const MODES: [&str; 4] = ["demo", "image", "video", "camera"];

/// Process id of the running Python application, so that Stop can end it.
#[derive(Default)]
struct Running(Mutex<Option<u32>>);

/// Process id of the dashboard server the GUI started, so that closing its window can end it.
#[derive(Default)]
struct DashboardServer(Mutex<Option<u32>>);

/// Label of the dashboard's window.
const DASHBOARD: &str = "dashboard";
/// The server also ends by itself once no page has asked it for anything for this long (a guard for
/// the case that the GUI itself is killed); the page asks every 1.5 s while it is open.
const DASHBOARD_IDLE_SECONDS: &str = "600";

fn no_window(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// The project folder: the first folder above this program that holds `run.bat` and `wsc\`.
fn project_root() -> Result<PathBuf, String> {
    let mut starts = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        starts.push(exe);
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    for start in starts {
        let mut dir: Option<&Path> = Some(start.as_path());
        while let Some(d) = dir {
            if d.join("run.bat").is_file() && d.join("wsc").is_dir() {
                return Ok(d.to_path_buf());
            }
            dir = d.parent();
        }
    }
    Err("Cannot find the project folder (the folder with run.bat and wsc\\) above this program.".into())
}

/// The Python that has the project's packages, tried in the order of `scripts\env.bat`.
fn python() -> Result<(String, Vec<String>), String> {
    static FOUND: OnceLock<Result<(String, Vec<String>), String>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            for (exe, pre) in [("py", vec!["-3.11"]), ("python", vec![]), ("py", vec!["-3"])] {
                let mut cmd = Command::new(exe);
                cmd.args(&pre)
                    .args(["-c", "import numpy, cv2, yaml, matplotlib, torch"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Ok(status) = no_window(&mut cmd).status() {
                    if status.success() {
                        return Ok((exe.to_string(), pre.iter().map(|s| s.to_string()).collect()));
                    }
                }
            }
            Err("No Python with numpy, opencv, pyyaml, matplotlib and torch was found: run setup.bat install.".into())
        })
        .clone()
}

/// Arguments for `python -m wsc.app`. The GUI shows images itself, so image mode never opens a window.
fn build_args(mode: &str, path: Option<&str>, show: bool, cpu: bool, target: &str) -> Result<Vec<String>, String> {
    if !MODES.contains(&mode) {
        return Err(format!("unknown mode {mode}"));
    }
    if !STREAMS.contains(&target) {
        return Err(format!("unknown target stream {target}"));
    }
    let mut args = vec![mode.to_string()];
    if mode == "image" || mode == "video" {
        let p = path.map(|p| p.trim().trim_matches('"')).unwrap_or("");
        if p.is_empty() {
            return Err(if mode == "image" { "Choose an image first." } else { "Choose a video file or a folder of frames first." }.into());
        }
        if !Path::new(p).exists() {
            return Err(format!("This path does not exist: {p}"));
        }
        args.push(p.to_string());
    }
    if show && (mode == "demo" || mode == "video") {
        args.push("--show".into());
    }
    if cpu {
        args.push("--cpu".into());
    }
    args.push("--target".into());
    args.push(target.to_string());
    Ok(args)
}

/// The output folder named in a line of the application's console output, if there is one.
fn parse_out_dir(line: &str) -> Option<String> {
    for marker in ["result.json in ", "outputs in "] {
        if let Some(i) = line.find(marker) {
            let rest = line[i + marker.len()..].trim();
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}

#[derive(Serialize)]
struct Info {
    root: String,
    python: Option<String>,
    problem: Option<String>,
    detector: bool,
    forecaster: bool,
    dashboard: bool,
}

#[tauri::command]
async fn info() -> Result<Info, String> {
    let root = project_root()?;
    let py = python();
    Ok(Info {
        root: root.display().to_string(),
        python: py.as_ref().ok().map(|(e, p)| format!("{} {}", e, p.join(" ")).trim().to_string()),
        problem: py.err(),
        detector: root.join("models/detect/selected.json").is_file(),
        forecaster: root.join("models/qc/selected.json").is_file(),
        dashboard: root.join("reports/dashboard.html").is_file(),
    })
}

#[tauri::command]
async fn pick_path(app: AppHandle, kind: String) -> Result<Option<String>, String> {
    let dialog = app.dialog().file();
    let picked = match kind.as_str() {
        "image" => dialog.add_filter("Images", &["png", "jpg", "jpeg", "bmp"]).blocking_pick_file(),
        "video" => dialog.add_filter("Videos", &["mp4", "avi", "mov", "mkv"]).blocking_pick_file(),
        "folder" => dialog.blocking_pick_folder(),
        _ => return Err(format!("unknown kind {kind}")),
    };
    Ok(picked.and_then(|p| p.into_path().ok()).map(|p| p.display().to_string()))
}

#[derive(Serialize)]
struct RunOutcome {
    ok: bool,
    code: i32,
    out_dir: Option<String>,
}

#[tauri::command]
async fn run_mode(
    app: AppHandle,
    mode: String,
    path: Option<String>,
    show: bool,
    cpu: bool,
    target: String,
) -> Result<RunOutcome, String> {
    let root = project_root()?;
    let (exe, pre) = python()?;
    let args = build_args(&mode, path.as_deref(), show, cpu, &target)?;
    tauri::async_runtime::spawn_blocking(move || run_blocking(app, root, exe, pre, args))
        .await
        .map_err(|e| e.to_string())?
}

fn run_blocking(app: AppHandle, root: PathBuf, exe: String, pre: Vec<String>, args: Vec<String>) -> Result<RunOutcome, String> {
    let mut cmd = Command::new(&exe);
    cmd.args(&pre)
        .args(["-u", "-m", "wsc.app"])
        .args(&args)
        .current_dir(&root)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let _ = app.emit("log", format!("> python -m wsc.app {}", args.join(" ")));
    let mut child = no_window(&mut cmd).spawn().map_err(|e| format!("Cannot start Python: {e}"))?;
    if let Some(state) = app.try_state::<Running>() {
        *state.0.lock().unwrap() = Some(child.id());
    }
    let stderr = child.stderr.take();
    let app_err = app.clone();
    let err_thread = std::thread::spawn(move || {
        if let Some(err) = stderr {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let _ = app_err.emit("log", line);
            }
        }
    });
    let mut out_dir = None;
    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if let Some(d) = parse_out_dir(&line) {
                out_dir = Some(d);
            }
            let _ = app.emit("log", line);
        }
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let _ = err_thread.join();
    if let Some(state) = app.try_state::<Running>() {
        *state.0.lock().unwrap() = None;
    }
    Ok(RunOutcome { ok: status.success(), code: status.code().unwrap_or(-1), out_dir })
}

#[tauri::command]
fn stop(state: State<Running>) -> Result<bool, String> {
    let pid = *state.0.lock().unwrap();
    if let Some(pid) = pid {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null());
        no_window(&mut cmd).status().map_err(|e| e.to_string())?;
        return Ok(true);
    }
    Ok(false)
}

#[derive(Serialize)]
struct Loaded {
    kind: String,
    data: serde_json::Value,
    image: Option<String>,
    out_dir: String,
}

/// What a run saved: `result.json` and `annotated.png` (image mode) or `summary.json` and `preview.png`.
#[tauri::command]
async fn load_result(out_dir: String) -> Result<Loaded, String> {
    let d = PathBuf::from(&out_dir);
    let (kind, json_name, image_name) = if d.join("result.json").is_file() {
        ("image", "result.json", "annotated.png")
    } else {
        ("stream", "summary.json", "preview.png")
    };
    let text = std::fs::read_to_string(d.join(json_name)).map_err(|e| format!("cannot read {json_name}: {e}"))?;
    // the application writes NaN for "no value"; JSON has no NaN, so read it as null
    let data: serde_json::Value = serde_json::from_str(&text.replace("NaN", "null")).map_err(|e| e.to_string())?;
    let image = std::fs::read(d.join(image_name)).ok().map(|b| format!("data:image/png;base64,{}", STANDARD.encode(b)));
    Ok(Loaded { kind: kind.into(), data, image, out_dir })
}

/// The address in the dashboard server's "[dashboard] listening on http://127.0.0.1:PORT" line. Only an
/// address on this computer is accepted, so the window can never be pointed elsewhere.
fn parse_listening(line: &str) -> Option<String> {
    let marker = "listening on ";
    let i = line.find(marker)?;
    let url = line[i + marker.len()..].trim();
    let port = url.strip_prefix("http://127.0.0.1:")?;
    if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(url.to_string())
}

fn kill_tree(pid: u32) {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null());
    let _ = no_window(&mut cmd).status();
}

fn stop_dashboard(app: &AppHandle) {
    if let Some(state) = app.try_state::<DashboardServer>() {
        if let Some(pid) = state.0.lock().unwrap().take() {
            kill_tree(pid);
            let _ = app.emit("log", "[gui] the dashboard window was closed: its server is stopped");
        }
    }
}

/// Starts `python -m wsc.dashboard` and waits for the line with its address; its further output goes to the log.
fn start_dashboard(app: AppHandle, root: PathBuf, exe: String, pre: Vec<String>, cpu: bool) -> Result<String, String> {
    let mut cmd = Command::new(&exe);
    cmd.args(&pre)
        .args(["-u", "-m", "wsc.dashboard", "--no-browser", "--exit-when-idle", DASHBOARD_IDLE_SECONDS])
        .current_dir(&root)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if cpu {
        cmd.arg("--cpu");
    }
    let _ = app.emit("log", "> python -m wsc.dashboard --no-browser".to_string());
    let mut child = no_window(&mut cmd).spawn().map_err(|e| format!("Cannot start Python: {e}"))?;
    let pid = child.id();
    if let Some(err) = child.stderr.take() {
        let app_err = app.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let _ = app_err.emit("log", line);
            }
        });
    }
    let out = child.stdout.take().ok_or("no output from the dashboard")?;
    let mut lines = BufReader::new(out).lines();
    let mut url = None;
    for line in lines.by_ref().map_while(Result::ok) {
        let _ = app.emit("log", line.clone());
        if let Some(u) = parse_listening(&line) {
            url = Some(u);
            break;
        }
    }
    let Some(url) = url else {
        let _ = child.wait();
        return Err("The dashboard did not start; the log says why.".into());
    };
    if let Some(state) = app.try_state::<DashboardServer>() {
        *state.0.lock().unwrap() = Some(pid);
    }
    let app_out = app.clone();
    std::thread::spawn(move || {
        for line in lines.map_while(Result::ok) {
            let _ = app_out.emit("log", line);
        }
        let _ = child.wait();
        if let Some(state) = app_out.try_state::<DashboardServer>() {
            let mut held = state.0.lock().unwrap();
            if *held == Some(pid) {
                *held = None;                     // it ended by itself (Quit on the page)
            }
        }
    });
    Ok(url)
}

/// Opens the live dashboard in its own window, starting its server first (or brings the window forward).
#[tauri::command]
async fn open_live_dashboard(app: AppHandle, cpu: bool) -> Result<String, String> {
    if let Some(window) = app.get_webview_window(DASHBOARD) {
        let _ = window.unminimize();
        let _ = window.set_focus();
        return Ok("already open".into());
    }
    let root = project_root()?;
    let (exe, pre) = python()?;
    let starter = app.clone();
    let url = tauri::async_runtime::spawn_blocking(move || start_dashboard(starter, root, exe, pre, cpu))
        .await
        .map_err(|e| e.to_string())??;
    let address: tauri::Url = url.parse().map_err(|e| format!("bad address {url}: {e}"))?;
    let built = WebviewWindowBuilder::new(&app, DASHBOARD, WebviewUrl::External(address))
        .title("Waste Sorting Controller: live dashboard")
        .inner_size(1440.0, 900.0)
        .min_inner_size(1000.0, 640.0)
        .on_download(|_webview, event| {
            // CSV, PDF and video exports go to the Downloads folder; show the saved file in Explorer
            if let DownloadEvent::Finished { path: Some(p), success: true, .. } = event {
                let _ = Command::new("explorer").arg(format!("/select,{}", p.display())).spawn();
            }
            true
        })
        .build();
    if let Err(e) = built {
        stop_dashboard(&app);
        return Err(format!("Cannot open the dashboard window: {e}"));
    }
    Ok(url)
}

/// Opens a file or folder of the project (an output folder, the dashboard) with Windows' default program.
#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    let root = project_root()?.canonicalize().map_err(|e| e.to_string())?;
    let p = PathBuf::from(&path);
    let p = if p.is_absolute() { p } else { root.join(p) };
    let full = p.canonicalize().map_err(|_| format!("not found: {path}"))?;
    if !full.starts_with(&root) {
        return Err("only files of the project can be opened from here".into());
    }
    let mut cmd = Command::new("explorer");
    cmd.arg(&full);
    cmd.spawn().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Running::default())
        .manage(DashboardServer::default())
        .on_window_event(|window, event| {
            // the dashboard's server lives as long as its window, and never longer than the GUI
            if matches!(event, WindowEvent::Destroyed) && (window.label() == DASHBOARD || window.label() == "main") {
                stop_dashboard(window.app_handle());
            }
        })
        .invoke_handler(tauri::generate_handler![info, pick_path, run_mode, stop, load_result, open_path, open_live_dashboard])
        .run(tauri::generate_context!())
        .expect("error while running the Waste Sorting Controller GUI");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_per_mode() {
        assert_eq!(build_args("demo", None, true, false, "plastic").unwrap(), ["demo", "--show", "--target", "plastic"]);
        assert_eq!(build_args("camera", None, true, true, "metal").unwrap(), ["camera", "--cpu", "--target", "metal"]);
        let here = std::env::current_dir().unwrap().display().to_string();
        let quoted = format!("\"{here}\"");
        // a quoted path (Copy as path) is accepted; image mode never asks Python for a window
        assert_eq!(build_args("image", Some(&quoted), true, false, "pet").unwrap(), ["image", here.as_str(), "--target", "pet"]);
        assert_eq!(build_args("video", Some(&here), false, false, "plastic").unwrap(), ["video", here.as_str(), "--target", "plastic"]);
    }

    #[test]
    fn bad_input_is_refused() {
        assert!(build_args("train", None, false, false, "plastic").is_err());
        assert!(build_args("demo", None, false, false, "glass").is_err());
        assert!(build_args("image", None, false, false, "plastic").is_err());
        assert!(build_args("image", Some("C:\\no\\such\\file.png"), false, false, "plastic").is_err());
    }

    #[test]
    fn output_folder_from_the_console() {
        assert_eq!(parse_out_dir("[app] annotated image and result.json in C:\\p (x)\\outputs\\image_a"), Some("C:\\p (x)\\outputs\\image_a".into()));
        assert_eq!(parse_out_dir("[app] 195 frames, 28.8 frames per second; 160 objects counted; outputs in C:\\o\\demo_b"), Some("C:\\o\\demo_b".into()));
        assert_eq!(parse_out_dir("[app] frame 51/195"), None);
    }

    #[test]
    fn dashboard_address_from_the_console() {
        assert_eq!(parse_listening("[dashboard] listening on http://127.0.0.1:8765"), Some("http://127.0.0.1:8765".into()));
        assert_eq!(parse_listening("[dashboard] listening on http://127.0.0.1:8766\r"), Some("http://127.0.0.1:8766".into()));
        // only this computer, only a plain port
        assert_eq!(parse_listening("[dashboard] listening on http://evil.example:80"), None);
        assert_eq!(parse_listening("[dashboard] listening on http://127.0.0.1:80/../x"), None);
        assert_eq!(parse_listening("[dashboard] listening on http://127.0.0.1:"), None);
        assert_eq!(parse_listening("[dashboard] stop with Ctrl+C"), None);
    }
}

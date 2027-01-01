//! Shanidar as a desktop app. Rust owns the windows, menu, tray, settings and the life of everything else; Shanidar's own
//! Python gateway and worker run in a bundled helper (see ../helper/helper.py).
//!
//! Two windows. CONTROL is our own page: first-start choice, models, sharing, Quit. It alone may call the commands
//! below (capabilities/control.json). MAIN shows a gateway's web page, which in a group comes from someone else's
//! computer, so it has no capability and every command also checks who is calling.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod helper;

use helper::Helper;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;
use tauri::menu::{MenuBuilder, MenuItemBuilder, SubmenuBuilder};
use tauri::webview::{NewWindowResponse, PageLoadEvent};
use tauri::{AppHandle, Manager, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};

const CONTROL: &str = "control";
const MAIN: &str = "main";

#[derive(Default)]
struct Session {
    settings: Value, // {mode: "local"|"group", port, url, key, account}
    busy: bool,
    problem: Option<String>,
    quitting: bool,
}

struct App {
    home: PathBuf,
    helper: Helper,
    session: Mutex<Session>,
    began: Instant,
}

impl App {
    fn session(&self) -> MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn setting(&self, key: &str) -> String {
        self.session().settings[key].as_str().unwrap_or_default().to_string()
    }
    fn save(&self, settings: Value) -> Result<(), String> {
        write_private(&self.home.join("settings.json"), &settings.to_string()).map_err(|e| format!("Couldn't save the settings: {e}"))?;
        self.session().settings = settings;
        Ok(())
    }
}

/// Holds the group's key, so only this user may read it. (On Windows the user's profile folder already sees to that.)
fn write_private(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(&tmp)?.write_all(text.as_bytes())?;
    std::fs::rename(tmp, path)
}

/// The app's own folder. Never ~/.shanidar or the repo's data/, which belong to the command-line version.
fn data_home() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(p) = var("SHANIDAR_DESKTOP_HOME") {
        return p;
    }
    let user = var("USERPROFILE").or_else(|| var("HOME")).unwrap_or_default();
    if cfg!(windows) {
        var("LOCALAPPDATA").unwrap_or(user.join("AppData/Local")).join("Shanidar-data")
    } else if cfg!(target_os = "macos") {
        user.join("Library/Application Support/Shanidar")
    } else {
        var("XDG_DATA_HOME").unwrap_or(user.join(".local/share")).join("shanidar-desktop")
    }
}

// ---------- commands (control window only) ----------
type Answer = Result<Value, String>;

fn ours(w: &WebviewWindow) -> Result<(), String> {
    if w.label() == CONTROL { Ok(()) } else { Err("not allowed".into()) }
}

fn view(app: &App) -> Answer {
    let (mode, group, account, busy, problem) = {
        let s = app.session();
        (s.settings["mode"].clone(), s.settings["url"].clone(), s.settings["account"].clone(), s.busy, s.problem.clone())
    };
    let mut out = json!({"mode": mode, "group": group, "account": account, "busy": busy, "problem": problem, "folder": app.home});
    if mode.is_string() {
        let helper = app.helper.call("state", json!({"url": group.as_str().unwrap_or_default()}))?;
        if let (Some(out), Value::Object(h)) = (out.as_object_mut(), helper) {
            out.extend(h);
        }
    }
    Ok(out)
}

#[tauri::command(async)]
fn state(w: WebviewWindow, app: tauri::State<App>) -> Answer {
    ours(&w)?;
    view(&app)
}

#[tauri::command(async)]
fn use_this_pc(w: WebviewWindow, h: AppHandle, app: tauri::State<App>) -> Answer {
    ours(&w)?;
    app.save(json!({"mode": "local"}))?;
    begin(&h);
    view(&app)
}

#[tauri::command(async)]
fn join(w: WebviewWindow, h: AppHandle, app: tauri::State<App>, address: String, name: String, password: String, invite: String, new: bool, accept_http: bool) -> Answer {
    ours(&w)?;
    let r = app.helper.call("sign_in", json!({"address": address, "name": name, "password": password, "invite": invite, "new": new, "accept_http": accept_http}))?;
    if r["error"].is_string() || r["ask"].is_string() {
        return Ok(r);
    }
    app.save(json!({"mode": "group", "url": r["url"], "key": r["key"], "page_key": r["page_key"], "account": name.trim()}))?;
    begin(&h);
    view(&app)
}

#[tauri::command(async)]
fn open_shanidar(w: WebviewWindow, h: AppHandle) -> Result<(), String> {
    ours(&w)?;
    begin(&h);
    Ok(())
}

/// Back to the first choice: stops what runs, keeps models and chats, forgets the group's key.
#[tauri::command(async)]
fn change(w: WebviewWindow, h: AppHandle, app: tauri::State<App>) -> Answer {
    ours(&w)?;
    app.helper.call("stop", json!({}))?;
    app.save(json!({}))?;
    app.session().problem = None;
    if let Some(m) = h.get_webview_window(MAIN) {
        let _ = m.clear_all_browsing_data(); // the page keeps the key too
        let _ = m.destroy();
    }
    view(&app)
}

#[tauri::command(async)]
fn download(w: WebviewWindow, app: tauri::State<App>, name: String, lookup_id: String) -> Answer {
    ours(&w)?;
    app.helper.call("download", json!({"name": name, "lookup_id": lookup_id}))
}

#[tauri::command(async)]
fn look_up(w: WebviewWindow, app: tauri::State<App>, text: String) -> Answer {
    ours(&w)?;
    app.helper.call("look_up", json!({"text": text}))
}

/// The path goes from the system's file picker straight to the helper. No page can name a path.
#[tauri::command(async)]
fn open_file(w: WebviewWindow, app: tauri::State<App>) -> Answer {
    ours(&w)?;
    let picked = rfd::FileDialog::new().set_parent(&w).set_title("Choose a GGUF model").add_filter("GGUF models", &["gguf"]).pick_file();
    match picked {
        Some(path) => app.helper.call("look_up_file", json!({"path": path})),
        None => Ok(Value::Null),
    }
}

#[tauri::command(async)]
fn share_model(w: WebviewWindow, app: tauri::State<App>, name: String, on: bool) -> Answer {
    ours(&w)?;
    app.helper.call("share_model", json!({"name": name, "on": on}))?;
    view(&app)
}

#[tauri::command(async)]
fn stop_download(w: WebviewWindow, app: tauri::State<App>) -> Answer {
    ours(&w)?;
    app.helper.call("stop_download", json!({}))
}

#[tauri::command(async)]
fn remove_model(w: WebviewWindow, app: tauri::State<App>, name: String) -> Answer {
    ours(&w)?;
    app.helper.call("remove_model", json!({"name": name}))?;
    view(&app)
}

#[tauri::command(async)]
fn model_page(w: WebviewWindow, app: tauri::State<App>, name: String) -> Result<(), String> {
    ours(&w)?;
    if let Some(url) = app.helper.call("model_page", json!({"name": name}))?.as_str() {
        open_outside(url);
    }
    Ok(())
}

#[tauri::command(async)]
fn use_pc(w: WebviewWindow, app: tauri::State<App>, mode: String, code: String, name: String) -> Answer {
    ours(&w)?;
    set_use(&app, &mode, &code, &name)
}

/// In a group: "off", "own" (only this person's jobs) or "share". Own use starts again with the app; sharing never does.
fn set_use(app: &App, mode: &str, code: &str, name: &str) -> Answer {
    if app.setting("mode") != "group" {
        return Ok(json!({"error": "Join a group first."}));
    }
    let r = app.helper.call("use_pc", json!({"url": app.setting("url"), "key": app.setting("key"), "use": mode, "code": code, "name": name}))?;
    if !r["error"].is_string() {
        let mut settings = app.session().settings.clone();
        settings["own_use"] = json!(mode != "off");
        app.save(settings)?;
    }
    Ok(r)
}

#[tauri::command(async)]
fn pause_sharing(w: WebviewWindow, app: tauri::State<App>, on: bool) -> Answer {
    ours(&w)?;
    app.helper.call("pause", json!({"on": on}))
}

#[tauri::command(async)]
fn quit(w: WebviewWindow, h: AppHandle) -> Result<(), String> {
    ours(&w)?;
    stop_all(&h);
    Ok(())
}

// ---------- windows ----------
fn raise(h: &AppHandle, label: &str) {
    if let Some(w) = h.get_webview_window(label) {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

fn raise_any(h: &AppHandle) {
    raise(h, if h.get_webview_window(MAIN).is_some() { MAIN } else { CONTROL });
}

fn open_outside(url: &str) {
    // A group's page may ask for this without a click, so it can't be allowed to open a hundred browser tabs.
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    *last = Some(Instant::now());
    if url.starts_with("https://") || url.starts_with("http://") || url.starts_with("mailto:") {
        let _ = open::that_detached(url);
    }
}

/// Start what the chosen mode needs, then show Shanidar.
fn begin(h: &AppHandle) {
    let app = h.state::<App>();
    {
        let mut s = app.session();
        if s.busy {
            return;
        }
        s.busy = true;
        s.problem = None;
    }
    let result = start_mode(h, &app);
    let mut s = app.session();
    s.busy = false;
    if let Err(e) = result {
        s.problem = Some(e);
        drop(s);
        raise(h, CONTROL);
    }
}

fn start_mode(h: &AppHandle, app: &App) -> Result<(), String> {
    if h.get_webview_window(MAIN).is_some() {
        raise(h, MAIN);
        return Ok(());
    }
    if app.setting("mode") == "local" {
        let port = app.session().settings["port"].clone();
        let r = app.helper.call("start_local", json!({"port": port}))?;
        let (url, key) = (r["url"].as_str().unwrap_or_default(), r["key"].as_str().unwrap_or_default());
        let port = Url::parse(url).ok().and_then(|u| u.port());
        app.save(json!({"mode": "local", "port": port}))?; // the page keeps its own settings per address: reuse the port
        if r["can_chat"] != json!(true) {
            raise(h, CONTROL); // nothing to talk to yet: the models list is the useful page
            return Ok(());
        }
        return show_main(h, url, key, false);
    }
    let url = app.setting("url");
    if app.helper.call("reachable", json!({"url": url}))? != json!(true) {
        return Err(format!("Nothing answers at {url} right now. Check your network, then try again."));
    }
    // The page has a login of its own, given to it once. After that it keeps it itself, so signing out there stays, and the app stays in the group.
    show_main(h, &url, &app.setting("page_key"), true)?;
    if app.session().settings["own_use"] == json!(true) {
        set_use(app, "own", "", "")?;
    }
    Ok(())
}

fn show_main(h: &AppHandle, url: &str, key: &str, group: bool) -> Result<(), String> {
    let home = Url::parse(url).map_err(|e| e.to_string())?;
    let origin = home.origin();
    let title = if group { format!("Shanidar · {}", home.host_str().unwrap_or_default()) } else { "Shanidar · this PC".into() };
    // Sign the page in from here, so the key is never in an address, a log or a command line: once per window (signing
    // out must work), and only on the exact address the key belongs to.
    let sign_in = format!(
        "((k, at) => {{ if (location.origin === at && localStorage.getItem('shanidar_key') !== k) {{ localStorage.setItem('shanidar_key', k); location.reload(); }} }})({}, {})",
        json!(key), json!(origin.ascii_serialization())
    );
    let signed_in = std::sync::atomic::AtomicBool::new(key.is_empty());
    let opened = std::sync::atomic::AtomicBool::new(false);
    let (stay, here) = (origin.clone(), origin);
    let app_menu = menu(h, group).map_err(|e| e.to_string())?;
    WebviewWindowBuilder::new(h, MAIN, WebviewUrl::External(home))
        .title(title)
        .inner_size(1240.0, 820.0)
        .min_inner_size(420.0, 520.0)
        .menu(app_menu)
        .data_directory(h.state::<App>().home.join("window"))
        // The window stays on its own gateway. Everything else opens in the normal browser.
        .on_navigation(move |to| {
            let ok = to.origin() == stay || to.as_str() == "about:blank" || to.scheme() == "blob";
            if !ok {
                open_outside(to.as_str());
            }
            ok
        })
        .on_new_window(|to, _| {
            open_outside(to.as_str());
            NewWindowResponse::Deny
        })
        .on_page_load(move |w, load| {
            use std::sync::atomic::Ordering::SeqCst;
            if load.event() != PageLoadEvent::Finished || load.url().origin() != here {
                return;
            }
            if !signed_in.swap(true, SeqCst) && w.eval(&sign_in).is_ok() && group {
                let app = w.app_handle().state::<App>();
                let mut kept = app.session().settings.clone();
                kept["page_key"] = json!("");
                let _ = app.save(kept);
            }
            if !opened.swap(true, SeqCst) {
                note(w.app_handle(), "Shanidar open");
            }
        })
        .build()
        .map_err(|e| e.to_string())?;
    if let Some(c) = h.get_webview_window(CONTROL) {
        let _ = c.hide();
    }
    Ok(())
}

fn menu(h: &AppHandle, group: bool) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    let item = |id: &str, text: &str| MenuItemBuilder::with_id(id, text).build(h);
    let mut sub = SubmenuBuilder::new(h, "Shanidar").item(&item("control", "Models, sharing and settings…")?).separator();
    if group {
        sub = sub.item(&item("pause", "Pause sharing")?).item(&item("resume", "Resume sharing")?).item(&item("stop", "Stop sharing")?).separator();
    }
    MenuBuilder::new(h).item(&sub.item(&item("quit", "Quit (stops everything)")?).build()?).build()
}

fn on_menu(h: &AppHandle, id: &str) {
    let (h, id) = (h.clone(), id.to_string());
    std::thread::spawn(move || {
        let app = h.state::<App>();
        let _ = match id.as_str() {
            "show" => { raise_any(&h); Ok(Value::Null) }
            "control" => { raise(&h, CONTROL); Ok(Value::Null) }
            "pause" => app.helper.call("pause", json!({"on": true})),
            "resume" => app.helper.call("pause", json!({"on": false})),
            "stop" => set_use(&app, "own", "", ""),
            "quit" => { stop_all(&h); Ok(Value::Null) }
            _ => Ok(Value::Null),
        };
    });
}

/// Quit: the helper gets a moment to stop the model engine and close its database, then everything is ended.
fn stop_all(h: &AppHandle) {
    let app = h.state::<App>();
    if std::mem::replace(&mut app.session().quitting, true) {
        return;
    }
    for w in h.webview_windows().values() {
        let _ = w.hide();
    }
    app.helper.finish();
    h.exit(0);
}

/// Timings only, for measuring start-up. Never addresses or keys.
fn note(h: &AppHandle, what: &str) {
    use std::io::Write;
    let app = h.state::<App>();
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(app.home.join("app.log")) {
        let _ = writeln!(f, "{what} after {:.2} s", app.began.elapsed().as_secs_f32());
    }
}

fn main() {
    let began = Instant::now();
    let home = data_home();
    if let Err(e) = std::fs::create_dir_all(&home) {
        eprintln!("Shanidar can't use its folder {}: {e}", home.display());
        std::process::exit(1);
    }
    #[cfg(unix)]
    let _ = std::fs::set_permissions(&home, std::os::unix::fs::PermissionsExt::from_mode(0o700));
    tauri::Builder::default()
        // First, so a second launch ends here, before it starts anything, and brings up the window that's open.
        .plugin(tauri_plugin_single_instance::init(|h, _, _| raise_any(h)))
        .invoke_handler(tauri::generate_handler![
            state, use_this_pc, join, open_shanidar, change, download, stop_download, remove_model, model_page, use_pc,
            look_up, open_file, share_model, pause_sharing, quit
        ])
        .on_menu_event(|h, e| on_menu(h, e.id().as_ref()))
        .setup(move |tauri_app| {
            let h = tauri_app.handle().clone();
            let _ = std::fs::remove_file(home.join("app.log"));
            let settings: Value = std::fs::read_to_string(home.join("settings.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({}));
            let again = settings["mode"].is_string();
            let helper = Helper::start(&home, tauri_app.path().resource_dir().ok())?;
            tauri_app.manage(App { home: home.clone(), helper, session: Mutex::new(Session { settings, ..Default::default() }), began });
            WebviewWindowBuilder::new(tauri_app, CONTROL, WebviewUrl::App("index.html".into()))
                .title("Shanidar settings")
                .inner_size(860.0, 760.0)
                .min_inner_size(400.0, 520.0)
                .visible(!again)
                .data_directory(home.join("window"))
                .on_navigation(|to| to.scheme() == "tauri" || to.host_str() == Some("tauri.localhost"))
                .on_page_load(|w, load| {
                    if load.event() == PageLoadEvent::Finished {
                        note(w.app_handle(), "settings page ready");
                    }
                })
                .build()?;
            let tray = MenuBuilder::new(tauri_app)
                .text("show", "Show Shanidar")
                .text("control", "Models, sharing and settings…")
                .text("pause", "Pause sharing")
                .text("quit", "Quit (stops everything)")
                .build()?;
            let mut t = tauri::tray::TrayIconBuilder::new().tooltip("Shanidar").menu(&tray);
            if let Some(icon) = tauri_app.default_window_icon() {
                t = t.icon(icon.clone());
            }
            t.build(tauri_app)?;
            if again {
                std::thread::spawn(move || begin(&h));
            }
            Ok(())
        })
        .on_window_event(|w, e| {
            if let WindowEvent::CloseRequested { api, .. } = e {
                let h = w.app_handle().clone();
                if w.label() == CONTROL && h.get_webview_window(MAIN).is_some() {
                    api.prevent_close(); // Shanidar itself is still open: only put the settings away
                    let _ = w.hide();
                } else {
                    api.prevent_close();
                    std::thread::spawn(move || stop_all(&h));
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("Shanidar could not start");
}

#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

use gpui::{
    actions, px, size, AppContext, Application, Bounds, KeyBinding, Menu, MenuItem, WindowBounds,
    WindowOptions,
};
use manga_remake_ui::app::MangaRemakeApp;
use manga_remake_ui::state::AppState;

actions!(manga_remake_ui, [Quit]);

fn default_log_dir() -> std::path::PathBuf {
    manga_core::paths::portable_log_dir()
}

fn init_logging(is_cli: bool) -> Option<manga_core::logging::LogGuard> {
    let log_dir = default_log_dir();
    let app_root = manga_core::paths::app_root_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let guard = match manga_core::logging::init(manga_core::logging::LogConfig {
        log_dir: log_dir.clone(),
        level: manga_core::logging::LogLevel::Info,
        write_jsonl: true,
        mirror_stderr: cfg!(debug_assertions) || is_cli,
        ..Default::default()
    }) {
        Ok(guard) => Some(guard),
        Err(err) => {
            if is_cli {
                eprintln!("logging init failed: {err}");
            }
            None
        }
    };
    manga_core::logging::install_panic_hook();
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        pid = std::process::id(),
        app_root = %app_root,
        log_dir = %log_dir.display(),
        level = manga_core::logging::current_level().as_str(),
        "app_started"
    );
    guard
}

fn main() {
    let is_version = std::env::args_os().any(|v| v == "--version");
    let is_check_models = std::env::args_os().any(|v| v == "--check-models");
    let is_cli = is_version || is_check_models;
    let _log_guard = init_logging(is_cli);
    if is_version {
        println!("manga-remake-ui {}", env!("CARGO_PKG_VERSION"));
        manga_core::logging::flush_now();
        return;
    }
    if is_check_models {
        if let Err(e) = check_models(
            std::env::args_os().any(|v| v == "--directml" || v == "--coreml" || v == "--gpu"),
        ) {
            tracing::error!(error = %e, "check_models_failed");
            manga_core::logging::flush_now();
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }
    Application::new().run(|cx| {
        cx.bind_keys([KeyBinding::new("cmd-q", Quit, None)]);
        cx.set_menus(vec![Menu {
            name: "manga-remake-ui".into(),
            items: vec![MenuItem::action("退出 manga-remake-ui", Quit)],
        }]);
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let state = AppState::load_or_default();
        let theme = state.theme;

        let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
        let window_opts = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(gpui::TitlebarOptions {
                title: Some(concat!("manga-remake-ui v", env!("CARGO_PKG_VERSION")).into()),
                appears_transparent: false,
                traffic_light_position: None,
            }),
            ..Default::default()
        };

        let window = cx
            .open_window(window_opts, |_window, cx| {
                cx.new(|cx| MangaRemakeApp::new(state, theme, cx))
            })
            .expect("failed to open main window");
        let app_entity = window.entity(cx).expect("failed to resolve root view");
        window
            .update(cx, |app, window, cx| {
                app.install_close_handler(window, cx);
            })
            .ok();
        cx.on_action(move |_: &Quit, cx| {
            app_entity.update(cx, |app, cx| app.request_quit_action(cx));
        });
        cx.activate(true);
    });
}

// No GPUI window, user settings, network or user images are needed for a package smoke check.
fn check_models(gpu: bool) -> Result<(), Box<dyn std::error::Error>> {
    use manga_core::adapters::onnx::*;
    let resolve = |filename: &str| -> Result<std::path::PathBuf, Box<dyn std::error::Error>> { manga_core::adapters::resolve_model_path(filename, None).ok_or_else(|| format!("missing model: {filename}").into()) };




    let sessions = SessionManager::new();
    for descriptor in [
        matcher_resnet50_descriptor(),
        ctd_descriptor(),
        xfeat_descriptor(),
        dino_descriptor(),
    ] {
        let path = resolve(&descriptor.filename)?;
        verify_weight(&path)?;
        let loaded = sessions.get_or_load(&descriptor, &path, gpu, true)?;
        let diag = loaded.lock().map_err(|_| "session poisoned")?.diagnostic();
        println!(
            "{} {:?} {:?}",
            descriptor.filename, diag.actual_device, diag.device_warning
        );
        sessions.release_all();
    }
    for file in ["koharu.safetensors", "roma.pt"] {
        verify_weight(&resolve(file)?)?;
        println!("{file} SHA256 OK");
    }
    Ok(())
}

//! Always-portable path primitives bound to the executable root.
//!
//! Config (`config/`), logs (`logs/`) and models (`models/`) must always live next
//! to the executable (or next to the `.app` bundle on macOS) and never touch
//! `AppData` / `~/.config`.

use std::path::{Path, PathBuf};

/// 判断 `exe_dir` 是否位于 macOS `.app` 应用包内。
///
/// 依赖标准 `.app` 目录层级假设：`<containing_dir>/<Name>.app/Contents/MacOS`。
/// 当且仅当末尾三级目录依次满足扩展名为 `.app`、目录名为 `Contents`、子目录名为 `MacOS` 时返回 `true`，
/// 供 [`app_root_dir_from_exe`] 向上回溯 3 层定位包外便携根目录，避免写入破坏签名。
pub fn is_inside_macos_app_bundle(exe_dir: &Path) -> bool {
    exe_dir.file_name().is_some_and(|n| n == "MacOS")
        && exe_dir
            .parent()
            .and_then(|p| p.file_name())
            .is_some_and(|n| n == "Contents")
        && exe_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.extension())
            .is_some_and(|ext| ext == "app")
}

/// Resolves the portable app root from the executable path.
///
/// Normally this is the executable's own directory; for a macOS `.app` bundle it is
/// the directory containing `Foo.app` so signed bundle contents stay untouched.
pub fn app_root_dir_from_exe(exe_path: &Path) -> Option<PathBuf> {
    let exe_dir = exe_path.parent()?;
    if is_inside_macos_app_bundle(exe_dir) {
        // Contents/MacOS -> Contents -> Foo.app -> containing directory
        return exe_dir.ancestors().nth(3).map(Path::to_path_buf);
    }
    Some(exe_dir.to_path_buf())
}

pub fn app_root_dir() -> Option<PathBuf> {
    let exe_path = std::env::current_exe().ok()?;
    app_root_dir_from_exe(&exe_path)
}

/// `<app_root>/config` (returns `None` if the executable path cannot be resolved).
pub fn portable_config_dir() -> Option<PathBuf> {
    app_root_dir().map(|root| root.join("config"))
}

/// `<app_root>/logs`, falling back to the relative `logs` directory.
pub fn portable_log_dir() -> PathBuf {
    app_root_dir()
        .map(|root| root.join("logs"))
        .unwrap_or_else(|| PathBuf::from("logs"))
}

/// `<app_root>/models`, falling back to the relative `models` directory.
pub fn portable_models_dir() -> PathBuf {
    app_root_dir()
        .map(|root| root.join("models"))
        .unwrap_or_else(|| PathBuf::from("models"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_macos_app_bundle_directories() {
        assert!(is_inside_macos_app_bundle(Path::new(
            "/Applications/manga-remake-ui.app/Contents/MacOS"
        )));
        assert!(!is_inside_macos_app_bundle(Path::new("/usr/local/bin")));
        assert!(!is_inside_macos_app_bundle(Path::new(
            r"D:\manga-remake\dist\manga-remake-ui"
        )));
    }

    #[test]
    fn resolves_app_root_for_plain_and_macos_bundle_layouts() {
        let plain = Path::new(r"D:\manga-remake\dist\manga-remake-ui\manga-remake-ui.exe");
        assert_eq!(
            app_root_dir_from_exe(plain),
            Some(PathBuf::from(r"D:\manga-remake\dist\manga-remake-ui"))
        );

        let bundled = Path::new("/Applications/manga-remake-ui.app/Contents/MacOS/manga-remake-ui");
        assert_eq!(
            app_root_dir_from_exe(bundled),
            Some(PathBuf::from("/Applications"))
        );
    }

    #[test]
    fn portable_dirs_resolve_under_app_root() {
        assert!(portable_log_dir().ends_with("logs"));
        assert!(portable_models_dir().ends_with("models"));
        if let Some(cfg_dir) = portable_config_dir() {
            assert!(cfg_dir.ends_with("config"));
            assert_eq!(Some(cfg_dir), app_root_dir().map(|r| r.join("config")));
        }
    }
}

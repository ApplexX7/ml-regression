//! Puts the icon inside the program on Windows, for the desktop and the taskbar.

fn main() {
    println!("cargo::rerun-if-changed=icons/icon.ico");
    #[cfg(windows)]
    winresource::WindowsResource::new()
        .set_icon("icons/icon.ico")
        .compile()
        .expect("the icon can be added to the program");
}

//! Takes a picture of the window and saves it as PNG.

use eframe::egui::{ColorImage, Context, ScreenshotCallback, ViewportCommand};
use image::{ExtendedColorType, ImageFormat};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};

/// The name offered for the picture.
pub const FILE: &str = "ml-regression.png";

/// Takes the picture. It arrives a moment later, when the window is drawn.
pub fn take(ctx: &Context) -> Receiver<Arc<ColorImage>> {
    let (sender, receiver) = mpsc::channel();
    let context = ctx.clone();
    let callback = ScreenshotCallback::new(move |image| {
        // Sending fails if the picture is not needed anymore.
        let _ = sender.send(image);
        context.request_repaint();
    });
    ctx.send_viewport_cmd(ViewportCommand::Screenshot(callback));
    receiver
}

pub fn save(picture: &ColorImage, path: &Path) -> Result<(), String> {
    let [width, height] = picture.resolution();
    let colors: Vec<u8> = picture
        .pixels()
        .iter()
        .flat_map(|c| [c.r(), c.g(), c.b()])
        .collect();
    image::save_buffer_with_format(
        path,
        &colors,
        width as u32,
        height as u32,
        ExtendedColorType::Rgb8,
        ImageFormat::Png,
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::Color32;

    #[test]
    fn saves_the_picture() {
        let path = std::env::temp_dir().join(format!("ml-regression-{}.png", std::process::id()));
        let picture = ColorImage::filled([3, 2], Color32::from_rgb(250, 204, 21));
        save(&picture, &path).unwrap();
        let saved = image::open(&path).unwrap().to_rgb8();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(saved.dimensions(), (3, 2));
        assert!(saved.pixels().all(|pixel| pixel.0 == [250, 204, 21]));
        assert!(save(&picture, Path::new("no-folder/picture.png")).is_err());
    }
}

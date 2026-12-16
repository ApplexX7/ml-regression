#!/bin/sh
# Installs the ML Regression app on Linux or macOS, for the current user and
# without administrator rights:
#
#   curl -fsSL https://raw.githubusercontent.com/ApplexX7/ml-regression/main/install.sh | sh
#
# To remove the app, put "-s -- --uninstall" after "sh".
set -eu

repository=https://github.com/ApplexX7/ml-regression
# Where the installers are. Another address can be given, to test this script.
downloads=${ML_REGRESSION_DOWNLOADS:-$repository/releases/latest/download}

data=${XDG_DATA_HOME:-$HOME/.local/share}
linux_app=$data/ml-regression
linux_menu=$data/applications/ml-regression-app.desktop
linux_icon=$data/icons/hicolor/256x256/apps/ml-regression-app.png
linux_command=$HOME/.local/bin/ml-regression-app
mac_app="ML Regression.app"

main() {
    case "${1:-}" in
        "") action=install ;;
        --uninstall) action=uninstall ;;
        *) fail "unknown option: $1. The only option is --uninstall" ;;
    esac
    case "$(uname -s)" in
        Linux) "${action}_linux" ;;
        Darwin) "${action}_macos" ;;
        *) fail "this script is for Linux and macOS. For Windows, see $repository#windows" ;;
    esac
}

install_linux() {
    [ "$(uname -m)" = x86_64 ] ||
        fail "there is no installer for $(uname -m). Build the app instead: $repository#with-rust"
    download ML-Regression-linux-x86_64.AppImage

    # The AppImage is unpacked, because many systems lack the library that is
    # needed to run it as one file.
    chmod +x "$temporary/$file"
    (cd "$temporary" && "./$file" --appimage-extract >/dev/null)

    rm -rf "$linux_app"
    mkdir -p "$data" "${linux_command%/*}" "${linux_menu%/*}" "${linux_icon%/*}"
    mv "$temporary/squashfs-root" "$linux_app"
    chmod 755 "$linux_app"
    ln -sf "$linux_app/usr/bin/ml-regression-app" "$linux_command"
    cp "$linux_app/usr/share/icons/hicolor/256x256/apps/ml-regression-app.png" "$linux_icon"
    sed "s|^Exec=.*|Exec=\"$linux_command\"|" "$linux_app/ml-regression-app.desktop" >"$linux_menu"

    echo "ML Regression is installed. Open it from the list of apps, or with:"
    case ":$PATH:" in
        *":${linux_command%/*}:"*) echo "  ml-regression-app" ;;
        *) echo "  $linux_command" ;;
    esac
}

uninstall_linux() {
    rm -rf "$linux_app"
    rm -f "$linux_command" "$linux_menu" "$linux_icon"
    echo "ML Regression is removed. Your settings are still in ${XDG_CONFIG_HOME:-$HOME/.config}/ml-regression"
}

install_macos() {
    download ML-Regression-macos.dmg
    applications=/Applications
    if [ ! -w "$applications" ]; then
        applications=$HOME/Applications
        mkdir -p "$applications"
    fi

    disk=$temporary/disk
    hdiutil attach "$temporary/$file" -nobrowse -quiet -mountpoint "$disk"
    rm -rf "${applications:?}/$mac_app"
    cp -R "$disk/$mac_app" "$applications/"
    hdiutil detach "$disk" -quiet
    disk=

    echo "ML Regression is installed in $applications. Open it from there, or with:"
    echo "  open -a \"ML Regression\""
}

uninstall_macos() {
    rm -rf "/Applications/$mac_app" "$HOME/Applications/$mac_app"
    echo "ML Regression is removed. Your settings are still in $HOME/Library/Application Support/ml-regression"
}

# Downloads a file to $temporary, and checks that it arrived complete.
download() {
    file=$1
    temporary=$(mktemp -d)
    trap clean EXIT
    trap 'exit 1' HUP INT TERM
    echo "Downloading $file"
    curl -fL --progress-bar -o "$temporary/$file" "$downloads/$file" ||
        fail "cannot download $downloads/$file"
    curl -fsSL -o "$temporary/checksums.txt" "$downloads/checksums.txt" ||
        fail "cannot download $downloads/checksums.txt"
    expected=$(awk -v file="$file" '$2 == file { print $1 }' "$temporary/checksums.txt")
    if command -v sha256sum >/dev/null; then
        actual=$(sha256sum "$temporary/$file")
    else
        actual=$(shasum -a 256 "$temporary/$file")
    fi
    [ -n "$expected" ] && [ "$expected" = "${actual%% *}" ] ||
        fail "the download is damaged. Please try again"
}

clean() {
    [ -z "${disk:-}" ] || hdiutil detach "$disk" -quiet || true
    rm -rf "$temporary"
}

fail() {
    echo "Error: $1" >&2
    exit 1
}

# On the last line, so that nothing runs if only a part of the script arrives.
main "$@"

//go:build !windows && !darwin

package main

import (
	_ "embed"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

//go:embed icon_256.png
var iconPNG []byte

func uvAsset(arch string) string { return "uv-" + arch + "-unknown-linux-gnu.tar.gz" }

// dataHome is $XDG_DATA_HOME, else ~/.local/share.
func dataHome() (string, error) {
	if base := os.Getenv("XDG_DATA_HOME"); base != "" {
		return base, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".local", "share"), nil
}

// relaunchInTerminal opens the launcher in a terminal emulator, so the first-run set-up shows its progress.
func relaunchInTerminal(args []string) bool {
	self, err := os.Executable()
	if err != nil {
		return false
	}
	run := append([]string{self}, args...)
	terminals := [][]string{
		{"x-terminal-emulator", "-e"}, {"gnome-terminal", "--wait", "--"}, {"konsole", "-e"},
		{"xfce4-terminal", "-x"}, {"kitty"}, {"alacritty", "-e"}, {"xterm", "-e"},
	}
	for _, t := range terminals {
		if _, err := exec.LookPath(t[0]); err != nil {
			continue
		}
		cmd := exec.Command(t[0], append(t[1:], run...)...)
		if cmd.Start() == nil {
			return true
		}
	}
	return false // no terminal: set up silently, with the log
}

// preflight names the system library that Qt's window system plugin needs and a minimal Linux may lack.
func preflight() string {
	// only Qt's X11 plugin (xcb) needs it: not under another platform plugin or a Wayland session
	platform := os.Getenv("QT_QPA_PLATFORM")
	if (platform != "" && !strings.HasPrefix(platform, "xcb")) || (platform == "" && os.Getenv("WAYLAND_DISPLAY") != "") {
		return ""
	}
	out, err := exec.Command("ldconfig", "-p").Output()
	if err != nil || strings.Contains(string(out), "libxcb-cursor.so.0") {
		return ""
	}
	return "Qt needs the system library libxcb-cursor to open windows, and it was not found.\n" +
		"Install it, then start Qali again:\n" +
		"  Debian/Ubuntu: sudo apt install libxcb-cursor0\n" +
		"  Fedora: sudo dnf install xcb-util-cursor\n" +
		"  Arch: sudo pacman -S xcb-util-cursor"
}

// installMenuEntry adds Qali to the desktop's applications menu (for this user).
func installMenuEntry(l *launcher) error {
	self, err := os.Executable()
	if err != nil {
		return err
	}
	base, err := dataHome()
	if err != nil {
		return err
	}
	icon := filepath.Join(base, "icons", "hicolor", "256x256", "apps", "qali.png")
	desktop := filepath.Join(base, "applications", "qali.desktop")
	for _, p := range []string{icon, desktop} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
	}
	if err := os.WriteFile(icon, iconPNG, 0o644); err != nil {
		return err
	}
	entry := fmt.Sprintf("[Desktop Entry]\nType=Application\nName=Qali\nComment=Qali Control Panel: atomic "+
		"structure and light-matter properties\nExec=%q\nIcon=qali\nTerminal=false\n"+
		"Categories=Science;Physics;Education;\n", self)
	if err := os.WriteFile(desktop, []byte(entry), 0o644); err != nil {
		return err
	}
	l.say("Added Qali to the applications menu:\n  %s\n  %s", desktop, icon)
	return nil
}

func dialog(kind, title, text string) {
	if _, err := exec.LookPath("zenity"); err == nil {
		_ = exec.Command("zenity", "--"+kind, "--title="+title, "--text="+text).Run()
		return
	}
	if _, err := exec.LookPath("notify-send"); err == nil {
		_ = exec.Command("notify-send", title, text).Run()
		return
	}
	fmt.Fprintf(os.Stderr, "%s: %s\n", title, text)
}

func showError(title, text string)   { dialog("error", title, text) }
func showWarning(title, text string) { dialog("warning", title, text) }

//go:build windows

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

var (
	kernel32     = syscall.NewLazyDLL("kernel32.dll")
	user32       = syscall.NewLazyDLL("user32.dll")
	allocConsole = kernel32.NewProc("AllocConsole")
	setTitle     = kernel32.NewProc("SetConsoleTitleW")
	messageBox   = user32.NewProc("MessageBoxW")
)

const (
	createNoWindow   = 0x08000000
	detachedProcess  = 0x00000008
	createNewProcess = 0x00000200 // CREATE_NEW_PROCESS_GROUP
)

// openConsole gives this windowless program a console and points stdin, stdout and stderr at it.
func openConsole() bool {
	if r, _, _ := allocConsole.Call(); r == 0 {
		return false
	}
	if title, err := syscall.UTF16PtrFromString("Qali set-up"); err == nil {
		setTitle.Call(uintptr(unsafe.Pointer(title)))
	}
	if out, err := os.OpenFile("CONOUT$", os.O_RDWR, 0); err == nil {
		os.Stdout, os.Stderr = out, out
	}
	if in, err := os.OpenFile("CONIN$", os.O_RDWR, 0); err == nil {
		os.Stdin = in
	}
	return true
}

const uvName = "uv.exe"

func uvAsset(arch string) string { return "uv-" + arch + "-pc-windows-msvc.zip" }

// dataHome is %LOCALAPPDATA%.
func dataHome() (string, error) {
	if base := os.Getenv("LOCALAPPDATA"); base != "" {
		return base, nil
	}
	return os.UserCacheDir()
}

// relaunchInTerminal: Windows gives the launcher a console of its own (openConsole), so it never relaunches.
func relaunchInTerminal([]string) bool { return false }

func preflight() string { return "" }

func installMenuEntry(l *launcher) error {
	l.say("--install is for Linux; on Windows, pin Qali.exe to Start or make a shortcut to it.")
	return nil
}

func showWarning(title, text string) { messageBox.Call(0, utf16(text), utf16(title), 0x30) }

func utf16(s string) uintptr {
	p, _ := syscall.UTF16PtrFromString(s)
	return uintptr(unsafe.Pointer(p))
}

func showError(title, text string) {
	t, _ := syscall.UTF16PtrFromString(title)
	m, _ := syscall.UTF16PtrFromString(text)
	const mbIconError = 0x10
	messageBox.Call(0, uintptr(unsafe.Pointer(m)), uintptr(unsafe.Pointer(t)), mbIconError)
}

// hideWindow keeps a child console program (uv) from opening a window of its own.
func hideWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: createNoWindow}
}

// detach lets the Control Panel run on after the launcher exits.
func detach(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: detachedProcess | createNewProcess}
}

// guiPython is the environment's Python that opens no console window.
func guiPython(env string) string { return filepath.Join(env, "Scripts", "pythonw.exe") }

func consolePython(env string) string { return filepath.Join(env, "Scripts", "python.exe") }

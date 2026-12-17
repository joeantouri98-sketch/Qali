//go:build !windows

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

const uvName = "uv"

// openConsole: on macOS and Linux the launcher has a console when it was started from a terminal.
func openConsole() bool {
	fi, err := os.Stdout.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

func guiPython(env string) string { return filepath.Join(env, "bin", "python") }

func consolePython(env string) string { return filepath.Join(env, "bin", "python") }

func hideWindow(*exec.Cmd) {}

// detach lets the Control Panel run on after the launcher exits, in a session of its own.
func detach(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = nil, nil, nil
}

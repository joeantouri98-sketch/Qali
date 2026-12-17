//go:build darwin

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func uvAsset(arch string) string { return "uv-" + arch + "-apple-darwin.tar.gz" }

// dataHome is ~/Library/Application Support.
func dataHome() (string, error) { return os.UserConfigDir() }

// relaunchInTerminal opens the launcher in Terminal, so the first-run set-up shows its progress.
func relaunchInTerminal(args []string) bool {
	self, err := os.Executable()
	if err != nil {
		return false
	}
	script := filepath.Join(os.TempDir(), "qali-setup.command")
	line := fmt.Sprintf("#!/bin/sh\n%q %s\n", self, quoteArgs(args))
	if err := os.WriteFile(script, []byte(line), 0o755); err != nil {
		return false
	}
	return exec.Command("open", "-a", "Terminal", script).Run() == nil
}

func quoteArgs(args []string) string {
	q := make([]string, len(args))
	for i, a := range args {
		q[i] = fmt.Sprintf("%q", a)
	}
	return strings.Join(q, " ")
}

func preflight() string { return "" }

func installMenuEntry(l *launcher) error {
	l.say("--install is for Linux; on macOS, drag Qali.app into Applications.")
	return nil
}

func dialog(kind, title, text string) {
	script := fmt.Sprintf("display alert %q message %q as %s", title, text, kind)
	_ = exec.Command("osascript", "-e", script).Run()
}

func showError(title, text string)   { dialog("critical", title, text) }
func showWarning(title, text string) { dialog("warning", title, text) }

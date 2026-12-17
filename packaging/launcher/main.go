// The Qali launcher (Qali.exe on Windows, Qali.app on macOS, qali on Linux): starts the Qali Control Panel,
// setting it up with uv the first time.
//
// Two ways to use it:
//
//   - Next to a Qali checkout (in the folder of pyproject.toml, or a folder below it): the launcher runs
//     "uv sync --inexact" in that checkout (uv.lock pins every package; packages added by hand, such as
//     ARC, are kept) and starts the Control Panel from its .venv.
//   - On its own (anywhere else): the launcher installs the Qali release of the same version from GitHub
//     as a uv tool in the launcher's folder (Windows: %LOCALAPPDATA%\Qali\launcher; macOS:
//     ~/Library/Application Support/Qali/launcher; Linux: ~/.local/share/Qali/launcher) and starts it there.
//
// The first run downloads uv itself (if it is not on PATH), a Python if none fits, and Qali's packages,
// and shows its progress in a console window (macOS: Terminal; Linux: a terminal if one can be opened). Later
// runs start the Control Panel straight away.
//
// Options: --update (install or sync again, then start), --repair (remove Qali's environment, set it up
// again, then start), --console (keep a console with Qali's output), --version, and on Linux --install
// (add Qali to the applications menu).
package main

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// The Qali version this launcher installs when it is not next to a checkout (set at build time with
// -ldflags "-X main.version=3.4.0").
var version = "3.4.0"

const (
	repoArchive = "https://github.com/joeantouri98-sketch/Qali/archive/refs/%s.zip"
	uvRelease   = "https://github.com/astral-sh/uv/releases/latest/download/%s"
	pythonPin   = "3.13" // the newest Python that every Qali dependency has Windows wheels for
)

type launcher struct {
	home    string // %LOCALAPPDATA%\Qali\launcher
	project string // a Qali checkout next to the exe, or ""
	log     *os.File
	console bool // a console window is attached
}

func main() {
	args := os.Args[1:]
	opt := map[string]bool{}
	var pass []string
	for _, a := range args {
		switch a {
		case "--update", "--repair", "--console", "--version", "--install":
			opt[a] = true
		default:
			pass = append(pass, a)
		}
	}
	l, err := newLauncher()
	if err != nil {
		fail(nil, err)
	}
	defer l.log.Close()
	if opt["--version"] {
		l.showConsole()
		fmt.Printf("Qali launcher %s\n", version)
		l.pause()
		return
	}
	if opt["--install"] {
		l.showConsole()
		if err := installMenuEntry(l); err != nil {
			fail(l, err)
		}
		l.pause()
		return
	}
	if opt["--console"] {
		l.showConsole()
	}
	if err := l.run(opt, pass); err != nil {
		fail(l, err)
	}
}

func newLauncher() (*launcher, error) {
	base, err := dataHome()
	if err != nil {
		return nil, err
	}
	home := filepath.Join(base, "Qali", "launcher")
	if err := os.MkdirAll(home, 0o755); err != nil {
		return nil, err
	}
	logFile, err := os.OpenFile(filepath.Join(home, "launcher.log"), os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, err
	}
	l := &launcher{home: home, log: logFile}
	if exe, err := os.Executable(); err == nil {
		l.project = findCheckout(filepath.Dir(exe))
	}
	l.say("Qali launcher %s, %s", version, time.Now().Format(time.RFC3339))
	if l.project != "" {
		l.say("Qali checkout: %s", l.project)
	}
	return l, nil
}

// findCheckout returns the Qali checkout that holds dir (dir or up to three folders above it), or "".
func findCheckout(dir string) string {
	for i := 0; i < 4 && dir != ""; i++ {
		data, err := os.ReadFile(filepath.Join(dir, "pyproject.toml"))
		if err == nil && strings.Contains(strings.ToLower(string(data)), `name = "qali"`) {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	return ""
}

func (l *launcher) run(opt map[string]bool, pass []string) error {
	uv, err := l.findUV()
	if err != nil {
		return err
	}
	pythonw := l.pythonw()
	if opt["--repair"] {
		l.showConsole()
		l.say("Removing Qali's environment to set it up again...")
		if err := os.RemoveAll(l.envDir()); err != nil {
			return fmt.Errorf("could not remove %s: %w", l.envDir(), err)
		}
	}
	_, statErr := os.Stat(pythonw)
	switch {
	case statErr != nil || opt["--repair"] || opt["--update"]:
		l.showConsole()
		if !l.console && relaunchInTerminal(os.Args[1:]) {
			return nil // the set-up goes on in the terminal window just opened
		}
		if statErr != nil {
			l.say("First run: setting up Qali. This downloads Python and Qali's packages (about 600 MB)")
			l.say("and takes a few minutes; later runs start straight away.")
		}
		if err := l.setup(uv); err != nil {
			return err
		}
	case l.project != "":
		// a pull may have changed the dependencies: bring the checkout's environment up to date (quick
		// when nothing changed); with no network, carry on with the environment as it is
		if err := l.uv(uv, false, "sync", "--inexact", "--project", l.project); err != nil {
			l.say("uv sync failed (%v); starting with the environment as it is", err)
		}
	}
	if _, err := os.Stat(pythonw); err != nil {
		return fmt.Errorf("Qali's Python was not found at %s after the set-up", pythonw)
	}
	if warning := preflight(); warning != "" {
		l.say("%s", warning)
		showWarning("Qali", warning)
	}
	return l.start(pythonw, pass)
}

// envDir is the folder that holds Qali's Python environment.
func (l *launcher) envDir() string {
	if l.project != "" {
		return filepath.Join(l.project, ".venv")
	}
	return filepath.Join(l.home, "tools", "qali")
}

func (l *launcher) pythonw() string {
	return guiPython(l.envDir())
}

func (l *launcher) setup(uv string) error {
	if l.project != "" {
		l.say("Installing Qali's packages into %s ...", l.envDir())
		args := []string{"sync", "--inexact", "--project", l.project}
		if _, err := os.Stat(l.envDir()); err != nil {
			args = append(args, "--python", pythonPin) // a new environment; an existing one keeps its Python
		}
		return l.uv(uv, true, args...)
	}
	tag := "tags/v" + version
	for _, ref := range []string{tag, "heads/main"} {
		url := fmt.Sprintf(repoArchive, ref)
		l.say("Installing Qali from %s ...", url)
		err := l.uv(uv, true, "tool", "install", "--force", "--python", pythonPin, "qali @ "+url)
		if err == nil {
			if ref != tag {
				l.say("(the release v%s was not found; installed the latest Qali instead)", version)
			}
			return nil
		}
		l.say("That did not work: %v", err)
	}
	return errors.New("Qali could not be installed; see the messages above")
}

// uv runs uv with the launcher's folders; shown says whether its output goes to the console.
func (l *launcher) uv(uv string, shown bool, args ...string) error {
	cmd := exec.Command(uv, args...)
	cmd.Env = append(os.Environ(),
		"UV_TOOL_DIR="+filepath.Join(l.home, "tools"),
		"UV_TOOL_BIN_DIR="+filepath.Join(l.home, "bin"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(l.home, "python"),
	)
	out := io.Writer(l.log)
	if shown && l.console {
		out = io.MultiWriter(os.Stdout, l.log)
	}
	cmd.Stdout, cmd.Stderr = out, out
	hideWindow(cmd)
	l.say("> uv %s", strings.Join(args, " "))
	return cmd.Run()
}

// findUV returns uv on PATH, the launcher's own copy, or a fresh download of the latest uv.
func (l *launcher) findUV() (string, error) {
	if p, err := exec.LookPath("uv"); err == nil {
		return p, nil
	}
	own := filepath.Join(l.home, "uv", uvName)
	if _, err := os.Stat(own); err == nil {
		return own, nil
	}
	l.showConsole()
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64", "386": "i686"}[runtime.GOARCH]
	url := fmt.Sprintf(uvRelease, uvAsset(arch))
	l.say("Downloading uv (the Python package manager Qali uses) from %s ...", url)
	if err := downloadArchiveFile(url, filepath.Base(own), own); err != nil {
		return "", fmt.Errorf("could not download uv: %w", err)
	}
	return own, nil
}

// downloadArchiveFile downloads a .zip or .tar.gz and writes its file called name to target.
func downloadArchiveFile(url, name, target string) error {
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", url, resp.Status)
	}
	if strings.HasSuffix(url, ".tar.gz") {
		return extractTarGz(resp.Body, name, target)
	}
	tmp, err := os.CreateTemp("", "uv-*.zip")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := io.Copy(tmp, resp.Body); err != nil {
		tmp.Close()
		return err
	}
	tmp.Close()
	zr, err := zip.OpenReader(tmp.Name())
	if err != nil {
		return err
	}
	defer zr.Close()
	for _, f := range zr.File {
		if filepath.Base(f.Name) != name {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		src, err := f.Open()
		if err != nil {
			return err
		}
		defer src.Close()
		return writeExecutable(src, target)
	}
	return fmt.Errorf("%s is not in %s", name, url)
}

func extractTarGz(r io.Reader, name, target string) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return fmt.Errorf("%s is not in the archive", name)
		}
		if err != nil {
			return err
		}
		if h.Typeflag == tar.TypeReg && filepath.Base(h.Name) == name {
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			return writeExecutable(tr, target)
		}
	}
}

func writeExecutable(src io.Reader, target string) error {
	part := target + ".part"
	dst, err := os.OpenFile(part, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
	if err != nil {
		return err
	}
	if _, err := io.Copy(dst, src); err != nil {
		dst.Close()
		return err
	}
	if err := dst.Close(); err != nil {
		return err
	}
	return os.Rename(part, target)
}

// start runs the Control Panel and returns without waiting for it (with --console, it waits).
func (l *launcher) start(pythonw string, pass []string) error {
	exe := pythonw
	if l.console {
		exe = consolePython(l.envDir()) // python.exe prints into the console
	}
	cmd := exec.Command(exe, append([]string{"-m", "qali.gui.app"}, pass...)...)
	if l.project != "" {
		cmd.Dir = l.project
	}
	cmd.Env = os.Environ()
	if self, err := os.Executable(); err == nil {
		cmd.Env = append(cmd.Env, "QALI_LAUNCHER="+self) // Help > Check for updates can run it with --update
	}
	l.say("Starting the Qali Control Panel ...")
	if l.console {
		cmd.Stdout, cmd.Stderr, cmd.Stdin = os.Stdout, os.Stderr, os.Stdin
		return cmd.Run()
	}
	detach(cmd)
	return cmd.Start()
}

func (l *launcher) say(format string, a ...any) {
	line := fmt.Sprintf(format, a...)
	fmt.Fprintln(l.log, line)
	if l.console {
		fmt.Println(line)
	}
}

func (l *launcher) showConsole() {
	if !l.console {
		l.console = openConsole()
	}
}

func (l *launcher) pause() {
	if l.console {
		fmt.Print("\nPress Enter to close this window.")
		bufio.NewReader(os.Stdin).ReadString('\n')
	}
}

func fail(l *launcher, err error) {
	msg := err.Error()
	if l != nil {
		l.say("\nError: %s", msg)
		msg += "\n\nThe full log is in " + filepath.Join(l.home, "launcher.log")
		if l.console {
			l.pause()
		}
	}
	showError("Qali", msg)
	os.Exit(1)
}

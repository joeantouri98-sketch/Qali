package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"testing"
)

func TestFindCheckout(t *testing.T) {
	root := t.TempDir()
	os.WriteFile(filepath.Join(root, "pyproject.toml"), []byte("[project]\nname = \"Qali\"\n"), 0o644)
	deep := filepath.Join(root, "Qali.app", "Contents", "MacOS")
	os.MkdirAll(deep, 0o755)
	if got := findCheckout(deep); got != root {
		t.Fatalf("findCheckout(%s) = %q, want %q", deep, got, root)
	}
	if got := findCheckout(t.TempDir()); got != "" {
		t.Fatalf("found a checkout where there is none: %q", got)
	}
}

func TestExtractTarGz(t *testing.T) {
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, f := range []struct{ name, body string }{{"uv-x/uvx", "no"}, {"uv-x/uv", "#!uv"}} {
		tw.WriteHeader(&tar.Header{Name: f.name, Mode: 0o755, Size: int64(len(f.body)), Typeflag: tar.TypeReg})
		tw.Write([]byte(f.body))
	}
	tw.Close()
	gz.Close()
	target := filepath.Join(t.TempDir(), "bin", "uv")
	if err := extractTarGz(&buf, "uv", target); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(target)
	info, _ := os.Stat(target)
	if string(data) != "#!uv" || info.Mode()&0o100 == 0 {
		t.Fatalf("got %q, mode %v", data, info.Mode())
	}
}

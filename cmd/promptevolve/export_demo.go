package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/cockpit"
	"github.com/alexandrmotologa/promptevolve/pkg/store"
)

type demoManifestEntry struct {
	File          string  `json:"file"`
	Slug          string  `json:"slug"`
	Title         string  `json:"title"`
	RunID         string  `json:"run_id"`
	WinnerID      string  `json:"winner_id"`
	AccuracyDelta float64 `json:"accuracy_delta"`
	TokenDeltaPct float64 `json:"token_delta_pct"`
	PValue        float64 `json:"p_value"`
	StartedAt     string  `json:"started_at"`
	SchemaJSON    string  `json:"schema_json,omitempty"`
}

func runExportDemo(args []string) error {
	fsFlags := flag.NewFlagSet("export-demo", flag.ExitOnError)
	var (
		outDir      string
		runsDir     string
		examplesDir string
		withWasm    bool
	)
	fsFlags.StringVar(&outDir, "out", "./dist-demo", "Output directory for static Vercel / browser demo bundle")
	fsFlags.StringVar(&runsDir, "runs-dir", "./demo_runs", "Directory containing pre-compiled evolution run JSON files")
	fsFlags.StringVar(&examplesDir, "examples-dir", "./examples", "Directory containing example schemas for manifest enrichment")
	fsFlags.BoolVar(&withWasm, "with-wasm", true, "Compile pure Go WebAssembly module (cmd/wasm) into output bundle")
	if err := fsFlags.Parse(args); err != nil {
		return err
	}

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("create output dir: %w", err)
	}

	// 1. Export embedded cockpit frontend assets (single source of truth).
	webAssets, err := cockpit.WebFS()
	if err != nil {
		return fmt.Errorf("load embedded web fs: %w", err)
	}
	err = fs.WalkDir(webAssets, ".", func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		data, readErr := fs.ReadFile(webAssets, p)
		if readErr != nil {
			return readErr
		}
		content := string(data)
		if p == "index.html" {
			inject := "<script src=\"/wasm_exec.js\"></script>\n  <script src=\"/demo-config.js\"></script>\n  <script src=\"/app.js\"></script>"
			content = strings.Replace(content, "<script src=\"/app.js\"></script>", inject, 1)
		}
		dest := filepath.Join(outDir, filepath.FromSlash(p))
		if mkErr := os.MkdirAll(filepath.Dir(dest), 0o755); mkErr != nil {
			return mkErr
		}
		return os.WriteFile(dest, []byte(content), 0o644)
	})
	if err != nil {
		return fmt.Errorf("export web assets: %w", err)
	}

	demoCfg := "window.__DEMO_MODE__ = true;\nwindow.__WASM_URL__ = \"/promptevolve.wasm\";\n"
	if err := os.WriteFile(filepath.Join(outDir, "demo-config.js"), []byte(demoCfg), 0o644); err != nil {
		return err
	}

	// 2. Compile Go WASM module + copy wasm_exec.js when requested.
	if withWasm {
		goRootOut, err := exec.Command("go", "env", "GOROOT").Output()
		if err != nil {
			return fmt.Errorf("resolve GOROOT for wasm_exec.js: %w", err)
		}
		goRoot := strings.TrimSpace(string(goRootOut))
		wasmExecSrc := filepath.Join(goRoot, "lib", "wasm", "wasm_exec.js")
		if _, statErr := os.Stat(wasmExecSrc); statErr != nil {
			wasmExecSrc = filepath.Join(goRoot, "misc", "wasm", "wasm_exec.js")
		}
		wasmExecBytes, err := os.ReadFile(wasmExecSrc)
		if err != nil {
			return fmt.Errorf("read wasm_exec.js from %s: %w", wasmExecSrc, err)
		}
		if err := os.WriteFile(filepath.Join(outDir, "wasm_exec.js"), wasmExecBytes, 0o644); err != nil {
			return err
		}

		wasmOut := filepath.Join(outDir, "promptevolve.wasm")
		cmd := exec.Command("go", "build", "-ldflags=-s -w", "-o", wasmOut, "./cmd/wasm")
		cmd.Env = append(os.Environ(), "GOOS=js", "GOARCH=wasm")
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("build wasm module: %w: %s", err, strings.TrimSpace(string(out)))
		}
	} else {
		// Provide a benign stub when --with-wasm=false so <script src="/wasm_exec.js"> never 404s.
		_ = os.WriteFile(filepath.Join(outDir, "wasm_exec.js"), []byte("// WASM disabled\n"), 0o644)
	}

	// 3. Copy recorded evolution run bundles and generate demo_runs/manifest.json.
	destRunsDir := filepath.Join(outDir, "demo_runs")
	if err := os.MkdirAll(destRunsDir, 0o755); err != nil {
		return err
	}

	entries, err := os.ReadDir(runsDir)
	if err != nil {
		return fmt.Errorf("read runs-dir %s: %w", runsDir, err)
	}

	var manifest []demoManifestEntry
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(strings.ToLower(ent.Name()), ".json") || ent.Name() == "manifest.json" {
			continue
		}
		srcPath := filepath.Join(runsDir, ent.Name())
		res, loadErr := store.LoadRun(srcPath)
		if loadErr != nil || res.RunID == "" {
			continue
		}
		raw, err := os.ReadFile(srcPath)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(destRunsDir, ent.Name()), raw, 0o644); err != nil {
			return err
		}

		slug := strings.TrimSuffix(ent.Name(), filepath.Ext(ent.Name()))
		var schemaJSON string
		schemaPath := filepath.Join(examplesDir, slug, "schema.json")
		if sb, err := os.ReadFile(schemaPath); err == nil {
			schemaJSON = string(sb)
		}

		manifest = append(manifest, demoManifestEntry{
			File:          ent.Name(),
			Slug:          slug,
			Title:         humanizeSlug(slug),
			RunID:         res.RunID,
			WinnerID:      res.Best.Candidate.ID,
			AccuracyDelta: res.McNemar.DeltaAcc,
			TokenDeltaPct: res.TokenDeltaPct,
			PValue:        res.McNemar.PValue,
			StartedAt:     res.StartedAt.Format(time.RFC3339),
			SchemaJSON:    schemaJSON,
		})
	}
	if len(manifest) == 0 {
		return fmt.Errorf("no valid evolution run JSON files found in %s", runsDir)
	}

	sort.Slice(manifest, func(i, j int) bool {
		return manifest[i].Slug < manifest[j].Slug
	})
	manifestBytes, err := json.MarshalIndent(map[string]any{"runs": manifest}, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(destRunsDir, "manifest.json"), manifestBytes, 0o644); err != nil {
		return err
	}

	fmt.Printf("Exported static cockpit demo to %s (%d preset runs, wasm=%t)\n", outDir, len(manifest), withWasm)
	return nil
}

func humanizeSlug(slug string) string {
	parts := strings.Split(slug, "_")
	for i, p := range parts {
		if len(p) > 0 {
			parts[i] = strings.ToUpper(p[:1]) + p[1:]
		}
	}
	return strings.Join(parts, " ")
}
